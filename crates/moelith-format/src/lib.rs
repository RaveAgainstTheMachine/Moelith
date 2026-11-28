//! RFC-0001 `.mlt` 4096-byte-aligned tensor tile container reader/writer.

pub mod gguf;
pub mod packer;
pub mod tokenizer;

use std::collections::HashSet;
use std::io::{Read, Seek, SeekFrom, Write};

use moelith_core::{MoelithError, QuantType, Result, SliceKind, TILE_ALIGNMENT, TileId, align_up};
pub use packer::{
    ManifestSubTensor, ManifestTile, MltManifest, PackOptions, PackSummary, embed_probes_into_mlt,
    pack_gguf_to_mlt, read_mlt_probes, read_mlt_tokenizer, verify_mlt_file,
};
pub use tokenizer::{BpeTokenizer, ChatMessageInput, TOKENIZER_TILE_MAGIC, TokenizerData};

pub const MLT_MAGIC: [u8; 8] = *b"MOELITH\0";
pub const MLT_FORMAT_VERSION: u16 = 1;
pub const HEADER_SIZE: usize = 64;
pub const TILE_ENTRY_SIZE: usize = 64;
/// `FileHeader::flags` bit 0: container includes BS2+2 bit-sliced delta tiles.
pub const MLT_FLAG_HAS_DELTAS: u16 = 0x0001;
/// `FileHeader::flags` bit 1: container includes an embedded RFC-0003 lookahead probes blob.
pub const MLT_FLAG_HAS_PROBES: u16 = 0x0002;

/// 64-byte RFC-0001 file header (little-endian).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileHeader {
    pub format_version: u16,
    pub flags: u16,
    pub tile_alignment: u32,
    pub manifest_offset: u64,
    pub manifest_len: u64,
    pub directory_offset: u64,
    pub tile_count: u64,
    pub probes_offset: u64,
    pub probes_len: u64,
}

impl FileHeader {
    pub fn to_bytes(&self) -> [u8; HEADER_SIZE] {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0..8].copy_from_slice(&MLT_MAGIC);
        buf[8..10].copy_from_slice(&self.format_version.to_le_bytes());
        buf[10..12].copy_from_slice(&self.flags.to_le_bytes());
        buf[12..16].copy_from_slice(&self.tile_alignment.to_le_bytes());
        buf[16..24].copy_from_slice(&self.manifest_offset.to_le_bytes());
        buf[24..32].copy_from_slice(&self.manifest_len.to_le_bytes());
        buf[32..40].copy_from_slice(&self.directory_offset.to_le_bytes());
        buf[40..48].copy_from_slice(&self.tile_count.to_le_bytes());
        buf[48..56].copy_from_slice(&self.probes_offset.to_le_bytes());
        buf[56..64].copy_from_slice(&self.probes_len.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8; HEADER_SIZE]) -> Result<Self> {
        if buf[0..8] != MLT_MAGIC {
            return Err(MoelithError::InvalidFormat("bad .mlt magic".into()));
        }
        let format_version = u16::from_le_bytes([buf[8], buf[9]]);
        if format_version != MLT_FORMAT_VERSION {
            return Err(MoelithError::InvalidFormat(format!(
                "unsupported .mlt format_version: {format_version}"
            )));
        }
        let flags = u16::from_le_bytes([buf[10], buf[11]]);
        let tile_alignment = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        if tile_alignment < TILE_ALIGNMENT || !tile_alignment.is_power_of_two() {
            return Err(MoelithError::InvalidFormat(format!(
                "invalid tile_alignment: {tile_alignment}"
            )));
        }
        let align = u64::from(tile_alignment);
        let manifest_offset = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let manifest_len = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let directory_offset = u64::from_le_bytes(buf[32..40].try_into().unwrap());
        let tile_count = u64::from_le_bytes(buf[40..48].try_into().unwrap());
        let probes_offset = u64::from_le_bytes(buf[48..56].try_into().unwrap());
        let probes_len = u64::from_le_bytes(buf[56..64].try_into().unwrap());

        if manifest_offset % align != 0
            || directory_offset % align != 0
            || probes_offset % align != 0
        {
            return Err(MoelithError::InvalidFormat(
                "header section offsets are not aligned to tile_alignment".into(),
            ));
        }

        Ok(Self {
            format_version,
            flags,
            tile_alignment,
            manifest_offset,
            manifest_len,
            directory_offset,
            tile_count,
            probes_offset,
            probes_len,
        })
    }
}

/// 64-byte RFC-0001 tile directory record (little-endian).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileEntry {
    pub layer_id: u16,
    pub expert_id: u16,
    pub slice_kind: SliceKind,
    pub quant_type: QuantType,
    pub file_offset: u64,
    pub byte_len: u64,
    pub padded_len: u64,
    pub sha256: [u8; 32],
}

impl TileEntry {
    pub const fn tile_id(&self) -> TileId {
        TileId::new(self.layer_id, self.expert_id, self.slice_kind)
    }

    pub fn to_bytes(&self) -> [u8; TILE_ENTRY_SIZE] {
        let mut buf = [0u8; TILE_ENTRY_SIZE];
        buf[0..2].copy_from_slice(&self.layer_id.to_le_bytes());
        buf[2..4].copy_from_slice(&self.expert_id.to_le_bytes());
        buf[4] = self.slice_kind as u8;
        buf[5] = self.quant_type as u8;
        buf[6..8].copy_from_slice(&0u16.to_le_bytes());
        buf[8..16].copy_from_slice(&self.file_offset.to_le_bytes());
        buf[16..24].copy_from_slice(&self.byte_len.to_le_bytes());
        buf[24..32].copy_from_slice(&self.padded_len.to_le_bytes());
        buf[32..64].copy_from_slice(&self.sha256);
        buf
    }

    pub fn from_bytes(
        buf: &[u8; TILE_ENTRY_SIZE],
        tile_alignment: u32,
        file_len: u64,
    ) -> Result<Self> {
        let layer_id = u16::from_le_bytes([buf[0], buf[1]]);
        let expert_id = u16::from_le_bytes([buf[2], buf[3]]);
        let slice_kind = SliceKind::try_from(buf[4])?;
        let quant_type = QuantType::try_from(buf[5])?;
        let file_offset = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        let byte_len = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let padded_len = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&buf[32..64]);

        let align = u64::from(tile_alignment);
        if file_offset % align != 0 || padded_len % align != 0 {
            return Err(MoelithError::InvalidFormat(
                "tile offset or padded_len is not aligned to tile_alignment".into(),
            ));
        }
        if byte_len > padded_len {
            return Err(MoelithError::InvalidFormat(
                "tile byte_len exceeds padded_len".into(),
            ));
        }
        let end = file_offset
            .checked_add(padded_len)
            .ok_or_else(|| MoelithError::InvalidFormat("tile offset overflow".into()))?;
        if end > file_len {
            return Err(MoelithError::InvalidFormat(format!(
                "tile range {file_offset}..{end} exceeds file length {file_len}"
            )));
        }

        Ok(Self {
            layer_id,
            expert_id,
            slice_kind,
            quant_type,
            file_offset,
            byte_len,
            padded_len,
            sha256,
        })
    }
}

/// Parsed `.mlt` index (header, UTF-8 manifest JSON, and validated tile entries).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MltIndex {
    pub header: FileHeader,
    pub manifest_json: String,
    pub tiles: Vec<TileEntry>,
}

/// In-memory payload descriptor passed to [`write_mlt`].
#[derive(Debug, Clone)]
pub struct TileInput<'a> {
    pub layer_id: u16,
    pub expert_id: u16,
    pub slice_kind: SliceKind,
    pub quant_type: QuantType,
    pub data: &'a [u8],
    pub sha256: [u8; 32],
}

pub(crate) fn write_zero_pad<W: Write>(writer: &mut W, count: u64) -> Result<()> {
    let zeros = [0u8; 4096];
    let mut rem = count;
    while rem > 0 {
        let chunk = usize::try_from(rem.min(zeros.len() as u64)).unwrap_or(zeros.len());
        writer.write_all(&zeros[..chunk])?;
        rem -= chunk as u64;
    }
    Ok(())
}

/// Serializes a strictly 4096B-aligned RFC-0001 `.mlt` container.
pub fn write_mlt<W: Write>(
    writer: &mut W,
    manifest_json: &str,
    tiles: &[TileInput<'_>],
) -> Result<MltIndex> {
    let align = u64::from(TILE_ALIGNMENT);
    let manifest_bytes = manifest_json.as_bytes();
    let manifest_offset = align;
    let manifest_padded = align_up(manifest_bytes.len() as u64, align)
        .ok_or_else(|| MoelithError::InvalidFormat("manifest size overflow".into()))?;
    let directory_offset = manifest_offset + manifest_padded.max(align);
    let dir_bytes = (tiles.len() as u64) * (TILE_ENTRY_SIZE as u64);
    let dir_padded = align_up(dir_bytes, align)
        .ok_or_else(|| MoelithError::InvalidFormat("directory size overflow".into()))?;

    let mut seen = HashSet::with_capacity(tiles.len());
    let mut entries = Vec::with_capacity(tiles.len());
    let mut cursor = directory_offset + dir_padded.max(align);
    for t in tiles {
        let id = TileId::new(t.layer_id, t.expert_id, t.slice_kind);
        if !seen.insert(id) {
            return Err(MoelithError::InvalidArg(format!(
                "duplicate tile id: {id:?}"
            )));
        }
        let byte_len = t.data.len() as u64;
        let padded_len = align_up(byte_len, align)
            .ok_or_else(|| MoelithError::InvalidFormat("tile payload size overflow".into()))?;
        entries.push(TileEntry {
            layer_id: t.layer_id,
            expert_id: t.expert_id,
            slice_kind: t.slice_kind,
            quant_type: t.quant_type,
            file_offset: cursor,
            byte_len,
            padded_len,
            sha256: t.sha256,
        });
        cursor = cursor
            .checked_add(padded_len)
            .ok_or_else(|| MoelithError::InvalidFormat("container size overflow".into()))?;
    }

    let header = FileHeader {
        format_version: MLT_FORMAT_VERSION,
        flags: 0,
        tile_alignment: TILE_ALIGNMENT,
        manifest_offset,
        manifest_len: manifest_bytes.len() as u64,
        directory_offset,
        tile_count: entries.len() as u64,
        probes_offset: 0,
        probes_len: 0,
    };

    writer.write_all(&header.to_bytes())?;
    write_zero_pad(writer, manifest_offset - HEADER_SIZE as u64)?;

    writer.write_all(manifest_bytes)?;
    write_zero_pad(
        writer,
        manifest_padded.max(align) - manifest_bytes.len() as u64,
    )?;

    for entry in &entries {
        writer.write_all(&entry.to_bytes())?;
    }
    write_zero_pad(writer, dir_padded.max(align) - dir_bytes)?;

    for (t, entry) in tiles.iter().zip(&entries) {
        writer.write_all(t.data)?;
        write_zero_pad(writer, entry.padded_len - entry.byte_len)?;
    }

    Ok(MltIndex {
        header,
        manifest_json: manifest_json.to_owned(),
        tiles: entries,
    })
}

/// Parses and validates an RFC-0001 `.mlt` container index from any seekable reader.
pub fn read_mlt_index<R: Read + Seek>(reader: &mut R) -> Result<MltIndex> {
    let file_len = reader.seek(SeekFrom::End(0))?;
    if file_len < HEADER_SIZE as u64 {
        return Err(MoelithError::InvalidFormat("truncated .mlt header".into()));
    }
    reader.seek(SeekFrom::Start(0))?;
    let mut hdr_buf = [0u8; HEADER_SIZE];
    reader.read_exact(&mut hdr_buf)?;
    let header = FileHeader::from_bytes(&hdr_buf)?;

    let manifest_end = header
        .manifest_offset
        .checked_add(header.manifest_len)
        .ok_or_else(|| MoelithError::InvalidFormat("manifest range overflow".into()))?;
    if manifest_end > file_len {
        return Err(MoelithError::InvalidFormat("manifest exceeds EOF".into()));
    }
    reader.seek(SeekFrom::Start(header.manifest_offset))?;
    let mut manifest_raw = vec![
        0u8;
        usize::try_from(header.manifest_len).map_err(|_| {
            MoelithError::InvalidFormat("manifest too large".into())
        })?
    ];
    reader.read_exact(&mut manifest_raw)?;
    let manifest_json = String::from_utf8(manifest_raw)
        .map_err(|_| MoelithError::InvalidFormat("manifest is not valid UTF-8".into()))?;

    let dir_bytes = header
        .tile_count
        .checked_mul(TILE_ENTRY_SIZE as u64)
        .ok_or_else(|| MoelithError::InvalidFormat("tile_count overflow".into()))?;
    let dir_end = header
        .directory_offset
        .checked_add(dir_bytes)
        .ok_or_else(|| MoelithError::InvalidFormat("directory range overflow".into()))?;
    if dir_end > file_len {
        return Err(MoelithError::InvalidFormat(
            "tile directory exceeds EOF".into(),
        ));
    }

    reader.seek(SeekFrom::Start(header.directory_offset))?;
    let count = usize::try_from(header.tile_count)
        .map_err(|_| MoelithError::InvalidFormat("tile_count too large".into()))?;
    let mut tiles = Vec::with_capacity(count);
    let mut seen = HashSet::with_capacity(count);
    for _ in 0..count {
        let mut rec = [0u8; TILE_ENTRY_SIZE];
        reader.read_exact(&mut rec)?;
        let entry = TileEntry::from_bytes(&rec, header.tile_alignment, file_len)?;
        if !seen.insert(entry.tile_id()) {
            return Err(MoelithError::InvalidFormat(format!(
                "duplicate tile entry in directory: {:?}",
                entry.tile_id()
            )));
        }
        tiles.push(entry);
    }

    Ok(MltIndex {
        header,
        manifest_json,
        tiles,
    })
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn roundtrip_4096_aligned_mlt_container() {
        let mut buf = Vec::new();
        let manifest = r#"{"arch":"qwen3_moe","layers":2}"#;
        let payload_a = vec![0xABu8; 100];
        let payload_b = vec![0xCDu8; 5000];
        let written = write_mlt(
            &mut buf,
            manifest,
            &[
                TileInput {
                    layer_id: 0,
                    expert_id: 3,
                    slice_kind: SliceKind::Base,
                    quant_type: QuantType::Bs2Base,
                    data: &payload_a,
                    sha256: [1u8; 32],
                },
                TileInput {
                    layer_id: 0,
                    expert_id: 3,
                    slice_kind: SliceKind::Delta,
                    quant_type: QuantType::Bs2Delta,
                    data: &payload_b,
                    sha256: [2u8; 32],
                },
            ],
        )
        .expect("write_mlt must succeed");

        let mut cursor = Cursor::new(&buf);
        let parsed = read_mlt_index(&mut cursor).expect("read_mlt_index must succeed");
        assert_eq!(parsed, written);
        assert_eq!(parsed.tiles.len(), 2);
        for entry in &parsed.tiles {
            assert_eq!(entry.file_offset % u64::from(TILE_ALIGNMENT), 0);
            assert_eq!(entry.padded_len % u64::from(TILE_ALIGNMENT), 0);
        }

        let e0 = parsed.tiles[0];
        let slice0 = &buf[e0.file_offset as usize..(e0.file_offset + e0.byte_len) as usize];
        assert_eq!(slice0, payload_a.as_slice());
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        let mut bad = vec![0u8; 4096];
        assert!(read_mlt_index(&mut Cursor::new(&bad)).is_err());

        bad[0..8].copy_from_slice(&MLT_MAGIC);
        assert!(read_mlt_index(&mut Cursor::new(&bad[..16])).is_err());
    }
}
