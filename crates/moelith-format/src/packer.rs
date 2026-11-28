//! Streaming GGUF -> RFC-0001 `.mlt` packer and SHA-256 verifier.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use moelith_core::{MoelithError, QuantType, Result, SliceKind, TILE_ALIGNMENT, TileId, align_up};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::gguf::{GgufFile, GgufTensorInfo, map_ggml_to_quant_type};
use crate::{
    FileHeader, HEADER_SIZE, MLT_FORMAT_VERSION, MltIndex, TILE_ENTRY_SIZE, TileEntry,
    read_mlt_index, write_zero_pad,
};

/// 4 MiB streaming copy buffer (keeps packer RAM O(1) even on 750B+ models).
const STREAM_BUF_BYTES: usize = 4 * 1024 * 1024;

/// Configuration for [`pack_gguf_to_mlt`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PackOptions {
    /// Optional cap on transformer layers to pack (useful for fast Rung-1 smoke tests).
    pub max_layers: Option<u16>,
    /// If true, re-opens the written `.mlt` and verifies every tile's SHA-256 digest.
    pub verify_after_write: bool,
}

/// Summary statistics returned by [`pack_gguf_to_mlt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackSummary {
    pub tiles_written: usize,
    pub expert_tiles: usize,
    pub dense_tiles: usize,
    pub total_payload_bytes: u64,
    pub total_file_bytes: u64,
}

/// JSON manifest embedded in RFC-0001 `.mlt` containers.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct MltManifest {
    pub arch: String,
    pub source_format: String,
    pub gguf_version: u32,
    pub layer_count: u16,
    pub expert_count: u16,
    #[serde(default)]
    pub expert_used_count: u16,
    #[serde(default)]
    pub hidden_size: u32,
    #[serde(default)]
    pub head_count: u32,
    #[serde(default)]
    pub head_count_kv: u32,
    #[serde(default)]
    pub head_dim: u32,
    #[serde(default)]
    pub expert_ffn_dim: u32,
    #[serde(default)]
    pub vocab_size: u32,
    #[serde(default)]
    pub context_length: u32,
    #[serde(default)]
    pub norm_topk_prob: Option<bool>,
    #[serde(default = "default_rope_freq_base")]
    pub rope_freq_base: f32,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    pub tiles: Vec<ManifestTile>,
}

const fn default_rope_freq_base() -> f32 {
    10_000.0
}

const fn default_rms_norm_eps() -> f32 {
    1e-6
}

/// Per-tile sub-tensor layout recorded in the JSON manifest.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ManifestTile {
    pub layer_id: u16,
    pub expert_id: u16,
    pub slice_kind: u8,
    pub quant_type: u8,
    pub tensors: Vec<ManifestSubTensor>,
}

/// Individual tensor slice packed inside a composite `.mlt` tile.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ManifestSubTensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub ggml_type: u32,
    pub quant_type: u8,
    pub offset_in_tile: u64,
    pub byte_len: u64,
}

#[derive(Debug, Clone)]
struct PlannedSlice {
    name: String,
    shape: Vec<u64>,
    ggml_type: u32,
    quant_type: QuantType,
    src_abs_offset: u64,
    byte_len: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct TileSortKey {
    layer_id: u16,
    expert_id: u16,
    slice_kind: u8,
}

impl TileSortKey {
    const fn new(layer_id: u16, expert_id: u16, slice_kind: SliceKind) -> Self {
        Self {
            layer_id,
            expert_id,
            slice_kind: slice_kind as u8,
        }
    }
}

/// Classifies a GGUF tensor into one or more `(TileSortKey, PlannedSlice)` entries.
///
/// Packed 3D expert tensors (`blk.<L>.ffn_*_exps.weight`, dims `[d0, d1, n_experts]`) are
/// split along the outermost expert dimension so each expert gets its own 4096B-aligned tile.
fn classify_tensor(
    t: &GgufTensorInfo,
    data_offset: u64,
    max_layers: Option<u16>,
    out: &mut BTreeMap<TileSortKey, Vec<PlannedSlice>>,
) {
    let abs_offset = data_offset + t.rel_offset;
    let qtype = map_ggml_to_quant_type(t.ggml_type);

    if let Some(rest) = t.name.strip_prefix("blk.") {
        let mut parts = rest.splitn(2, '.');
        let layer_str = parts.next().unwrap_or("");
        let suffix = parts.next().unwrap_or("");
        if let Ok(layer_id) = layer_str.parse::<u16>() {
            if let Some(cap) = max_layers
                && layer_id >= cap
            {
                return;
            }

            // Case 1: Packed expert tensor (e.g. blk.0.ffn_gate_exps.weight or blk.0.ffn_gate_exps.bias)
            if suffix.contains("_exps.") && t.dims.len() >= 2 {
                let n_experts = *t.dims.last().unwrap_or(&0);
                if n_experts > 0
                    && n_experts <= u64::from(u16::MAX - 1)
                    && t.byte_len.is_multiple_of(n_experts)
                {
                    let per_expert_bytes = t.byte_len / n_experts;
                    let sub_shape = t.dims[..t.dims.len() - 1].to_vec();
                    let base_prefix = suffix.replace("_exps.", ".");
                    for e in 0..n_experts {
                        let expert_id = e as u16;
                        let key = TileSortKey::new(layer_id, expert_id, SliceKind::Base);
                        out.entry(key).or_default().push(PlannedSlice {
                            name: format!("blk.{layer_id}.{base_prefix}.e{expert_id}"),
                            shape: sub_shape.clone(),
                            ggml_type: t.ggml_type,
                            quant_type: qtype,
                            src_abs_offset: abs_offset + e * per_expert_bytes,
                            byte_len: per_expert_bytes,
                        });
                    }
                    return;
                }
            }

            // Case 2: Split per-expert tensor (e.g. blk.0.ffn_gate.3.weight)
            let segs: Vec<&str> = suffix.split('.').collect();
            if segs.len() >= 3
                && segs[0].starts_with("ffn_")
                && let Ok(expert_id) = segs[1].parse::<u16>()
            {
                let key = TileSortKey::new(layer_id, expert_id, SliceKind::Base);
                out.entry(key).or_default().push(PlannedSlice {
                    name: t.name.clone(),
                    shape: t.dims.clone(),
                    ggml_type: t.ggml_type,
                    quant_type: qtype,
                    src_abs_offset: abs_offset,
                    byte_len: t.byte_len,
                });
                return;
            }

            // Case 3: Dense layer backbone (norms, attention, router gate, shared expert)
            let key = TileSortKey::new(layer_id, TileId::DENSE_EXPERT, SliceKind::Dense);
            out.entry(key).or_default().push(PlannedSlice {
                name: t.name.clone(),
                shape: t.dims.clone(),
                ggml_type: t.ggml_type,
                quant_type: qtype,
                src_abs_offset: abs_offset,
                byte_len: t.byte_len,
            });
            return;
        }
    }

    // Global tensors (embeddings, output head, vision projections)
    let slice_kind =
        if t.name.starts_with("v.") || t.name.starts_with("mm.") || t.name.starts_with("vision.") {
            SliceKind::Vision
        } else {
            SliceKind::Dense
        };
    let key = TileSortKey::new(TileId::GLOBAL_LAYER, TileId::DENSE_EXPERT, slice_kind);
    out.entry(key).or_default().push(PlannedSlice {
        name: t.name.clone(),
        shape: t.dims.clone(),
        ggml_type: t.ggml_type,
        quant_type: qtype,
        src_abs_offset: abs_offset,
        byte_len: t.byte_len,
    });
}

#[allow(clippy::too_many_lines)]
fn build_manifest(
    gguf: &GgufFile,
    grouped: &BTreeMap<TileSortKey, Vec<PlannedSlice>>,
) -> Result<(MltManifest, usize, usize)> {
    let mut max_layer: u16 = 0;
    let mut max_expert: u16 = 0;
    let mut has_layers = false;
    let mut has_experts = false;
    let mut manifest_tiles = Vec::with_capacity(grouped.len());
    let mut expert_tiles = 0usize;
    let mut dense_tiles = 0usize;

    for (key, slices) in grouped {
        if key.layer_id != TileId::GLOBAL_LAYER {
            has_layers = true;
            max_layer = max_layer.max(key.layer_id);
        }
        if key.expert_id == TileId::DENSE_EXPERT {
            dense_tiles += 1;
        } else {
            has_experts = true;
            max_expert = max_expert.max(key.expert_id);
            expert_tiles += 1;
        }

        let first_q = slices.first().map_or(QuantType::Mixed, |s| s.quant_type);
        let tile_q = if slices.iter().all(|s| s.quant_type == first_q) {
            first_q
        } else {
            QuantType::Mixed
        };

        let mut sub_tensors = Vec::with_capacity(slices.len());
        let mut offset_in_tile = 0u64;
        for s in slices {
            sub_tensors.push(ManifestSubTensor {
                name: s.name.clone(),
                shape: s.shape.clone(),
                ggml_type: s.ggml_type,
                quant_type: s.quant_type as u8,
                offset_in_tile,
                byte_len: s.byte_len,
            });
            offset_in_tile = offset_in_tile
                .checked_add(s.byte_len)
                .ok_or_else(|| MoelithError::InvalidFormat("tile byte_len overflow".into()))?;
        }
        manifest_tiles.push(ManifestTile {
            layer_id: key.layer_id,
            expert_id: key.expert_id,
            slice_kind: key.slice_kind,
            quant_type: tile_q as u8,
            tensors: sub_tensors,
        });
    }

    let arch = gguf.architecture().to_owned();
    let get_u64 = |suffix: &str| -> u64 {
        gguf.metadata
            .get(&format!("{arch}.{suffix}"))
            .and_then(crate::gguf::GgufValue::as_u64)
            .unwrap_or(0)
    };
    let get_f32 = |suffix: &str, default_val: f32| -> f32 {
        match gguf.metadata.get(&format!("{arch}.{suffix}")) {
            Some(crate::gguf::GgufValue::F32(v)) => *v,
            Some(crate::gguf::GgufValue::F64(v)) => *v as f32,
            _ => default_val,
        }
    };

    let hidden_size = get_u64("embedding_length") as u32;
    let head_count = get_u64("attention.head_count") as u32;
    let head_count_kv = {
        let kv = get_u64("attention.head_count_kv") as u32;
        if kv == 0 { head_count } else { kv }
    };
    let head_dim = {
        let kd = get_u64("attention.key_length") as u32;
        if kd == 0 && head_count > 0 {
            hidden_size / head_count
        } else {
            kd
        }
    };
    let expert_used_count = get_u64("expert_used_count") as u16;
    let expert_ffn_dim = {
        let efd = get_u64("expert_feed_forward_length") as u32;
        if efd == 0 {
            get_u64("feed_forward_length") as u32
        } else {
            efd
        }
    };
    let vocab_size = gguf
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .and_then(|t| t.dims.get(1).copied())
        .unwrap_or(0) as u32;

    let context_length = gguf
        .metadata
        .get(&format!("{arch}.context_length"))
        .and_then(crate::gguf::GgufValue::as_u64)
        .unwrap_or(0) as u32;
    let norm_topk_prob = gguf
        .metadata
        .get(&format!("{arch}.expert_weights_norm"))
        .and_then(crate::gguf::GgufValue::as_bool);
    let rope_freq_base = get_f32("rope.freq_base", default_rope_freq_base());
    let rms_norm_eps = get_f32("attention.layer_norm_rms_epsilon", default_rms_norm_eps());

    let manifest = MltManifest {
        arch,
        source_format: "gguf".to_owned(),
        gguf_version: gguf.version,
        layer_count: if has_layers { max_layer + 1 } else { 0 },
        expert_count: if has_experts { max_expert + 1 } else { 0 },
        expert_used_count,
        hidden_size,
        head_count,
        head_count_kv,
        head_dim,
        expert_ffn_dim,
        vocab_size,
        context_length,
        norm_topk_prob,
        rope_freq_base,
        rms_norm_eps,
        tiles: manifest_tiles,
    };
    Ok((manifest, expert_tiles, dense_tiles))
}

fn stream_tile_payload<W: Write>(
    src_file: &mut File,
    writer: &mut W,
    slices: &[PlannedSlice],
    copy_buf: &mut [u8],
) -> Result<(u64, [u8; 32])> {
    let mut hasher = Sha256::new();
    let mut tile_byte_len = 0u64;
    for s in slices {
        src_file.seek(SeekFrom::Start(s.src_abs_offset))?;
        let mut rem = s.byte_len;
        while rem > 0 {
            let want = usize::try_from(rem.min(copy_buf.len() as u64)).unwrap_or(copy_buf.len());
            src_file.read_exact(&mut copy_buf[..want])?;
            hasher.update(&copy_buf[..want]);
            writer.write_all(&copy_buf[..want])?;
            rem -= want as u64;
        }
        tile_byte_len = tile_byte_len
            .checked_add(s.byte_len)
            .ok_or_else(|| MoelithError::InvalidFormat("tile byte_len overflow".into()))?;
    }
    Ok((tile_byte_len, hasher.finalize().into()))
}

/// Streams a GGUF v2/v3 file into a strictly 4096B-aligned RFC-0001 `.mlt` container
/// with real per-tile SHA-256 checksums and O(1) RAM overhead.
#[allow(clippy::too_many_lines)]
pub fn pack_gguf_to_mlt(
    input_path: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    opts: PackOptions,
) -> Result<PackSummary> {
    let gguf = GgufFile::open(&input_path)?;
    let mut grouped: BTreeMap<TileSortKey, Vec<PlannedSlice>> = BTreeMap::new();
    for t in &gguf.tensors {
        classify_tensor(t, gguf.data_offset, opts.max_layers, &mut grouped);
    }

    let tokenizer_bytes = gguf
        .extract_tokenizer(&input_path)?
        .map(|td| td.to_tile_bytes())
        .transpose()?;
    let total_tiles = grouped.len() + usize::from(tokenizer_bytes.is_some());

    let (manifest, expert_tiles, dense_tiles) = build_manifest(&gguf, &grouped)?;
    let manifest_json = serde_json::to_string(&manifest)
        .map_err(|e| MoelithError::InvalidFormat(format!("manifest json error: {e}")))?;

    let align = u64::from(TILE_ALIGNMENT);
    let manifest_bytes = manifest_json.as_bytes();
    let manifest_offset = align;
    let manifest_padded = align_up(manifest_bytes.len() as u64, align)
        .ok_or_else(|| MoelithError::InvalidFormat("manifest size overflow".into()))?
        .max(align);
    let directory_offset = manifest_offset + manifest_padded;
    let dir_bytes = (total_tiles as u64) * (TILE_ENTRY_SIZE as u64);
    let dir_padded = align_up(dir_bytes, align)
        .ok_or_else(|| MoelithError::InvalidFormat("directory size overflow".into()))?
        .max(align);
    let payload_start = directory_offset + dir_padded;

    let mut src_file = File::open(&input_path)?;
    let out_file = File::create(&output_path)?;
    let mut writer = BufWriter::with_capacity(STREAM_BUF_BYTES, out_file);

    let header = FileHeader {
        format_version: MLT_FORMAT_VERSION,
        flags: 0,
        tile_alignment: TILE_ALIGNMENT,
        manifest_offset,
        manifest_len: manifest_bytes.len() as u64,
        directory_offset,
        tile_count: total_tiles as u64,
        probes_offset: 0,
        probes_len: 0,
    };
    writer.write_all(&header.to_bytes())?;
    write_zero_pad(&mut writer, manifest_offset - HEADER_SIZE as u64)?;
    writer.write_all(manifest_bytes)?;
    write_zero_pad(&mut writer, manifest_padded - manifest_bytes.len() as u64)?;
    write_zero_pad(&mut writer, dir_padded)?;

    let mut copy_buf = vec![0u8; STREAM_BUF_BYTES];
    let mut entries = Vec::with_capacity(total_tiles);
    let mut cursor = payload_start;
    let mut total_payload_bytes = 0u64;

    for ((key, slices), m_tile) in grouped.iter().zip(&manifest.tiles) {
        let (tile_byte_len, digest) =
            stream_tile_payload(&mut src_file, &mut writer, slices, &mut copy_buf)?;
        let padded_len = align_up(tile_byte_len, align)
            .ok_or_else(|| MoelithError::InvalidFormat("tile padded_len overflow".into()))?;
        write_zero_pad(&mut writer, padded_len - tile_byte_len)?;

        entries.push(TileEntry {
            layer_id: key.layer_id,
            expert_id: key.expert_id,
            slice_kind: SliceKind::try_from(key.slice_kind)?,
            quant_type: QuantType::try_from(m_tile.quant_type)?,
            file_offset: cursor,
            byte_len: tile_byte_len,
            padded_len,
            sha256: digest,
        });

        total_payload_bytes = total_payload_bytes
            .checked_add(tile_byte_len)
            .ok_or_else(|| MoelithError::InvalidFormat("total payload overflow".into()))?;
        cursor = cursor
            .checked_add(padded_len)
            .ok_or_else(|| MoelithError::InvalidFormat("container size overflow".into()))?;
    }

    if let Some(tok_payload) = tokenizer_bytes {
        let tile_byte_len = tok_payload.len() as u64;
        let padded_len = align_up(tile_byte_len, align)
            .ok_or_else(|| MoelithError::InvalidFormat("tokenizer padded_len overflow".into()))?;
        let digest: [u8; 32] = Sha256::digest(&tok_payload).into();
        writer.write_all(&tok_payload)?;
        write_zero_pad(&mut writer, padded_len - tile_byte_len)?;

        entries.push(TileEntry {
            layer_id: TileId::GLOBAL_LAYER,
            expert_id: TileId::DENSE_EXPERT,
            slice_kind: SliceKind::Tokenizer,
            quant_type: QuantType::Mixed,
            file_offset: cursor,
            byte_len: tile_byte_len,
            padded_len,
            sha256: digest,
        });

        total_payload_bytes = total_payload_bytes
            .checked_add(tile_byte_len)
            .ok_or_else(|| MoelithError::InvalidFormat("total payload overflow".into()))?;
        cursor = cursor
            .checked_add(padded_len)
            .ok_or_else(|| MoelithError::InvalidFormat("container size overflow".into()))?;
    }

    writer.flush()?;
    let mut out_file = writer
        .into_inner()
        .map_err(|e| MoelithError::Io(e.into_error()))?;
    out_file.seek(SeekFrom::Start(directory_offset))?;
    for entry in &entries {
        out_file.write_all(&entry.to_bytes())?;
    }
    out_file.flush()?;
    drop(out_file);

    if opts.verify_after_write {
        let _ = verify_mlt_file(&output_path, true)?;
    }

    Ok(PackSummary {
        tiles_written: entries.len(),
        expert_tiles,
        dense_tiles,
        total_payload_bytes,
        total_file_bytes: cursor,
    })
}

/// Validates a `.mlt` container's header, alignment, directory, and optionally every tile's SHA-256.
pub fn verify_mlt_file(path: impl AsRef<Path>, verify_checksums: bool) -> Result<MltIndex> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let index = read_mlt_index(&mut reader)?;

    if verify_checksums {
        let mut buf = vec![0u8; 256 * 1024];
        for entry in &index.tiles {
            reader.seek(SeekFrom::Start(entry.file_offset))?;
            let mut hasher = Sha256::new();
            let mut rem = entry.byte_len;
            while rem > 0 {
                let want = usize::try_from(rem.min(buf.len() as u64)).unwrap_or(buf.len());
                reader.read_exact(&mut buf[..want])?;
                hasher.update(&buf[..want]);
                rem -= want as u64;
            }
            let actual: [u8; 32] = hasher.finalize().into();
            if actual != entry.sha256 {
                return Err(MoelithError::ChecksumMismatch {
                    tile: entry.tile_id(),
                });
            }
        }
    }

    Ok(index)
}

/// Reads the optional RFC-0003 embedded lookahead probes blob from a `.mlt` file.
/// Returns `Ok(None)` when `header.probes_len == 0`.
pub fn read_mlt_probes(path: impl AsRef<Path>) -> Result<Option<Vec<u8>>> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut reader = BufReader::new(file);
    let index = read_mlt_index(&mut reader)?;
    if index.header.probes_len == 0 {
        return Ok(None);
    }
    let end = index
        .header
        .probes_offset
        .checked_add(index.header.probes_len)
        .ok_or_else(|| MoelithError::InvalidFormat("probes range overflow".into()))?;
    if end > file_len {
        return Err(MoelithError::InvalidFormat(
            "probes blob exceeds EOF".into(),
        ));
    }
    let len = usize::try_from(index.header.probes_len)
        .map_err(|_| MoelithError::InvalidFormat("probes blob too large".into()))?;
    reader.seek(SeekFrom::Start(index.header.probes_offset))?;
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    Ok(Some(buf))
}

/// Streams an existing `.mlt` container into `output_path` with a 4096B-aligned RFC-0003
/// `probes_blob` embedded at `FileHeader::probes_offset` (`flags |= MLT_FLAG_HAS_PROBES`).
pub fn embed_probes_into_mlt(
    input_mlt: impl AsRef<Path>,
    output_mlt: impl AsRef<Path>,
    probes_blob: &[u8],
) -> Result<MltIndex> {
    let mut src_file = File::open(&input_mlt)?;
    let orig_index = read_mlt_index(&mut src_file)?;

    let align = u64::from(TILE_ALIGNMENT);
    let manifest_bytes = orig_index.manifest_json.as_bytes();
    let manifest_offset = align;
    let manifest_padded = align_up(manifest_bytes.len() as u64, align)
        .ok_or_else(|| MoelithError::InvalidFormat("manifest size overflow".into()))?
        .max(align);
    let directory_offset = manifest_offset + manifest_padded;
    let dir_bytes = (orig_index.tiles.len() as u64) * (TILE_ENTRY_SIZE as u64);
    let dir_padded = align_up(dir_bytes, align)
        .ok_or_else(|| MoelithError::InvalidFormat("directory size overflow".into()))?
        .max(align);

    let (probes_offset, probes_len, probes_padded, flags) = if probes_blob.is_empty() {
        (
            0u64,
            0u64,
            0u64,
            orig_index.header.flags & !crate::MLT_FLAG_HAS_PROBES,
        )
    } else {
        let p_off = directory_offset + dir_padded;
        let p_len = probes_blob.len() as u64;
        let p_pad = align_up(p_len, align)
            .ok_or_else(|| MoelithError::InvalidFormat("probes size overflow".into()))?
            .max(align);
        (
            p_off,
            p_len,
            p_pad,
            orig_index.header.flags | crate::MLT_FLAG_HAS_PROBES,
        )
    };

    let mut cursor = directory_offset + dir_padded + probes_padded;
    let mut new_entries = Vec::with_capacity(orig_index.tiles.len());
    for entry in &orig_index.tiles {
        let mut updated = *entry;
        updated.file_offset = cursor;
        cursor = cursor
            .checked_add(updated.padded_len)
            .ok_or_else(|| MoelithError::InvalidFormat("container size overflow".into()))?;
        new_entries.push(updated);
    }

    let header = FileHeader {
        format_version: MLT_FORMAT_VERSION,
        flags,
        tile_alignment: TILE_ALIGNMENT,
        manifest_offset,
        manifest_len: manifest_bytes.len() as u64,
        directory_offset,
        tile_count: new_entries.len() as u64,
        probes_offset,
        probes_len,
    };

    let out_file = File::create(&output_mlt)?;
    let mut writer = BufWriter::with_capacity(STREAM_BUF_BYTES, out_file);
    writer.write_all(&header.to_bytes())?;
    write_zero_pad(&mut writer, manifest_offset - HEADER_SIZE as u64)?;
    writer.write_all(manifest_bytes)?;
    write_zero_pad(&mut writer, manifest_padded - manifest_bytes.len() as u64)?;
    for entry in &new_entries {
        writer.write_all(&entry.to_bytes())?;
    }
    write_zero_pad(&mut writer, dir_padded - dir_bytes)?;

    if !probes_blob.is_empty() {
        writer.write_all(probes_blob)?;
        write_zero_pad(&mut writer, probes_padded - probes_len)?;
    }

    let mut copy_buf = vec![0u8; STREAM_BUF_BYTES];
    for orig in &orig_index.tiles {
        src_file.seek(SeekFrom::Start(orig.file_offset))?;
        let mut rem = orig.padded_len;
        while rem > 0 {
            let want = usize::try_from(rem.min(copy_buf.len() as u64)).unwrap_or(copy_buf.len());
            src_file.read_exact(&mut copy_buf[..want])?;
            writer.write_all(&copy_buf[..want])?;
            rem -= want as u64;
        }
    }
    writer.flush()?;

    Ok(MltIndex {
        header,
        manifest_json: orig_index.manifest_json,
        tiles: new_entries,
    })
}

/// Reads and SHA-256 verifies the embedded RFC-0001 §2.4 `SliceKind::Tokenizer` (`MLTTOK01`)
/// tile from `mlt_path`, returning `Ok(None)` if the container does not include one.
pub fn read_mlt_tokenizer(
    mlt_path: impl AsRef<Path>,
) -> Result<Option<crate::tokenizer::BpeTokenizer>> {
    let mut f = File::open(&mlt_path)?;
    let mut br = BufReader::new(&mut f);
    let index = read_mlt_index(&mut br)?;
    let Some(entry) = index
        .tiles
        .iter()
        .find(|e| e.slice_kind == SliceKind::Tokenizer)
    else {
        return Ok(None);
    };
    let len = usize::try_from(entry.byte_len)
        .map_err(|_| MoelithError::InvalidFormat("tokenizer tile length overflow".into()))?;
    let mut payload = vec![0u8; len];
    br.seek(SeekFrom::Start(entry.file_offset))?;
    br.read_exact(&mut payload)?;

    let actual: [u8; 32] = Sha256::digest(&payload).into();
    if actual != entry.sha256 {
        return Err(MoelithError::ChecksumMismatch {
            tile: entry.tile_id(),
        });
    }
    let data = crate::tokenizer::TokenizerData::from_tile_bytes(&payload)?;
    Ok(Some(crate::tokenizer::BpeTokenizer::from_data(data)?))
}
