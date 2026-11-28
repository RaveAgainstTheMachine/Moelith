//! Zero-copy GGUF v2/v3 metadata and tensor table parser.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use moelith_core::{MoelithError, QuantType, Result, align_up};

/// Magic bytes for GGUF containers (`"GGUF"`).
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// Default GGUF tensor data alignment when `general.alignment` is absent.
pub const DEFAULT_GGUF_ALIGNMENT: u64 = 32;
/// Maximum array length materialized in memory for metadata values (larger arrays are summarized).
const MAX_INLINE_ARRAY_LEN: usize = 64;

/// Subset of GGUF metadata values retained in memory.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    /// Large array (e.g. tokenizer vocabulary) skipped on parse to keep RAM usage O(1),
    /// retaining `file_offset` for on-demand extraction.
    LargeArray {
        elem_type: u32,
        len: u64,
        file_offset: u64,
    },
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Parsed tensor descriptor from a GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Offset relative to `GgufFile::data_offset`.
    pub rel_offset: u64,
    /// Exact serialized byte length computed from `dims` and `ggml_type`.
    pub byte_len: u64,
}

/// Parsed GGUF v2/v3 header, metadata KV map, and tensor table.
#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub file_len: u64,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
}

/// Returns `(block_size_elements, block_size_bytes)` for a GGML tensor type ID.
pub fn ggml_type_layout(ggml_type: u32) -> Result<(u64, u64)> {
    match ggml_type {
        0 | 26 => Ok((1, 4)),      // F32 / I32
        1 | 25 | 30 => Ok((1, 2)), // F16 / I16 / BF16
        2 | 20 => Ok((32, 18)),    // Q4_0 / IQ4_NL
        3 => Ok((32, 20)),         // Q4_1
        6 => Ok((32, 22)),         // Q5_0
        7 => Ok((32, 24)),         // Q5_1
        8 => Ok((32, 34)),         // Q8_0
        9 => Ok((32, 36)),         // Q8_1
        10 => Ok((256, 84)),       // Q2_K
        11 | 21 => Ok((256, 110)), // Q3_K / IQ3_S
        12 => Ok((256, 144)),      // Q4_K
        13 => Ok((256, 176)),      // Q5_K
        14 => Ok((256, 210)),      // Q6_K
        15 => Ok((256, 292)),      // Q8_K
        16 | 35 => Ok((256, 66)),  // IQ2_XXS / TQ2_0
        17 => Ok((256, 74)),       // IQ2_XS
        18 => Ok((256, 98)),       // IQ3_XXS
        19 => Ok((256, 50)),       // IQ1_S
        22 => Ok((256, 82)),       // IQ2_S
        23 => Ok((256, 136)),      // IQ4_XS
        24 => Ok((1, 1)),          // I8
        27 | 28 => Ok((1, 8)),     // I64 / F64
        29 => Ok((256, 56)),       // IQ1_M
        34 => Ok((256, 54)),       // TQ1_0
        39 => Ok((32, 17)),        // MXFP4
        other => Err(MoelithError::Unsupported(format!(
            "unsupported ggml_type id: {other}"
        ))),
    }
}

/// Maps a GGML tensor type ID to RFC-0001 `QuantType`.
pub const fn map_ggml_to_quant_type(ggml_type: u32) -> QuantType {
    match ggml_type {
        0 => QuantType::F32,
        1 => QuantType::Fp16,
        2 => QuantType::Q4_0,
        8 => QuantType::Q8_0,
        12 => QuantType::Q4K,
        13 => QuantType::Q5K,
        14 => QuantType::Q6K,
        17 => QuantType::Iq2Xs,
        21 => QuantType::Iq3S,
        30 => QuantType::Bf16,
        34 => QuantType::Tq1_0,
        _ => QuantType::Mixed,
    }
}

/// Computes exact byte length of a GGML tensor from its dimensions and type ID.
pub fn ggml_tensor_byte_len(dims: &[u64], ggml_type: u32) -> Result<u64> {
    if dims.is_empty() {
        return Err(MoelithError::InvalidFormat(
            "GGUF tensor has zero dimensions".into(),
        ));
    }
    let (block_elems, block_bytes) = ggml_type_layout(ggml_type)?;
    let ne0 = dims[0];
    if !ne0.is_multiple_of(block_elems) {
        return Err(MoelithError::InvalidFormat(format!(
            "tensor innermost dim {ne0} not divisible by block size {block_elems} for ggml_type {ggml_type}"
        )));
    }
    let blocks_per_row = ne0 / block_elems;
    let row_bytes = blocks_per_row
        .checked_mul(block_bytes)
        .ok_or_else(|| MoelithError::InvalidFormat("GGUF row_bytes overflow".into()))?;
    let mut n_rows: u64 = 1;
    for &d in &dims[1..] {
        n_rows = n_rows
            .checked_mul(d)
            .ok_or_else(|| MoelithError::InvalidFormat("GGUF dims product overflow".into()))?;
    }
    row_bytes
        .checked_mul(n_rows)
        .ok_or_else(|| MoelithError::InvalidFormat("GGUF tensor byte_len overflow".into()))
}

impl GgufFile {
    /// Opens and parses a GGUF v2/v3 file's header, metadata, and tensor directory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut reader = BufReader::with_capacity(256 * 1024, file);
        Self::parse(&mut reader, file_len)
    }

    /// Parses GGUF v2/v3 metadata and tensor table from any seekable reader.
    pub fn parse<R: Read + Seek>(reader: &mut R, file_len: u64) -> Result<Self> {
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if magic != GGUF_MAGIC {
            return Err(MoelithError::InvalidFormat("bad GGUF magic".into()));
        }

        let version = read_u32(reader)?;
        if version != 2 && version != 3 {
            return Err(MoelithError::Unsupported(format!(
                "unsupported GGUF version: {version}"
            )));
        }

        let tensor_count = read_u64(reader)?;
        let metadata_kv_count = read_u64(reader)?;

        let mut metadata = BTreeMap::new();
        for _ in 0..metadata_kv_count {
            let key = read_gguf_string(reader)?;
            let value_type = read_u32(reader)?;
            let value = read_gguf_value(reader, value_type)?;
            metadata.insert(key, value);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .unwrap_or(DEFAULT_GGUF_ALIGNMENT);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(MoelithError::InvalidFormat(format!(
                "invalid GGUF alignment: {alignment}"
            )));
        }

        let count = usize::try_from(tensor_count)
            .map_err(|_| MoelithError::InvalidFormat("GGUF tensor_count too large".into()))?;
        let mut tensors = Vec::with_capacity(count);
        for _ in 0..count {
            let name = read_gguf_string(reader)?;
            let n_dims = read_u32(reader)?;
            if n_dims == 0 || n_dims > 8 {
                return Err(MoelithError::InvalidFormat(format!(
                    "invalid GGUF n_dims={n_dims} for tensor {name}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(read_u64(reader)?);
            }
            let ggml_type = read_u32(reader)?;
            let rel_offset = read_u64(reader)?;
            let byte_len = ggml_tensor_byte_len(&dims, ggml_type)?;
            tensors.push(GgufTensorInfo {
                name,
                dims,
                ggml_type,
                rel_offset,
                byte_len,
            });
        }

        let pos = reader.stream_position()?;
        let data_offset = align_up(pos, alignment)
            .ok_or_else(|| MoelithError::InvalidFormat("GGUF data_offset overflow".into()))?;

        // Validate all tensor ranges lie within file_len.
        for t in &tensors {
            let abs_start = data_offset
                .checked_add(t.rel_offset)
                .ok_or_else(|| MoelithError::InvalidFormat("GGUF tensor offset overflow".into()))?;
            let abs_end = abs_start
                .checked_add(t.byte_len)
                .ok_or_else(|| MoelithError::InvalidFormat("GGUF tensor end overflow".into()))?;
            if abs_end > file_len {
                return Err(MoelithError::InvalidFormat(format!(
                    "GGUF tensor '{}' range {}..{} exceeds file length {}",
                    t.name, abs_start, abs_end, file_len
                )));
            }
        }

        Ok(Self {
            version,
            alignment,
            data_offset,
            file_len,
            metadata,
            tensors,
        })
    }

    pub fn architecture(&self) -> &str {
        self.metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .unwrap_or("unknown")
    }

    /// Reads full tokenizer metadata arrays lazily from `path` using recorded `LargeArray` offsets.
    pub fn extract_tokenizer(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<Option<crate::tokenizer::TokenizerData>> {
        if !self.metadata.contains_key("tokenizer.ggml.tokens") {
            return Ok(None);
        }
        let mut br = BufReader::new(File::open(path)?);
        let tokens = read_string_array_meta(&self.metadata, "tokenizer.ggml.tokens", &mut br)?;
        if tokens.is_empty() {
            return Ok(None);
        }
        let merges = read_string_array_meta(&self.metadata, "tokenizer.ggml.merges", &mut br)?;
        let scores = read_f32_array_meta(&self.metadata, "tokenizer.ggml.scores", &mut br)?;
        let token_type = read_i32_array_meta(&self.metadata, "tokenizer.ggml.token_type", &mut br)?;

        Ok(Some(crate::tokenizer::TokenizerData {
            model: self
                .metadata
                .get("tokenizer.ggml.model")
                .and_then(GgufValue::as_str)
                .unwrap_or("gpt2")
                .to_owned(),
            pre: self
                .metadata
                .get("tokenizer.ggml.pre")
                .and_then(GgufValue::as_str)
                .unwrap_or("")
                .to_owned(),
            tokens,
            merges,
            scores,
            token_type,
            bos_token_id: self
                .metadata
                .get("tokenizer.ggml.bos_token_id")
                .and_then(GgufValue::as_u64)
                .map(|v| v as u32),
            eos_token_id: self
                .metadata
                .get("tokenizer.ggml.eos_token_id")
                .and_then(GgufValue::as_u64)
                .map(|v| v as u32),
            pad_token_id: self
                .metadata
                .get("tokenizer.ggml.padding_token_id")
                .and_then(GgufValue::as_u64)
                .map(|v| v as u32),
            add_bos_token: self
                .metadata
                .get("tokenizer.ggml.add_bos_token")
                .and_then(GgufValue::as_bool),
            add_eos_token: self
                .metadata
                .get("tokenizer.ggml.add_eos_token")
                .and_then(GgufValue::as_bool),
            chat_template: self
                .metadata
                .get("tokenizer.chat_template")
                .and_then(GgufValue::as_str)
                .map(str::to_owned),
        }))
    }
}

fn read_string_array_meta<R: Read + Seek>(
    metadata: &BTreeMap<String, GgufValue>,
    key: &str,
    r: &mut R,
) -> Result<Vec<String>> {
    match metadata.get(key) {
        Some(GgufValue::Array(items)) => Ok(items
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect()),
        Some(GgufValue::LargeArray {
            elem_type: 8,
            len,
            file_offset,
        }) => {
            r.seek(SeekFrom::Start(*file_offset))?;
            let n = usize::try_from(*len)
                .map_err(|_| MoelithError::InvalidFormat("GGUF string array overflow".into()))?;
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(read_gguf_string(r)?);
            }
            Ok(out)
        }
        None | Some(_) => Ok(Vec::new()),
    }
}

fn read_f32_array_meta<R: Read + Seek>(
    metadata: &BTreeMap<String, GgufValue>,
    key: &str,
    r: &mut R,
) -> Result<Vec<f32>> {
    match metadata.get(key) {
        Some(GgufValue::Array(items)) => Ok(items
            .iter()
            .filter_map(|v| match *v {
                GgufValue::F32(f) => Some(f),
                _ => None,
            })
            .collect()),
        Some(GgufValue::LargeArray {
            elem_type: 6,
            len,
            file_offset,
        }) => {
            r.seek(SeekFrom::Start(*file_offset))?;
            let n = usize::try_from(*len)
                .map_err(|_| MoelithError::InvalidFormat("GGUF f32 array overflow".into()))?;
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(f32::from_bits(read_u32(r)?));
            }
            Ok(out)
        }
        None | Some(_) => Ok(Vec::new()),
    }
}

fn read_i32_array_meta<R: Read + Seek>(
    metadata: &BTreeMap<String, GgufValue>,
    key: &str,
    r: &mut R,
) -> Result<Vec<i32>> {
    match metadata.get(key) {
        Some(GgufValue::Array(items)) => Ok(items
            .iter()
            .filter_map(|v| match *v {
                GgufValue::I32(i) => Some(i),
                GgufValue::U32(u) => Some(u.cast_signed()),
                _ => None,
            })
            .collect()),
        Some(GgufValue::LargeArray {
            elem_type: 4 | 5,
            len,
            file_offset,
        }) => {
            r.seek(SeekFrom::Start(*file_offset))?;
            let n = usize::try_from(*len)
                .map_err(|_| MoelithError::InvalidFormat("GGUF i32 array overflow".into()))?;
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(read_u32(r)?.cast_signed());
            }
            Ok(out)
        }
        None | Some(_) => Ok(Vec::new()),
    }
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)?;
    let len_usize = usize::try_from(len)
        .map_err(|_| MoelithError::InvalidFormat("GGUF string length overflow".into()))?;
    if len_usize > 16 * 1024 * 1024 {
        return Err(MoelithError::InvalidFormat(format!(
            "GGUF string too large: {len_usize} bytes"
        )));
    }
    let mut buf = vec![0u8; len_usize];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf)
        .map_err(|_| MoelithError::InvalidFormat("GGUF string is not valid UTF-8".into()))
}

fn skip_gguf_value<R: Read + Seek>(r: &mut R, value_type: u32) -> Result<()> {
    match value_type {
        0 | 1 | 7 => {
            r.seek(SeekFrom::Current(1))?;
            Ok(())
        }
        2 | 3 => {
            r.seek(SeekFrom::Current(2))?;
            Ok(())
        }
        4..=6 => {
            r.seek(SeekFrom::Current(4))?;
            Ok(())
        }
        10..=12 => {
            r.seek(SeekFrom::Current(8))?;
            Ok(())
        }
        8 => {
            let len = read_u64(r)?;
            let skip = i64::try_from(len)
                .map_err(|_| MoelithError::InvalidFormat("GGUF string skip overflow".into()))?;
            r.seek(SeekFrom::Current(skip))?;
            Ok(())
        }
        9 => {
            let elem_type = read_u32(r)?;
            let len = read_u64(r)?;
            skip_gguf_array_elements(r, elem_type, len)
        }
        other => Err(MoelithError::InvalidFormat(format!(
            "unknown GGUF value type: {other}"
        ))),
    }
}

fn skip_gguf_array_elements<R: Read + Seek>(r: &mut R, elem_type: u32, len: u64) -> Result<()> {
    let fixed_elem_size: Option<u64> = match elem_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    };
    if let Some(sz) = fixed_elem_size {
        let total = len
            .checked_mul(sz)
            .and_then(|v| i64::try_from(v).ok())
            .ok_or_else(|| MoelithError::InvalidFormat("GGUF array skip overflow".into()))?;
        r.seek(SeekFrom::Current(total))?;
        return Ok(());
    }
    for _ in 0..len {
        skip_gguf_value(r, elem_type)?;
    }
    Ok(())
}

fn read_gguf_value<R: Read + Seek>(r: &mut R, value_type: u32) -> Result<GgufValue> {
    match value_type {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_u8(r)?.cast_signed())),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_u16(r)?.cast_signed())),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_u32(r)?.cast_signed())),
        6 => Ok(GgufValue::F32(f32::from_bits(read_u32(r)?))),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::String(read_gguf_string(r)?)),
        9 => {
            let elem_type = read_u32(r)?;
            let len = read_u64(r)?;
            if len as usize > MAX_INLINE_ARRAY_LEN {
                let file_offset = r.stream_position()?;
                skip_gguf_array_elements(r, elem_type, len)?;
                Ok(GgufValue::LargeArray {
                    elem_type,
                    len,
                    file_offset,
                })
            } else {
                let mut items = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    items.push(read_gguf_value(r, elem_type)?);
                }
                Ok(GgufValue::Array(items))
            }
        }
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_u64(r)?.cast_signed())),
        12 => Ok(GgufValue::F64(f64::from_bits(read_u64(r)?))),
        other => Err(MoelithError::InvalidFormat(format!(
            "unknown GGUF value type: {other}"
        ))),
    }
}
