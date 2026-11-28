//! Core domain types, C11 ABI structs, error types, and trace events for Moelith.

use core::fmt;

/// Mandatory disk/DMA payload alignment in bytes (RFC-0001).
pub const TILE_ALIGNMENT: u32 = 4096;

/// Workspace semantic version string (synchronized with `Cargo.toml` and `c_api.h`).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Physical memory hierarchy tiers managed by `moelith-vtm` (RFC-0002).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryTier {
    /// Tier 0: Discrete GPU VRAM (hot experts, attention, draft head, PQ KV index).
    Vram = 0,
    /// Tier 1: Pinned system RAM (W-TinyLFU + Markov warm cache, CPU GEMM target).
    Ram = 1,
    /// Tier 2: Direct `NVMe` storage (`io_uring` + `O_DIRECT` on `.mlt` tiles).
    Nvme = 2,
    /// Tier 3: Asymmetric LAN / Thunderbolt mesh peer (e.g. Apple Silicon unified memory).
    Mesh = 3,
}

/// Logical tensor slice category inside a `.mlt` container (RFC-0001).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SliceKind {
    /// Primary expert weight slab (e.g. full `Q4_K` / `IQ3_S` or 2-bit `BS2` base).
    Base = 0,
    /// Optional entropy-gated residual refinement slab (+2-bit BS2 delta).
    Delta = 1,
    /// Dense backbone tensor (attention projections, norms, router gates).
    Dense = 2,
    /// Deterministic N-gram / Engram SSD lookup shard.
    NgramTable = 3,
    /// Vision encoder or multimodal projection weights.
    Vision = 4,
    /// Embedded tokenizer vocabulary, merges, special tokens, and chat template (`MLTTOK01`).
    Tokenizer = 5,
}

impl TryFrom<u8> for SliceKind {
    type Error = MoelithError;

    fn try_from(value: u8) -> core::result::Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Base),
            1 => Ok(Self::Delta),
            2 => Ok(Self::Dense),
            3 => Ok(Self::NgramTable),
            4 => Ok(Self::Vision),
            5 => Ok(Self::Tokenizer),
            _ => Err(MoelithError::InvalidFormat(format!(
                "unknown slice_kind byte: {value}"
            ))),
        }
    }
}

/// Supported weight quantization encodings (RFC-0001).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantType {
    Fp16 = 0,
    Bf16 = 1,
    Fp8E4m3 = 2,
    Q4K = 3,
    Iq3S = 4,
    Iq2Xs = 5,
    Bs2Base = 6,
    Bs2Delta = 7,
    F32 = 8,
    Q8_0 = 9,
    Q6K = 10,
    Q5K = 11,
    Q4_0 = 12,
    Tq1_0 = 13,
    /// Composite tile containing sub-tensors with distinct dtypes (recorded in manifest).
    Mixed = 254,
}

impl TryFrom<u8> for QuantType {
    type Error = MoelithError;

    fn try_from(value: u8) -> core::result::Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Fp16),
            1 => Ok(Self::Bf16),
            2 => Ok(Self::Fp8E4m3),
            3 => Ok(Self::Q4K),
            4 => Ok(Self::Iq3S),
            5 => Ok(Self::Iq2Xs),
            6 => Ok(Self::Bs2Base),
            7 => Ok(Self::Bs2Delta),
            8 => Ok(Self::F32),
            9 => Ok(Self::Q8_0),
            10 => Ok(Self::Q6K),
            11 => Ok(Self::Q5K),
            12 => Ok(Self::Q4_0),
            13 => Ok(Self::Tq1_0),
            254 => Ok(Self::Mixed),
            _ => Err(MoelithError::InvalidFormat(format!(
                "unknown quant_type byte: {value}"
            ))),
        }
    }
}

/// C11-ABI-compatible unique tile identifier (`include/moelith/c_api.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileId {
    pub layer_id: u16,
    pub expert_id: u16,
    pub slice_kind: u8,
    pub reserved: [u8; 3],
}

impl TileId {
    pub const GLOBAL_LAYER: u16 = u16::MAX;
    pub const DENSE_EXPERT: u16 = u16::MAX;

    pub const fn new(layer_id: u16, expert_id: u16, slice_kind: SliceKind) -> Self {
        Self {
            layer_id,
            expert_id,
            slice_kind: slice_kind as u8,
            reserved: [0; 3],
        }
    }
}

/// Lock-free hardware telemetry event emitted to `--trace-out`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceEvent {
    pub timestamp_ns: u64,
    pub tile: TileId,
    pub tier: MemoryTier,
    pub bytes: u64,
    pub hit: bool,
}

/// Top-level error type across Moelith crates.
#[derive(Debug)]
pub enum MoelithError {
    InvalidArg(String),
    Io(std::io::Error),
    InvalidFormat(String),
    ChecksumMismatch { tile: TileId },
    OutOfMemory { tier: MemoryTier, requested: usize },
    Unsupported(String),
}

impl fmt::Display for MoelithError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArg(msg) => write!(f, "invalid argument: {msg}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::InvalidFormat(msg) => write!(f, "invalid format: {msg}"),
            Self::ChecksumMismatch { tile } => write!(f, "checksum mismatch for tile {tile:?}"),
            Self::OutOfMemory { tier, requested } => {
                write!(f, "out of memory on {tier:?} requesting {requested} bytes")
            }
            Self::Unsupported(msg) => write!(f, "unsupported: {msg}"),
        }
    }
}

impl std::error::Error for MoelithError {}

impl From<std::io::Error> for MoelithError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

pub type Result<T> = core::result::Result<T, MoelithError>;

/// Rounds `value` up to the next multiple of `alignment` (must be power of two).
pub const fn align_up(value: u64, alignment: u64) -> Option<u64> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return None;
    }
    let mask = alignment - 1;
    match value.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_id_matches_c_abi_layout() {
        assert_eq!(core::mem::size_of::<TileId>(), 8);
        assert_eq!(core::mem::align_of::<TileId>(), 2);
    }

    #[test]
    fn align_up_rounds_to_4096() {
        assert_eq!(align_up(0, 4096), Some(0));
        assert_eq!(align_up(1, 4096), Some(4096));
        assert_eq!(align_up(4096, 4096), Some(4096));
        assert_eq!(align_up(4097, 4096), Some(8192));
        assert_eq!(align_up(1, 3), None);
    }
}
