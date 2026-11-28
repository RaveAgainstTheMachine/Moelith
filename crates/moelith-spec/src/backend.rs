//! Decoupled compute backend and execution placement abstractions (Phase 6 `v0.6.0`).
//!
//! `ComputeBackend` selects the local arithmetic kernel implementation (`Cpu` vs `Cuda`),
//! independent of `ExecutionPlacement` (`Local` vs `RemoteMesh`) and `MemoryTier` (`Vram`, `Ram`, `Nvme`, `Mesh`).

use moelith_core::{MoelithError, Result};

/// Local arithmetic compute backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ComputeBackend {
    /// Automatically selects `Cuda` when CUDA kernels are compiled and Tier-0 VRAM is active;
    /// otherwise selects `Cpu`.
    #[default]
    Auto,
    /// Portable C11 + `rayon` CPU compute backend.
    Cpu,
    /// Native GPU-resident CUDA `*_dev` compute backend (requires `nvcc` build + active VRAM pool).
    Cuda,
}

impl ComputeBackend {
    /// Parses a CLI / JSON backend selector (`"auto"`, `"cpu"`, `"cuda"`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" | "gpu" => Ok(Self::Cuda),
            other => Err(MoelithError::InvalidArg(format!(
                "unknown compute backend '{other}' (expected auto|cpu|cuda)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
        }
    }

    /// Resolves `Auto` into a concrete backend (`Cpu` or `Cuda`), failing explicitly if `Cuda`
    /// was requested without compiled CUDA kernels or an active Tier-0 VRAM pool.
    pub fn resolve(self, cuda_kernels_compiled: bool, vram_pool_active: bool) -> Result<Self> {
        match self {
            Self::Cpu => Ok(Self::Cpu),
            Self::Cuda => {
                if !cuda_kernels_compiled {
                    return Err(MoelithError::Unsupported(
                        "CUDA backend requested but moelith-kernels was compiled without CUDA"
                            .into(),
                    ));
                }
                if !vram_pool_active {
                    return Err(MoelithError::Unsupported(
                        "CUDA backend requested but Tier-0 VRAM pool is inactive (set vram_bytes > 0)"
                            .into(),
                    ));
                }
                Ok(Self::Cuda)
            }
            Self::Auto => {
                if cuda_kernels_compiled && vram_pool_active {
                    Ok(Self::Cuda)
                } else {
                    Ok(Self::Cpu)
                }
            }
        }
    }
}

/// Logical execution locality, decoupled from [`ComputeBackend`] (a remote mesh peer may itself
/// run CUDA, Metal, or CPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutionPlacement {
    #[default]
    Local,
    RemoteMesh,
}
