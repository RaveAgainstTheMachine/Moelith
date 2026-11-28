# Native Compute Kernels Directory

Isolated silicon micro-kernels compiled via `build.rs` and exposed to `moelith-kernels` strictly through narrow `extern "C"` C11 signatures:

- `cuda/` — NVIDIA CUDA C++ / PTX kernels (`SM89` Ada / `SM90` Hopper / `SM100` Blackwell): fused `Q4_K`/`IQ3_S`/`BS2+2` dequant-GEMM, coalesced MoE expert dispatch, FlashAttention/GDN.
- `metal/` — Apple Silicon Metal MSL shaders (`.metal`) + Accelerate/AMX hooks for unified-memory warm-expert peers.
- `cpu/` — C11 AVX-512 / AMX / NEON cold-expert GEMV/GEMM micro-kernels for compute-where-it-lives execution in pinned Tier-1 RAM.

**Rule (`AGENTS.md` §3):** Every kernel added here must include a standalone numerical parity unit test against the FP32 reference oracle in `crates/moelith-kernels/src/lib.rs` (`max_abs_err < 1e-4` for FP16/BF16, documented quant tolerance for quantized formats).
