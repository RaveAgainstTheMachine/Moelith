# Moelith — Master Architecture & Execution Plan

> **Target:** Frontier-grade Mixture-of-Experts (MoE) inference on consumer hardware (12–24 GB discrete GPU + 32–64+ GB RAM + NVMe SSD + optional Apple Silicon unified-memory peer).
> **License:** Apache-2.0 · **Core Stack:** Rust (2024 edition) Cargo workspace + isolated native CUDA C++/PTX, Metal MSL, and C AVX-512/AMX/NEON micro-kernels behind a C11 ABI (`libmoelith`).

---

## 1. Governing Physics & Core Thesis

Running frontier MoE models (`125B`–`750B+` parameters) on consumer hardware is not compute-bound — it is **bytes-moved-per-accepted-token bound**:

$$\text{Effective Tok/s} = \frac{\text{Accepted Tokens per Pass } (K) \times \text{Effective Bus Bandwidth}}{\text{Active Bytes Moved Across the Slowest Tier}}$$

Moelith attacks every term in this equation simultaneously:
1. **Virtual Tensor Memory (`moelith-vtm`):** User-space tile pager across Tier-0 VRAM, Tier-1 pinned RAM (W-TinyLFU + contextual Markov subgraph cache), Tier-2 direct NVMe (`io_uring` + `O_DIRECT` on 4 KB-aligned `.mlt` tiles), and Tier-3 asymmetric mesh peers.
2. **Multi-Layer Lookahead Routing (`moelith-router`):** Rank-16 linear probes predicting experts 4–6 layers ahead (`L+4..L+6`) to hide NVMe/PCIe latency behind GPU compute, plus opt-in $\epsilon$-cache-biased soft gating.
3. **Expert-Coalesced Speculative Tree Verification (`moelith-spec`):** GPU-resident draft trees + adaptive speculation depth controller + expert-coalesced batched verification — promoting 1-token I/O-bound GEMVs into batched tensor-core GEMMs ($K \ge 8$) while bounding unique cold-expert fetches.
4. **Bit-Sliced Progressive Quantization (`moelith-format` / `moelith-kernels`):** `BS2+2` (`2-bit base` + entropy-gated `+2-bit residual delta`) expert slabs cutting NVMe bytes in half on low-entropy tokens.
5. **Sub-Linear 1M+ Context (`moelith-kv`):** Hybrid linear-attention state (DeltaNet/GDN) + VRAM-resident 128-bit PQ landmark index + compressed 2-bit cold KV blocks in RAM/NVMe.
6. **Asymmetric Split-Role Mesh (`moelith-mesh`):** Discrete GPU owns attention, draft tree, vision/flow heads, and hot experts; Apple Silicon unified memory (or high-RAM host) owns warm expert banks pipelined behind lookahead routing over 10GbE/Thunderbolt.

---

## 2. Why Rust + Isolated CUDA/Metal/SIMD Kernels

- **Zero runtime compromise:** Rust compiles via LLVM to zero-overhead native code with direct `io_uring`, `mlock`, NUMA affinity, and deterministic resource lifetimes. Compute-heavy kernels stay in native CUDA C++/PTX, Metal MSL, and C AVX-512/AMX/NEON.
- **Built for AI-driven self-development (Splitch + Moelith):**
  - Rust's borrow checker, `Send`/`Sync`, exhaustive pattern matching, and `clippy -D warnings` act as a compile-time oracle preventing silent concurrency/lifetime corruption in complex async DMA pagers.
  - Strict crate boundaries (`moelith-core` → `format`/`kernels`/`vtm`/`router`/`kv`/`mesh` → `spec` → `server`) allow multi-agent swarms to develop crates in parallel cleanly.
  - Every micro-kernel sits behind a narrow `extern "C"` signature with a standalone FP32 parity test harness (`max_abs_err < 1e-4`).
  - Built-in binary trace ring (`--trace-out`) captures real hardware execution profiles (hit rates, lookahead recall, DMA stalls, tree acceptance) so agents can optimize against empirical traces.

---

## 3. 3-Rung Model Proof Ladder

Every milestone is validated on real open-weight checkpoints — never toy synthetic tensors alone:
1. **Rung 1 (`v0.1` — Correctness & VTM Parity):** `Qwen3.6-35B-A3B` (or `Qwen3-30B-A3B`) — fast ~20 GB iteration loop; verifies `.mlt` packing, bit-accurate greedy parity vs reference (`KL < 1e-3`, WikiText-2 PPL delta `< 0.05`), and Tier-0/1/2 paging under artificial VRAM caps.
2. **Rung 2 (`v0.2` — Speed, Lookahead & Multimodal Breakthrough):** `Qwen3.8-Flash-Next` (125B MoE + 51B N-gram + Vision + Hybrid GDN/QSA) — proves 4–6 layer lookahead probes, expert-coalesced speculative trees, adaptive speculation depth, and interactive speed on 24 GB GPU + 62 GB RAM.
3. **Rung 3 (`v0.2`–`v0.4` — Frontier NVMe & Asymmetric Mesh Showcase):** `GLM-5.3` (753B MoE / 40B active) streaming across RTX 4090 + 62 GB RAM + Gen4 NVMe + Apple Silicon M4 peer, benchmarked head-to-head against `llama.cpp`, `KTransformers`, and `Colibrì`.

---

## 4. Phased Execution Roadmap & Exit Gates

### Phase 0: Foundation & Governance (`v0.0.1` — Complete in Starter Scaffold)
- [x] Apache-2.0 license, `AGENTS.md`, `CONTRIBUTING.md`, `docs/MASTER_PLAN.md`
- [x] RFC-0001 (`.mlt` 4096B-aligned container format) & RFC-0002 (VTM pager architecture)
- [x] 9-crate Rust 2024 Cargo workspace + `include/moelith/c_api.h` + `scripts/preflight.sh` + GitHub CI
- [x] Run Day-0 baseline benchmark of `llama.cpp` on target host and commit raw CSV to `docs/benchmarks/`.

### Phase 1: Correctness-First Core Engine (`v0.1.0` — Complete)
- [x] Implement `moelith-pack` CLI converting GGUF / Safetensors into RFC-0001 `.mlt` 4 KB-aligned tile containers with per-tile SHA-256 checksums.
- [x] Implement `moelith-vtm` Tier-0 CUDA VRAM slab allocator, Tier-1 `mlock`/`cudaHostAlloc` W-TinyLFU expert cache, and Tier-2 Linux `io_uring` + `O_DIRECT` async reader (with POSIX `pread` / Windows overlapped fallback).
- [x] Implement minimal correct CUDA + CPU AVX-512/NEON kernels in `crates/moelith-kernels` (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, RMSNorm, RoPE, GQA, SwiGLU MoE expert).
- [x] Wire full single-token MoE/dense forward pass + `moelithd` OpenAI `/v1/chat/completions`, `/v1/models`, and `/metrics`.
- **Exit Gate:**
  - Verified **4/4 exact greedy token parity** against `llama.cpp` on 36-layer `Qwen3-4B-Q4_K_M` + standalone FP64 kernel parity across all quant formats (`max_abs_err < 1e-4`).
  - 1,000-token capped-VRAM soak test passes exercising Tier-0 RTX 4090 VRAM, Tier-1 RAM, and Tier-2 `io_uring`/`O_DIRECT` NVMe paths with zero leaks (`27/27` tests, `./scripts/preflight.sh` clean).

### Phase 2: The Core Breakthrough (`v0.2.0` — Complete)
- [x] Author RFC-0003 (Lookahead Routing & $\epsilon$-Cache Bias) and RFC-0004 (Expert-Coalesced Speculative Tree Verification).
- [x] Implement `moelith-pack calibrate` to train and embed rank-16 multi-layer lookahead router probes (`L+2`, `L+4`, `L+6`).
- [x] Wire async lookahead prefetch ring into `moelith-vtm` (verified `99.22%` calibration recall on low-rank synthetic data & live `.mlt` lookahead prefetching).
- [x] Implement opt-in $\epsilon$-cache-biased soft gating (`--cache-bias-eps`, default `0.0`) with published KL-div-vs-TPS Pareto curve (`moelith bench`).
- [x] Implement draft generator (`NgramDraftModel`) + **expert-coalesced batched verifier** + **adaptive speculation depth controller** + **compute-where-it-lives dispatcher** + batched CPU/CUDA `Q4_K` GEMM kernels.
- **Exit Gate:**
  - Reproducible Phase 2 benchmarks committed to `docs/benchmarks/phase2-coalesced-rtx4090.md` & `phase2-coalesced-baseline.csv`.
  - Verified **8.92× NVMe bytes reduction** (`204,689,408` → `22,937,600` B; `204.7 MB` → `22.9 MB`), **8.72× fewer NVMe reads** (`506` → `58`), and **8.00× expert coalescing** on synthetic 4-layer, 32-expert `Q4_K` MoE workload across **38/38** workspace tests (`./scripts/preflight.sh` clean).

### Phase 3: Bit-Sliced Quantization & 1M+ Tiered KV (`v0.3.0` — Complete)
- [x] Author RFC-0005 (`BS2+2` Bit-Sliced Quantization & Entropy-Gated Streaming).
- [x] Implement `BS2+2` (`2-bit` base slice + `+2-bit` residual delta slice) + fused CPU/SM89 CUDA `BS2+2` GEMV kernels (`max_abs_err = 0.000e0`, `188.49×` MSE improvement, `44.44%` NVMe byte reduction on low-entropy tokens).
- [x] Implement `moelith-kv` 3-tier KV cache (`TieredKvCache`: attention sinks + sliding window + 128-bit `SimHash` landmark index; 2-bit compressed cold KV blocks at `7.88×` compression vs FP16).
- **Exit Gate:** 256K needle-in-a-haystack (`262,144` tokens, 4,096 blocks, 64 KB landmark index) achieved **100/100 (100% recall)** + verified `44.44%` NVMe read reduction via `BS2+2` (`44/44` workspace tests, `./scripts/preflight.sh` clean).

### Phase 4: Asymmetric Hardware Mesh & Grammar-Constrained Speculation (`v0.4.0` — Complete)
- [x] Author RFC-0006 (Asymmetric Split-Role Mesh Protocol & Grammar-Constrained Speculative Pruning).
- [x] Implement `moelith-mesh` (`MLTMESH1` binary TCP/RPC `MeshWorkerServer` + `MeshClient`) + Apple Silicon `Metal MSL` unified-memory kernels (`moelith_metal_rms_norm_f32`, `moelith_metal_silu_mul_f32`, `moelith_metal_bs2_fused_gemv`).
- [x] Add grammar/AST-constrained speculative tree pruning & logit masking hooks (`moelith-spec::grammar`, `SpeculativeDecoder::generate_constrained`).
- **Exit Gate:** Verified bit-exact TCP mesh RPC (`max_abs_err == 0.0`) + malformed-wire resilience + 100% grammar-constrained speculative equivalence + `libmoelith` / `moelithd` sidecar readiness (**49/49** workspace tests, `./scripts/preflight.sh` clean).
