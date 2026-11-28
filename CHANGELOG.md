# Changelog

All notable changes to **Moelith** are documented in this file.
This project adheres to [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html), enforced automatically across `Cargo.toml`, `include/moelith/c_api.h`, `AGENTS.md`, and `CHANGELOG.md` by `./scripts/preflight.sh`.

## [0.5.0] - 2026-11-28

### Phase 5: Consolidation & Real Conversational CPU Inference (Milestones 5A–5C)
- **GGUF Quant Audit & Teacher-Forced Logit Parity (`5A`):** Exported `SUPPORTED_GEMV_TYPES` / `SUPPORTED_ROW_TYPES` (with exhaustive `0..=40` test), added `moelith info --gguf [--strict]`, FP64 log-softmax `kl_divergence_logits`, `moelith eval-tokens --compare-logits` / `--dump-logits` (`MLTLOG01`), and `tests/parity/check_llamacpp_parity.py` + `dump_llama_logits.c` linking system `libllama.so` (`b1b770d90d`). Verified `Qwen3-4B-Q4_K_M` teacher-forced parity at **`mean_kl = 8.240242e-4` (`< 1e-3`)**, **`13/13` top-1**, **`11/11` clear-margin (`>= 0.5` logits)** vs `llama.cpp` GPU (`docs/benchmarks/tier1-parity-qwen3-4b.md`). Reconciled Phase 2 CSV ratios (`8.92×` verified via `scripts/verify_benchmark_ratios.py`) and updated `README.md` with an honest Subsystem Status Matrix.
- **RFC-0001 `SliceKind::Tokenizer` (`MLTTOK01`), Full GGUF BPE & Hardening (`5B`):** Amended RFC-0001 §2.4 with `SliceKind::Tokenizer = 5` (`MLTTOK01`, 4096 B-aligned, SHA-256 verified). Implemented native Byte-Level BPE (`fancy-regex`) + model-provided Jinja2 chat templates (`minijinja` + `minijinja-contrib` `pycompat`, `enable_thinking` toggle) + multi-byte UTF-8 streaming decode — verified **8/8 bit-exact parity** against `llama-tokenize` on committed untrimmed Apache-2.0 `qwen3_vocab_only.gguf` CI fixture. Added persistent `rayon` row-parallel CPU GEMV (`rows >= 1024`, `MOELITH_THREADS`), `bytemuck` zero-copy weight views, precomputed `RopeTable`, explicit `qwen3`/`qwen3moe` arch gating, hard `LayerKvCache` context limit, and bounded `VtmEngine::trace_ring` (`16,384` events).
- **Real Per-Token Streaming `moelithd` & Explicit Concurrency (`5C`):** Replaced placeholder token output with real prompt prefill, true per-token `Connection: close` SSE streaming, stop-token/stop-string truncation, pre-prefill `400` context-limit rejection, `422` on `TileOnly`, lock-free `/health`/`/models`/`/metrics`, `503 Busy` (`Retry-After: 1`) contention guard, `catch_unwind` panic-and-unload recovery, and bounded TCP connections. Verified live `Qwen3-4B-Q4_K_M` streaming chat (`"The capital of France is Paris."`, `246.4 ms` load, `0.59 tok/s` prefill / `0.61 tok/s` decode at `MOELITH_THREADS=8`, `docs/benchmarks/v0.5.0-cpu-qwen3-4b.md`).

## [0.4.0] - 2026-11-28

### Phase 4: Asymmetric Hardware Mesh, Metal MSL & Grammar-Constrained Speculative Pruning
- **RFC-0006:** Authored `docs/rfcs/0006-asymmetric-split-role-mesh.md`.
- **Asymmetric Split-Role TCP Mesh (`moelith-mesh`):** Implemented zero-trust `MLTMESH1` 40-byte wire framing (`MeshFrameHeader`, `MeshOpcode`, 64 MiB payload cap), `ExpertExecutor` trait, persistent `TCP_NODELAY` `MeshWorkerServer`, and `MeshClient` (`ping`, `execute_expert_remote`). Verified bit-exact `f32` parity (`max_abs_err == 0.0`) over live loopback TCP + graceful `MeshOpcode::Error` recovery on malformed frames.
- **Apple Silicon Metal MSL Unified-Memory Kernels (`moelith-kernels`):** Added `crates/moelith-kernels/kernels/metal/moelith_metal_kernels.metal` (`moelith_metal_rms_norm_f32`, `moelith_metal_silu_mul_f32`, and fused `moelith_metal_bs2_fused_gemv`).
- **Grammar / AST-Constrained Speculative Pruning (`moelith-spec`):** Implemented `TokenConstraint`, `AllowedTokenSet`, `apply_logit_mask`, `prune_draft_tokens`, and `SpeculativeDecoder::generate_constrained` (verified 100% allowlist compliance and bit-identical equivalence to constrained sequential greedy decoding; **49/49** workspace tests passing).

## [0.3.0] - 2026-11-28

### Phase 3: Bit-Sliced Quantization (`BS2+2`) & 3-Tier 1M+ Landmark KV Cache
- **RFC-0005:** Authored `docs/rfcs/0005-bs2-bitsliced-quant-and-tiered-kv.md`.
- **`BS2+2` Bit-Sliced Progressive Quantization (`moelith-kernels`):** Implemented `quantize_f32_to_bs2_pair` (`BS2_BASE` 10 B/32 elems + `BS2_DELTA` 8 B/32 elems), entropy-gated `should_fetch_bs2_delta` (**44.44% NVMe byte reduction** when delta skipped), C11 CPU `cpu_bs2_base_gemv` & `cpu_bs2_fused_gemv`, and native SM89 CUDA `cuda_bs2_fused_gemv` (verified `max_abs_err = 0.000e0`, `cosine_sim = 1.000000`, **188.49× MSE improvement** over base-only).
- **3-Tier 1M+ Landmark KV Cache (`moelith-kv`):** Implemented `TieredKvCache` with Tier-0 attention sinks + sliding window + 128-bit `SimHash` landmark index (`16 B` / 64-token block) + 2-bit `CompressedKvBlock` (**7.88× compression vs FP16**). Verified **100/100 (100% recall)** on 256K-token (`262,144` tokens, 4,096 blocks, 64 KB landmark index) needle-in-a-haystack retrieval (`44/44` workspace tests passing).

## [0.2.0] - 2026-11-28

### Phase 2: Lookahead Routing & Expert-Coalesced Speculative Verification
- **RFC-0003 & RFC-0004:** Authored `docs/rfcs/0003-lookahead-routing-and-cache-bias.md` and `docs/rfcs/0004-expert-coalesced-speculative-verification.md`.
- **Rank-16 Multi-Layer Lookahead Probes (`moelith-router` / `moelith-format`):** Implemented `Rank16Probe`, `ProbeBank` (`MLTPRB01` binary codec), L2-regularized `train_rank_r_probe` calibrator (`99.22%` top-2 recall on synthetic low-rank data), `embed_probes_into_mlt` / `read_mlt_probes` (`MLT_FLAG_HAS_PROBES`), `moelith-pack calibrate` CLI, and auto-loading in `MoeForwardEngine::open`.
- **Expert-Coalesced Speculative Verification & Compute-Where-It-Lives (`moelith-spec` / `moelith-kernels`):** Implemented `coalesce_expert_assignments`, `choose_compute_placement`, batched `F32` + dequantize-once `Q4_K` GEMM on CPU (FP64 row accumulation) and RTX 4090 SM89 CUDA (`cuda_dequant_q4_k_gemm`, `0.000000e0` max_abs_err), `SpeculativeDecoder` (`NgramDraftModel`, `LayerKvCache::truncate` exact KV rewind), and `VtmEngine::pick_victim` Tier-1 RAM slab reclamation fix for VRAM-promoted tiles.
- **Reproducible Phase 2 Benchmarks (`moelith bench`):** Added `run_phase2_pareto_bench` + `kl_divergence_logits` and committed RTX 4090 + `io_uring`/`O_DIRECT` NVMe Pareto benchmarks (`docs/benchmarks/phase2-coalesced-rtx4090.md`): **8.92× NVMe bytes reduction** (`204,689,408` → `22,937,600` B; `204.7 MB` → `22.9 MB`), **8.72× fewer NVMe reads** (`506` → `58`), and `max_abs_err = 1.220703e-4` across synthetic 4-layer, 32-expert `Q4_K` MoE workload (`38/38` workspace tests passing).

## [0.1.0] - 2026-11-28

### Phase 1: Correctness-First Core Engine
- **Day-0 `llama.cpp` Baseline:** Recorded reproducible RTX 4090 + Ryzen 7 7800X3D + Gen4 NVMe baselines (`docs/benchmarks/day0-llamacpp-rtx4090.md`, `day0-llamacpp-baseline.csv`) on Rung 1 (`Qwen3-Coder-30B-A3B`) and Rung 2 (`RVN-Qwen3.8-Flash-Next` 177B).
- **RFC-0001 `.mlt` Streaming Packer (`moelith-pack`):** Implemented zero-copy GGUF v2/v3 parser, 3D packed expert slicing, O(1)-RAM two-pass 4096B-aligned `.mlt` writer with per-tile SHA-256 checksums (`402 MiB/s` verified on `Qwen3-4B-Q4_K_M`, `236 MiB/s` on `Qwen3-Coder-30B-A3B`), and `moelith verify-mlt --checksums`.
- **3-Tier Virtual Tensor Memory (`moelith-vtm`):** Implemented Linux `io_uring` + `O_DIRECT` Tier-2 NVMe batched reader (with portable fallback), Tier-1 4096B-aligned RAM slab pool with W-TinyLFU + strict `pin_count == 0` guard, and dynamically loaded Tier-0 CUDA VRAM slab allocator (`cudaMalloc` arena + async H2D/D2H DMA).
- **Native Compute Micro-Kernels (`moelith-kernels`):** Added C11 CPU (`RMSNorm`, `SwiGLU`, `NeoX RoPE`, `GQA`, `F32`/`F16`/`BF16`/`Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_NL`/`IQ4_XS` GEMV) and native SM89 CUDA kernels (`RMSNorm`, `SwiGLU`, `Q4_K` GEMV) behind narrow `extern "C"` boundaries with FP64 numerical parity tests.
- **Single-Token MoE Forward Engine & `moelithd` Daemon:** Implemented `MoeForwardEngine` (`moelith-spec`) + `LayerKvCache` (`moelith-kv`) + `moelithd` OpenAI-compatible HTTP/SSE server (`/health`, `/v1/models`, `/v1/admin/load`, `/v1/admin/unload`, `/v1/chat/completions`, `/metrics`) + `libmoelith` C11 FFI export. Verified **4/4 exact greedy token parity** vs `llama.cpp` on 36-layer `Qwen3-4B-Q4_K_M` and **1,000-token capped-VRAM soak test** (`6,557` `io_uring` reads, `6,553` RAM evictions, `3,636` RTX 4090 VRAM evictions, `max_abs_err == 0.0` replay determinism).

## [0.0.1] - 2026-11-27

### Foundation (Phase 0)
- **Open-Source Governance & Architecture:** Added Apache-2.0 `LICENSE`, `README.md`, `CONTRIBUTING.md`, `AGENTS.md`, `docs/MASTER_PLAN.md`, `docs/rfcs/0001-mlt-container-format.md`, `docs/rfcs/0002-virtual-tensor-memory.md`, and `docs/benchmarks/README.md`.
- **Rust 2024 Cargo Workspace & C11 ABI:** Scaffolded 9 modular crates (`moelith-core`, `moelith-format`, `moelith-vtm`, `moelith-router`, `moelith-spec`, `moelith-kv`, `moelith-kernels`, `moelith-mesh`, `moelith-server`) plus `include/moelith/c_api.h` and baseline unit tests.
- **Pre-Flight & CI Harness:** Added `scripts/preflight.sh` (zero-leak scan, SemVer parity, `rustfmt`, `clippy -D warnings`, `cargo test`) and cross-platform `.github/workflows/ci.yml` (Linux, macOS, Windows).
