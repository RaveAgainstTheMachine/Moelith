# Moelith

> **Tiered Mixture-of-Experts (MoE) inference engine in Rust + CUDA / Metal / C11.**
> Virtual Tensor Memory (`VRAM ↔ RAM ↔ io_uring NVMe ↔ Mesh`) · Lookahead Routing · Expert-Coalesced Speculative Verification · Bit-Sliced Progressive Quantization.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

> **Status (`v0.6.1` 11-Type Audited CUDA Quant Parity & Prefill Skip Complete):** Moelith is a **working GPU-resident CUDA & hybrid CPU/GPU conversational inference engine** with full 11-type CPU/CUDA quant parity (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ3_S`, `IQ4_XS`, verified against `libggml-base.so` + 7 real 36-layer Tier-1 KL gates at `149/149` clear-margin top-1 agreement; `146.3 tok/s` short-prompt prefill, `100–115 tok/s` decode on RTX 4090 `Qwen3-4B-Q4_K_M`). Chunked batched GPU prefill (`v0.6.2`) and `BS2+2` / `TieredKvCache` / AEAD mesh wiring (`v0.7.0`) are staged next.

---

## Subsystem Readiness Matrix

| Subsystem | Crate | Current Status | Notes |
| :--- | :--- | :--- | :--- |
| **`.mlt` 4096 B Container, GGUF Packer & BPE Tokenizer** | `moelith-format` | **Wired & Verified (`v0.5.0`)** | Streaming O(1)-RAM GGUF → `.mlt`, `SliceKind::Tokenizer` (`MLTTOK01`), 8/8 `llama-tokenize` parity, `minijinja-contrib` chat templates |
| **3-Tier Virtual Tensor Memory** | `moelith-vtm` | **Wired & Verified (`v0.6.0`)** | Linux `io_uring` + `O_DIRECT`, byte-budgeted RAM & `VramBytePool`, RAII `VramTileLease<'a>`, bounded `16,384`-event trace ring |
| **Hybrid GPU/CPU Forward Engine & Speculative Coalescing** | `moelith-spec` | **Wired & Verified (`v0.6.0`, CPU + CUDA)** | Decoupled `ComputeBackend` (`Auto`/`Cpu`/`Cuda`), `qwen3`/`qwen3moe`, GPU KV cache, device `argmax`, `8.24e-4` KL vs `llama.cpp` GPU (`1.94e-12` CUDA vs CPU) |
| **CPU / CUDA / Metal Micro-Kernels** | `moelith-kernels` | **CPU + CUDA Wired (`v0.6.0`) · Metal Source Only** | Warp-parallel FP32 `fmaf` CUDA `*_dev` kernels (`F32`/`Q4_K`/`Q6_K`/`RMSNorm`/`RoPE`/`GQA`/`SwiGLU`/`argmax`) + `rayon` C11 CPU fallback |
| **Lookahead Routing & $\epsilon$-Cache Bias** | `moelith-router` | **Wired & Verified (`v0.6.1`, Real MoE)** | Real-checkpoint MoE gating validated (`Qwen3-30B-A3B`, 48 layers, 128 experts, 8 active, KL `2.57e-3` vs `llama.cpp` GPU, 99.7% margin match) |
| **Inference Daemon (`moelithd`)** | `moelith-server` | **Wired & Verified (`v0.6.0`)** | Real BPE prefill, live per-token GPU/CPU SSE streaming (`103–115 tok/s` RTX 4090), `compute_backend` telemetry, `503 Busy`, panic-unload recovery |
| **Bit-Sliced Quantization (`BS2+2`)** | `moelith-kernels` | **Standalone Prototype (`v0.7.0`)** | CPU/CUDA kernels & entropy gate verified standalone; packer/forward wiring in `v0.7.0` |
| **3-Tier 1M+ Landmark KV Cache** | `moelith-kv` | **Standalone Prototype (`v0.7.0`)** | 256K needle recall verified standalone; NVMe spill & attention wiring in `v0.7.0` |
| **Asymmetric Hardware Mesh (`MLTMESH1`)** | `moelith-mesh` | **Standalone Prototype (`v0.7.0`)** | Bit-exact loopback TCP RPC verified; AEAD auth & scheduler wiring in `v0.7.0` |

---

## Why Moelith Exists

Running 100B–750B+ Mixture-of-Experts models locally is not compute-bound — it is **bytes-moved-per-accepted-token bound**:

$$\text{Effective Tok/s} = \frac{\text{Accepted Tokens per Pass } (K) \times \text{Effective Bus Bandwidth}}{\text{Active Bytes Moved Across the Slowest Tier}}$$

**Moelith** targets this bottleneck in a zero-Python-hot-path **Rust (2024 edition) + CUDA / Metal / C11** runtime:

1. **Virtual Tensor Memory (`moelith-vtm`):** `4096 B`-aligned `.mlt` expert tiles paged across GPU VRAM, pinned RAM (W-TinyLFU), direct NVMe (`io_uring` + `O_DIRECT`), and optional mesh peers.
2. **Multi-Layer Lookahead Routing (`moelith-router`):** Rank-16 linear probes predicting expert activations layers ahead to prefetch tiles, plus opt-in $\epsilon$-cache-biased soft gating.
3. **Expert-Coalesced Speculative Verification (`moelith-spec`):** Batched multi-token expert verification ($K \ge 8$) turning 1-token I/O-bound GEMVs into coalesced GEMMs.
4. **Bit-Sliced Quantization & Tiered KV (`moelith-kernels` / `moelith-kv`):** `BS2+2` progressive quantization and SimHash-indexed compressed cold KV blocks.

---

## Quickstart

```bash
# Run full pre-flight harness (zero-leak scan, SemVer parity, rustfmt, clippy -D warnings, cargo test)
./scripts/preflight.sh

# Inspect CLI & audit any local GGUF checkpoint against supported quant kernels
cargo run --release --bin moelith -- info
cargo run --release --bin moelith -- info --gguf <MODEL_DIR>/Qwen3-4B-Q4_K_M.gguf

# Pack GGUF -> 4096B-aligned .mlt and verify SHA-256 tile checksums
cargo run --release --bin moelith-pack -- --input <MODEL_DIR>/Qwen3-4B-Q4_K_M.gguf --output /tmp/qwen3-4b.mlt --verify
cargo run --release --bin moelith -- verify-mlt /tmp/qwen3-4b.mlt --checksums

# Run teacher-forced Tier-1 logit parity against pinned system llama.cpp
python3 tests/parity/check_llamacpp_parity.py --gguf <MODEL_DIR>/Qwen3-4B-Q4_K_M.gguf
```

---

## Roadmap & Specs

- **Master Plan:** [docs/MASTER_PLAN.md](docs/MASTER_PLAN.md)
- **RFCs (`0001`–`0006`):** [docs/rfcs/](docs/rfcs/)
- **Benchmarks & Parity Policy:** [docs/benchmarks/README.md](docs/benchmarks/README.md)
- **Parity Harnesses:** [tests/parity/](tests/parity/)
- **Engineering & Agent Governance:** [AGENTS.md](AGENTS.md)

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
