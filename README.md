# Moelith

> **Tiered Mixture-of-Experts (MoE) inference engine in Rust + CUDA / Metal / C11.**
> Virtual Tensor Memory (`VRAM ↔ RAM ↔ io_uring NVMe ↔ Mesh`) · Lookahead Routing · Expert-Coalesced Speculative Verification · Bit-Sliced Progressive Quantization.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

> **Status (`v0.4.0` → `v0.5.0` Consolidation):** Moelith is an **active systems prototype** undergoing end-to-end integration. Core storage, VTM paging, CPU forward math, and standalone kernels are empirically verified on real hardware; conversational tokenization, GPU-resident CUDA forward dispatch, `BS2+2` loading, `TieredKvCache` attention integration, and authenticated mesh scheduling are being wired incrementally in `v0.5.0`–`v0.7.0`.

---

## Subsystem Readiness Matrix

| Subsystem | Crate | Current Status | Notes |
| :--- | :--- | :--- | :--- |
| **`.mlt` 4096 B Container & GGUF Packer** | `moelith-format` | **Wired & Verified** | Streaming O(1)-RAM GGUF v2/v3 → `.mlt`, SHA-256 checksums, probe embedding |
| **3-Tier Virtual Tensor Memory** | `moelith-vtm` | **Wired & Verified** | Linux `io_uring` + `O_DIRECT`, W-TinyLFU RAM slabs, CUDA VRAM slab pool |
| **CPU Forward Engine & Speculative Coalescing** | `moelith-spec` | **Wired (CPU Only)** | Real token-ID forward pass (`qwen3`/`qwen3moe`), batched coalescing, N-gram draft |
| **CPU / CUDA / Metal Micro-Kernels** | `moelith-kernels` | **CPU Wired · CUDA Standalone · Metal Source Only** | C11 CPU kernels power forward pass; SM89 CUDA passes parity tests (wiring in `v0.6.0`) |
| **Lookahead Routing & $\epsilon$-Cache Bias** | `moelith-router` | **Wired (Synthetic Validated)** | Rank-16 `MLTPRB01` probes embedded & auto-loaded; real-checkpoint validation pending |
| **Inference Daemon (`moelithd`)** | `moelith-server` | **Scaffold (Wiring in `v0.5.0`)** | Loopback HTTP/SSE lifecycle works; BPE tokenizer & real chat streaming land in `v0.5.0` |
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
