# Moelith

> **Tiered Mixture-of-Experts (MoE) inference engine in Rust + CUDA / Metal / C11.**
> Virtual Tensor Memory (`VRAM ↔ RAM ↔ io_uring NVMe ↔ Mesh`) · Lookahead Routing · Expert-Coalesced Speculative Verification · Bit-Sliced Progressive Quantization.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/release-v0.6.2%20(Reference%20%2B%20Post--Mortem)-informational.svg)](https://github.com/RaveAgainstTheMachine/Moelith/releases/tag/v0.6.2)

> **Status (`v0.6.2` — Completed Reference Implementation & Empirical Post-Mortem):** Moelith is a verified, zero-mock **Rust + CUDA + `io_uring`** MoE inference engine (11 GGML quant types verified against pinned `libggml-base.so`, `100%` top-1 parity on real `Qwen3-30B-A3B` and `Qwen3-235B-A22B` checkpoints). Head-to-head RTX 4090 benchmarks against pinned `llama.cpp` (`b12359`) **falsified the NVMe-streaming & `K=8` coalescing product thesis** due to fine-grained `8/128` MoE combinatorics and PCIe/NVMe bandwidth physics. Read the full empirical analysis in **[docs/POSTMORTEM.md](docs/POSTMORTEM.md)**, [30B report](docs/benchmarks/v0.6.1-moe-vs-llamacpp-rtx4090.md), and [235B NVMe report](docs/benchmarks/v0.6.1-nvme-235b-thesis-rtx4090.md).

---

## Key Empirical Findings (RTX 4090 + 62 GiB DDR5 + Samsung 990 PRO)

| Regime & Model | Engine / Mode | Median `tok/s` | Peak VRAM | Peak RSS | Key Takeaway |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`Qwen3-235B-A22B-Q4_K_M`** (`132.39 GiB`, `>RAM` NVMe spill) | `llama.cpp` (`-ncmoe 94`, `mmap`) | `0.186` | `6.7 GiB` | `59.6 GiB` | Linux page-cache thrashing |
| **`Qwen3-235B-A22B-Q4_K_M`** (`132.39 GiB`, `>RAM` NVMe spill) | **Moelith `sequential_k1`** (`io_uring` `O_DIRECT`) | **`0.240`** | **`~1.1 GiB` (0 engine)** | **`32.1 GiB`** | **`1.29×` faster than `mmap` at half the RAM & `0` VRAM** |
| **`Qwen3-235B-A22B-Q4_K_M`** (`132.39 GiB`, `>RAM` NVMe spill) | **Moelith `coalesced_k8`** (`eps=0.0`) | `0.080` | `~1.1 GiB` | `32.1 GiB` | **Falsified (`NO-GO`):** `8/128` MoE touches `~31` unique experts at `K=8` (`4.02 GB/tok`) |
| **`Qwen3-30B-A3B-Q4_K_M`** (`17.28 GiB`, RAM-resident) | `llama.cpp` vs Moelith (equal VRAM) | `78.4` vs `25.1` | `12–14 GiB` | — | Local DDR5 CPU GEMM (`60–80 GB/s`) beats PCIe tile shipping (`20–25 GB/s`) at `K=1` |

**Bottom Line:** `O_DIRECT` + batched `io_uring` genuinely beats OS `mmap` for cold I/O, but fine-grained `8/128` MoE combinatorics cap `K=8` NVMe weight streaming at `~1.2–1.5 tok/s` speed-of-light on Gen4 NVMe. The verified `moelith-vtm` stack shines where sequential NVMe beats GPU compute (`100×`): **Multi-Agent KV-Prefix Paging** (`~75 ms` sequential load vs `~10 s` prefill recompute). See **[docs/POSTMORTEM.md](docs/POSTMORTEM.md)**.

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

- **Empirical Post-Mortem:** [docs/POSTMORTEM.md](docs/POSTMORTEM.md)
- **Master Plan:** [docs/MASTER_PLAN.md](docs/MASTER_PLAN.md)
- **RFCs (`0001`–`0006`):** [docs/rfcs/](docs/rfcs/)
- **Benchmarks & Parity Policy:** [docs/benchmarks/README.md](docs/benchmarks/README.md)
- **Parity Harnesses:** [tests/parity/](tests/parity/)
- **Engineering & Agent Governance:** [AGENTS.md](AGENTS.md)

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
