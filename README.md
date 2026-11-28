# Moelith

> **Frontier-grade Mixture-of-Experts (MoE) inference on consumer hardware.**
> Virtual Tensor Memory (`VRAM ↔ RAM ↔ io_uring NVMe ↔ Asymmetric Mesh`) · Multi-Layer Lookahead Routing · Expert-Coalesced Speculative Tree Verification · Bit-Sliced Progressive Quantization.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

---

## Why Moelith Exists

Running 100B–750B+ Mixture-of-Experts models locally is not compute-bound — it is **bytes-moved-per-accepted-token bound**:

$$\text{Effective Tok/s} = \frac{\text{Accepted Tokens per Pass } (K) \times \text{Effective Bus Bandwidth}}{\text{Active Bytes Moved Across the Slowest Tier}}$$

Existing engines optimize only one axis at a time (`llama.cpp`/`KTransformers` for VRAM+RAM, `Colibrì` for single-token NVMe streaming, `Strata` for DFlash2 packs, `exo` for naive horizontal splitting). **Moelith** unifies all four breakthroughs in a single zero-Python-hot-path **Rust + CUDA / Metal / AVX-512** runtime:

1. **4-Tier Virtual Tensor Memory (`moelith-vtm`):** Tile-level user-space pager (`4096 B`-aligned `.mlt` expert tiles) spanning GPU VRAM, pinned system RAM (W-TinyLFU + contextual Markov subgraph cache), direct NVMe (`io_uring` + `O_DIRECT`), and optional asymmetric LAN/Thunderbolt peers.
2. **Multi-Layer Lookahead Routing (`moelith-router`):** Lightweight rank-16 linear probes predicting activated experts 4–6 layers ahead to hide NVMe/PCIe latency, plus opt-in $\epsilon$-cache-biased soft gating.
3. **Expert-Coalesced Speculative Tree Verification (`moelith-spec`):** GPU-resident draft trees + adaptive speculation depth that coalesce cold/warm expert activations into batched tensor-core GEMMs ($K \ge 8$) instead of 1-token I/O-bound GEMVs.
4. **Bit-Sliced Progressive Quantization (`moelith-format` / `moelith-kernels`):** `2-bit base + entropy-gated 2-bit residual delta` expert slabs and PQ-indexed tiered 1M+ KV cache (`moelith-kv`).

---

## Architecture Stack

- **Host Runtime, VTM Pager, Scheduler, Mesh & Server:** Rust (2024 edition) Cargo workspace — compile-time concurrency & memory safety (`Send`/`Sync`, zero GC, zero data races).
- **Compute Micro-Kernels (`crates/moelith-kernels`):** Isolated native **CUDA C++/PTX**, **Metal MSL**, and **C AVX-512 / AMX / NEON** kernels behind a strict C11 ABI (`include/moelith/c_api.h`), each validated against an FP32 numerical parity oracle.
- **No Shortcuts:** Zero `PyTorch` or `llama.cpp` on the inference hot path. Offline Python harnesses live strictly in `tests/parity/` as empirical ground-truth logit/perplexity oracles.

---

## Quickstart (Phase 0 Workspace)

```bash
# Run full pre-flight harness (zero-leak scan, SemVer parity, rustfmt, clippy -D warnings, cargo test)
./scripts/preflight.sh

# Inspect CLI
cargo run -p moelith-server -- --version
cargo run -p moelith-server -- info
```

---

## Roadmap & Specs

- **Master Plan:** [docs/MASTER_PLAN.md](docs/MASTER_PLAN.md)
- **RFC-0001 (`.mlt` Container Format):** [docs/rfcs/0001-mlt-container-format.md](docs/rfcs/0001-mlt-container-format.md)
- **RFC-0002 (Virtual Tensor Memory Pager):** [docs/rfcs/0002-virtual-tensor-memory.md](docs/rfcs/0002-virtual-tensor-memory.md)
- **Benchmarks & Transparency Policy:** [docs/benchmarks/README.md](docs/benchmarks/README.md)
- **Engineering & Agent Harness Rules:** [AGENTS.md](AGENTS.md)

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
