# Moelith Post-Mortem: Why NVMe Expert Streaming & `K=8` Speculative Coalescing Fail on Modern Fine-Grained MoEs

- **Date:** 2026-11-28
- **Release Audited:** Moelith `v0.6.1`
- **Hardware:** NVIDIA GeForce RTX 4090 (24 GiB VRAM, `sm_89`), AMD Ryzen 7 7800X3D (8C/16T), 62 GiB DDR5 RAM, Samsung SSD 990 PRO 4TB (PCIe 4.0 x4, XFS)
- **Pinned Oracle:** `llama.cpp` `1.0.0-dev` (build `12359`, commit `b1b770d90d`)
- **Final Verdict:** **NO-GO (Thesis Falsified by Hardware Physics)**

---

## Executive Summary

Moelith was built to test a clean systems hypothesis: that a zero-Python **Rust + CUDA + Linux `io_uring` (`O_DIRECT`)** runtime could run 100B–235B+ Mixture-of-Experts (MoE) models at interactive speeds on a single consumer GPU by paging `4096 B`-aligned expert tiles across `VRAM ↔ RAM ↔ NVMe` and amortizing cold reads across `K ≥ 8` coalesced speculative tokens.

The engineering worked: `v0.6.1` is a real, zero-mock Rust + CUDA inference engine with 11 GGML quant types verified against pinned `libggml-base.so` golden vectors, passing teacher-forced logit parity against `llama.cpp` on both **`Qwen3-30B-A3B-Q4_K_M`** (`17.28 GiB`, `2.57e-3` KL, `99.7%` clear-margin match) and **`Qwen3-235B-A22B-Q4_K_M`** (`132.39 GiB`, 94 layers, 128 experts, `14/14` top-1 match, `12/12` clear-margin match).

The **product thesis failed** against pre-committed go/no-go thresholds in both regimes we tested — not just due to missing kernel polish, but due to three hard physical and mathematical limits.

---

## 1. Empirical Results

### Experiment A — RAM-Resident MoE (`Qwen3-30B-A3B-Q4_K_M`, `17.28 GiB`)
Full report: [v0.6.1-moe-vs-llamacpp-rtx4090.md](benchmarks/v0.6.1-moe-vs-llamacpp-rtx4090.md) · [CSV](benchmarks/v0.6.1-moe-vs-llamacpp-rtx4090.csv)

| Configuration | Moelith Decode (med) | `llama.cpp` Decode (med) | Actual Moelith VRAM | Actual `llama.cpp` VRAM | Ratio at Equal Actual VRAM |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Full Fit (24 GiB) | `50.57 tok/s` | `207.44 tok/s` | `23,253 MiB` | `19,417 MiB` | **`0.244×`** |
| ~12–14 GiB Actual VRAM | `25.07 tok/s` (`--vram-mb 8192`) | `78.39 tok/s` (`-ncmoe 20`) | `13,879 MiB` | `12,391 MiB` | **`0.320×`** |
| ~8–11 GiB Actual VRAM | `19.13 tok/s` (`--vram-mb 6144`) | `51.63 tok/s` (`-ncmoe 32`) | `10,931 MiB` | `8,305 MiB` | **`0.371×`** |

*Note:* Moelith's `--vram-mb` flag capped only the VTM expert pool while dense weights, KV cache, and CUDA context sat outside it. Comparing at equal **actual** `nvidia-smi` VRAM placed Moelith at **`0.32×–0.37×`** across every capped configuration.

### Experiment B — Physical `>RAM` NVMe-Spilling MoE (`Qwen3-235B-A22B-Q4_K_M`, `132.39 GiB`)
Full report: [v0.6.1-nvme-235b-thesis-rtx4090.md](benchmarks/v0.6.1-nvme-235b-thesis-rtx4090.md) · [CSV](benchmarks/v0.6.1-nvme-235b-thesis-rtx4090.csv)

Pre-committed threshold (commit `4695425`): **GO** if Moelith `coalesced_k8` (`eps=0.0`) $\ge 1.5\times$ `llama.cpp` AND NVMe `read_bytes/token` reduction $\ge 2.0\times$; **NO-GO** if $< 1.0\times$.

| Engine & Config | Mode | Median `tok/s` | Actual Peak VRAM | Actual Peak RSS | NVMe Read |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `llama.cpp` (`-ngl 99 -ncmoe 94`, `mmap`) | `tg16` (`K=1`) | `0.186` | `6,715 MiB` | `59,600 MiB` | `371.47 GB` (all tests) |
| `llama.cpp` (`-ngl 99 -ncmoe 84`, max GPU fit) | `tg16` (`K=1`) | `0.239` | `20,872 MiB` | `60,157 MiB` | `259.89 GB` (all tests) |
| **Moelith** (`--ram-mb 32768 --vram-mb 0`, `O_DIRECT` + batched `io_uring`) | **`sequential_k1`** | **`0.240`** | `~1,132 MiB` (0 engine) | `32,086 MiB` | `67.11 GB` (`4.19 GB/tok`) |
| **Moelith** (`--ram-mb 32768 --vram-mb 0`, `O_DIRECT` + batched `io_uring`) | **`coalesced_k8` (`eps=0.0`)** | **`0.080`** | `~1,132 MiB` | `32,086 MiB` | `64.37 GB` (`4.02 GB/tok`) |
| **Moelith** (`--ram-mb 32768 --vram-mb 0`, `O_DIRECT` + batched `io_uring`) | **`coalesced_k8` (`eps=0.05`)** | **`0.080`** | `~1,132 MiB` | `32,086 MiB` | `55.68 GB` (`3.48 GB/tok`) |

- **The one genuine systems win:** At `K=1`, Moelith's `O_DIRECT` + batched `io_uring` matched `llama.cpp` (`0.240` vs `0.239 tok/s`) using **half the RAM (`32` vs `60 GiB`) and zero GPU VRAM (`0` vs `20.9 GiB`)**, and beat `llama.cpp -ncmoe 94` (`0.186 tok/s`) by **`1.29×`**. Direct async I/O genuinely beats Linux `mmap` page-cache thrashing.
- **Why the gate failed (`NO-GO`):** `coalesced_k8` hit `0.08 tok/s` (`0.33×` / `0.43×` vs `llama.cpp`), and cold NVMe reads only dropped by `1.04×` (`4.19 → 4.02 GB/tok`).

---

## 2. Three First-Principles Lessons

1. **Fine-Grained MoE Combinatorics Break `K=8` Speculative Coalescing:**
   - Coalescing works well on coarse MoEs like Mixtral `2/8`, where `K=8` tokens can touch at most 8 experts per layer.
   - Modern frontier MoEs (`Qwen3`: `8/128`, `DeepSeek-V3`: `8/256`) are explicitly load-balanced across 128–256 fine-grained experts:
     $$\mathbb{E}[\text{unique experts at } K=8] = 128 \times \left(1 - \left(\frac{120}{128}\right)^8\right) \approx 51.6 \text{ (measured: } \sim 31 \text{ with token correlation)}$$
   - Reading `31` unique experts across `K=8` tokens gives `64 / 31 = 2.05×` eval dedup (matching our measured `2.0494×`). Under realistic speculative acceptance (`~4.5` accepted out of `8` drafted), you still read **`6.9` experts per accepted token vs `8.0` at `K=1`** — a **14% net I/O savings**, nowhere near enough to rescue NVMe bandwidth.
2. **Local DDR5 Beats PCIe for Batch-1 RAM-Resident Expert Offload:**
   - When a 30B model fits in host RAM, `llama.cpp` executes cold experts directly on CPU at DDR5 bandwidth (`~60–80 GB/s`). Shipping 3–12 MB weight tiles over PCIe (`~20–25 GB/s`) to execute a single token on GPU moves bytes across a slower bus.
3. **Hard NVMe Speed-of-Light Ceiling:**
   - Even if Moelith's single-threaded C11 `gemm_ggml_bytes` were replaced with infinitely fast zero-latency CUDA kernels, streaming `4.02 GB/tok` off a Gen4 NVMe (`~5–6 GB/s` random read) caps throughput at **`~1.2–1.5 tok/s`** — below interactive usability.

---

## 3. Where the Architecture *Does* Work

The `moelith-vtm` `io_uring` + `O_DIRECT` + `.mlt` 4096 B container stack is sound — it was pointed at the wrong bottleneck (per-token weights instead of per-turn state):

- **Multi-Agent KV-Prefix Paging (`VRAM ↔ RAM ↔ NVMe`):** Streaming a `500 MB` KV prefix sequentially via `io_uring` `O_DIRECT` takes `~75 ms` vs `~10,000 ms` to recompute prefill — a `100×` win where Gen4 NVMe beats GPU prefill compute.
- **Copy-Speculative "Fast Apply" (`K = 64–128`):** In code refactoring/patching where 85–95% of tokens are copied verbatim from the source file, `K = 64` caps unique experts at `≤ 128` (`4×–6×` real coalescing + tensor-core GEMM).
- **Dynamic Tail-Expert Skipping / `BS2+2` Precision Drop:** Dropping or 2-bit-slicing low-mass tail experts (`#5..#8`) inside an existing fused engine (`llama.cpp` / `ik_llama.cpp`) cuts DDR5 bandwidth `~2×` at `K=1`.

---

## Repository Status

Moelith `v0.6.1` is preserved as a **completed, zero-mock Rust + CUDA + `io_uring` MoE reference implementation** with all pre-flight checks, golden-vector dequant parity tests, and reproducible 30B/235B benchmark reports intact. Active pursuit of the NVMe-streaming single-GPU MoE product thesis is concluded.
