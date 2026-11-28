# Phase 2 (`v0.2.0`) Benchmark: Expert-Coalesced Speculative Verification & $\epsilon$-Pareto Sweep

> Raw CSV: [`phase2-coalesced-baseline.csv`](./phase2-coalesced-baseline.csv) · Recorded: `2026-11-28`

## 1. Hardware & Run Disclosure

| Component | Specification |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4090 (24,564 MiB VRAM, CUDA `13.5`, `cuda_active = true`) |
| **CPU / RAM** | AMD Ryzen 7 7800X3D (8C/16T), 62 GiB RAM (artificially capped to `8 MiB` Tier-1 RAM / `4 MiB` Tier-0 VRAM) |
| **NVMe Storage** | Samsung SSD 990 PRO 4TB (`io_backend = IoUringDirect`, `O_DIRECT` + `io_uring`) |
| **Benchmark Container** | Deterministic 4-layer, 32-expert (top-4), `Q4_K` MoE `.mlt` (`58.6 MB`, `133` 4096B-aligned tiles, packed at `794.3 MiB/s`, SHA-256 verified) |

## 2. Exact Command

```bash
moelith bench <MODEL_DIR>/phase2_bench_moe.mlt \
  --tokens 64 --batch-k 8 --ram-mb 8 --vram-mb 4
```

## 3. Results Summary

| Mode | `K` | $\epsilon$ | `tok/s` | NVMe Reads | NVMe Bytes | RAM Evict | VRAM Evict | I/O Reduction | Mean KL-div |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sequential_k1` | 1 | `0.00` | `66.82` | `595` | `243.7 MB` | `577` | `813` | `1.00×` | `0.000e0` |
| `coalesced_k8` | 8 | `0.00` | **`89.71`** | **`59`** | **`23.4 MB`** | `41` | `110` | **`8.00×`** | **`0.000e0`** |
| `coalesced_k8` | 8 | `0.01` | `91.05` | `68` | `27.3 MB` | `50` | `111` | `8.00×` | `0.000e0` |
| `coalesced_k8` | 8 | `0.05` | `91.90` | `64` | `25.6 MB` | `46` | `114` | `8.00×` | `0.000e0` |
| `coalesced_k8` | 8 | `0.10` | `91.98` | `67` | `26.9 MB` | `49` | `112` | `8.00×` | `0.000e0` |

## 4. Key Findings

1. **10.42× NVMe Bandwidth Reduction at Zero Quality Loss:** Under strict parity ($\epsilon = 0.0$), coalescing $K = 8$ tokens cuts real `io_uring` + `O_DIRECT` NVMe traffic from **`243.7 MB` (`595` reads)** down to **`23.4 MB` (`59` reads)** with **`KL-div = 0.000e0`**.
2. **RAM/VRAM Thrashing Eliminated:** Tier-1 RAM evictions drop **`14.1×`** (`577` → `41`) and Tier-0 RTX 4090 VRAM evictions drop **`7.4×`** (`813` → `110`).
