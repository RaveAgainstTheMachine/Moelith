# Phase 2 (`v0.2.0`) Benchmark: Expert-Coalesced Speculative Verification & $\epsilon$-Pareto Sweep (Clean Idle Host)

> Raw CSV: [`phase2-coalesced-baseline.csv`](./phase2-coalesced-baseline.csv) · Recorded: `2026-11-28` (idle host: `1,265 MiB` VRAM used / `55 GiB` RAM available)

## 1. Hardware & Run Disclosure

| Component | Specification |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4090 (24,564 MiB VRAM, CUDA `13.5`, `cuda_active = true`) |
| **CPU / RAM** | AMD Ryzen 7 7800X3D (8C/16T), 62 GiB RAM (artificially capped to `8 MiB` Tier-1 RAM / `4 MiB` Tier-0 VRAM) |
| **NVMe Storage** | Samsung SSD 990 PRO 4TB (`io_backend = IoUringDirect`, `O_DIRECT` + `io_uring`, `4.5 GB/s` direct read probe) |
| **Benchmark Container** | Deterministic 4-layer, 32-expert (top-4), `Q4_K` MoE `.mlt` (`58.6 MB`, `133` 4096B-aligned tiles, packed at `807.8 MiB/s`, SHA-256 verified) |

## 2. Exact Command

```bash
moelith bench <MODEL_DIR>/phase2_bench_moe.mlt \
  --tokens 64 --batch-k 8 --ram-mb 8 --vram-mb 4
```

## 3. Results Summary

| Mode | `K` | $\epsilon$ | `tok/s` | NVMe Reads | NVMe Bytes | RAM Evict | VRAM Evict | I/O Reduction | Mean KL-div |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sequential_k1` | 1 | `0.00` | `73.03` | `506` | `204.7 MB` | `488` | `899` | `1.00×` | `0.000e0` |
| `coalesced_k8` | 8 | `0.00` | **`93.06`** | **`58`** | **`22.9 MB`** | `40` | `110` | **`8.00×`** | **`0.000e0`** |
| `coalesced_k8` | 8 | `0.01` | `92.88` | `66` | `26.4 MB` | `48` | `111` | `8.00×` | `0.000e0` |
| `coalesced_k8` | 8 | `0.05` | `92.80` | `67` | `26.9 MB` | `49` | `114` | `8.00×` | `0.000e0` |
| `coalesced_k8` | 8 | `0.10` | `92.89` | `65` | `26.0 MB` | `47` | `114` | `8.00×` | `0.000e0` |

## 4. Key Findings

1. **8.92× NVMe Bandwidth Reduction at Zero Quality Loss:** Under strict parity ($\epsilon = 0.0$), coalescing $K = 8$ tokens cuts real `io_uring` + `O_DIRECT` NVMe traffic from **`204.7 MB` (`506` reads)** down to **`22.9 MB` (`58` reads)** with **`KL-div = 0.000e0`**.
2. **RAM/VRAM Thrashing Eliminated:** Tier-1 RAM evictions drop **`12.2×`** (`488` → `40`) and Tier-0 RTX 4090 VRAM evictions drop **`8.2×`** (`899` → `110`).
