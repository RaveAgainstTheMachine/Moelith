# Day-0 Baseline: `llama.cpp` on RTX 4090 + 62 GiB RAM + Gen4 NVMe (Clean Idle Host)

> Raw CSV: [`day0-llamacpp-baseline.csv`](./day0-llamacpp-baseline.csv) · Recorded: `2026-11-28` (idle host: `1,265 MiB` VRAM used / `55 GiB` RAM available, browser & background apps closed)

## 1. Hardware & Software Disclosure

| Component | Specification |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4090 (24,564 MiB VRAM, Compute Capability 8.9) |
| **Driver / CUDA** | NVIDIA Driver `620.73.04`, CUDA `13.5` (`V13.5.37`) |
| **CPU** | AMD Ryzen 7 7800X3D (8C / 16T, Zen4 AVX-512) |
| **System RAM** | 62 GiB (`55 GiB` available at capture) |
| **NVMe Storage** | Samsung SSD 990 PRO 4TB (`nvme0n1`) + Sabrent Rocket 4.0 Plus 931.5G (`nvme1n1`) |
| **NVMe Direct Read Probe** | `4.5 GB/s` single-stream `dd bs=2M count=512 iflag=direct` (1 GiB) |
| **OS / Kernel** | Linux `7.3.6-1-cachyos` |
| **Baseline Engine** | `llama-bench` commit `b1b770d90d` (build `12359`, CUDA + `ggml-cpu-zen4`) |

## 2. Exact Commands

```bash
# Rung 1: 30.5B MoE (7.45 GiB) — Full GPU (-ngl 99) vs Partial Offload (-ngl 20)
llama-bench -m <MODEL_DIR>/Qwen3-Coder-30B-A3B-Instruct-UD-TQ1_0.gguf \
  -p 512 -n 128 -ngl 99,20 -r 3 -o csv

# Rung 2: 176.9B MoE (82.77 GiB, exceeds both 24 GiB VRAM and 62 GiB RAM)
llama-bench -m <MODEL_DIR>/RVN-Qwen3.8-Flash-Next-IQ3_S-merged.gguf \
  -p 256 -n 64 -ngl 99 -ot 'exps=CPU' -r 2 -o csv
```

## 3. Results Summary

| Rung | Model (`quant`) | Size | Placement | Test | Mean `tok/s` | Stddev `tok/s` |
| :--- | :--- | ---: | :--- | :--- | ---: | ---: |
| **Rung 1** | `Qwen3-Coder-30B-A3B` (`TQ1_0`, 1.56 bpw) | 7.45 GiB | Full GPU (`-ngl 99`) | `pp512` | **10,423.20** | ± 238.93 |
| **Rung 1** | `Qwen3-Coder-30B-A3B` (`TQ1_0`, 1.56 bpw) | 7.45 GiB | Full GPU (`-ngl 99`) | `tg128` | **230.61** | ± 7.34 |
| **Rung 1** | `Qwen3-Coder-30B-A3B` (`TQ1_0`, 1.56 bpw) | 7.45 GiB | Partial (`-ngl 20`) | `pp512` | **2,228.28** | ± 8.24 |
| **Rung 1** | `Qwen3-Coder-30B-A3B` (`TQ1_0`, 1.56 bpw) | 7.45 GiB | Partial (`-ngl 20`) | `tg128` | **39.60** | ± 3.56 |
| **Rung 2** | `RVN-Qwen3.8-Flash-Next` (`IQ3_S`, 3.44 bpw) | 82.77 GiB | GPU attn + CPU/NVMe exps | `pp256` | **51.75** | ± 0.96 |
| **Rung 2** | `RVN-Qwen3.8-Flash-Next` (`IQ3_S`, 3.44 bpw) | 82.77 GiB | GPU attn + CPU/NVMe exps | `tg64` | **13.87** | ± 1.87 |

## 4. Key Takeaways for Moelith

1. **PCIe / RAM Spill Cliff (Rung 1):** Dropping from full-VRAM to `-ngl 20` causes a **5.82× decode collapse** (`230.61` → `39.60 tok/s`), confirming the bytes-moved bottleneck.
2. **Oversized MoE Spill Floor (Rung 2):** At 82.77 GiB on a 62 GiB RAM host, single-token decode sits at `13.87 tok/s` (`pp256 = 51.75 tok/s`). Moelith's `moelith-vtm` `io_uring`+`O_DIRECT` + lookahead routing + expert-coalesced speculative trees directly target this regime.
