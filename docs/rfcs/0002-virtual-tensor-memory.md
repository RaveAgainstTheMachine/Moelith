# RFC-0002: 4-Tier Virtual Tensor Memory (`moelith-vtm`)

- **Status:** Accepted (Phase 0 Traits/State Machine Implemented; Phase 1 CUDA/io_uring Engine Pending)
- **Created:** 2026-11-27
- **Crates Affected:** `moelith-core`, `moelith-format`, `moelith-vtm`, `moelith-router`

## 1. Motivation & Problem Statement

Frontier MoE checkpoints (`125B`–`750B+`) exceed consumer VRAM (12–24 GB) and often exceed system RAM (32–64 GB). Relying on OS `mmap` fails catastrophically under sparse MoE access because:
- The OS kernel has no knowledge of transformer layer order or lookahead routing predictions.
- `mmap` thrashing stalls the inference thread synchronously on page faults.
- There is no coordination between GPU VRAM residency, pinned RAM DMA staging slabs, NVMe `io_uring` queues, and remote unified-memory mesh peers.

`moelith-vtm` is a deterministic user-space **Virtual Tensor Memory** manager operating on `.mlt` tiles (`TileId = (layer_id, expert_id, slice_kind)`).

## 2. Memory Tier Hierarchy

| Tier | Backing Store | Typical Bandwidth | Role |
| :--- | :--- | :--- | :--- |
| **Tier 0** | Discrete GPU VRAM (`cudaMalloc` slab pool) | `600–1800 GB/s` | Dense backbone, KV Tier-0, draft tree head, top-K hot experts |
| **Tier 1** | Pinned System RAM (`cudaHostAlloc` / `mlock` slab pool) | `40–100 GB/s` | W-TinyLFU + Markov warm expert cache, CPU AVX-512/AMX compute target, zero-copy DMA staging |
| **Tier 2** | Direct NVMe (`io_uring` + `O_DIRECT` on `.mlt`) | `5–14 GB/s` | Cold expert base & delta slices (4096B-aligned, zero OS page-cache pollution) |
| **Tier 3** | Asymmetric Mesh Peer (Apple Silicon / High-RAM Node) | `1–5 GB/s` (10GbE / TB4) | Remote warm-expert compute/fetch tier pipelined behind 4–6 layer lookahead |

## 3. Tile Residency State Machine

Every `TileId` in the VTM page table transitions strictly through:

```text
ColdOnDisk ──(prefetch/demand)──▶ LoadingToRam ──(io_uring CQE)──▶ ResidentRam
                                                                      │   ▲
                                              (high-K / hot promote)  │   │ (VRAM evict)
                                                                      ▼   │
                                                                 LoadingToVram ──▶ ResidentVram
```

### Concurrency & Non-Blocking Invariants
1. **In-Flight Deduplication:** Multiple lookahead prefetch requests or tree nodes referencing the same `TileId` attach to a single in-flight `io_uring` or CUDA DMA ticket — never issue duplicate disk reads for the same tile.
2. **Pinning Guard (`pin_count`):** A tile actively bound to a running CUDA stream or CPU GEMM has `pin_count > 0` and is strictly ineligible for eviction until the compute completion fence signals release.
3. **Hard Budget Enforcement:** Tier-0 and Tier-1 slab allocators enforce strict byte caps (`--vram-budget-mb`, `--ram-budget-mb`) via pre-allocated fixed-size slab pools. Zero unbounded heap allocations on the inference hot path.
4. **Compute-Where-It-Lives Policy:**
   - If a tile is `ResidentVram`: dispatch CUDA kernel directly.
   - If a tile is `ResidentRam` and activated by `< B_pcie` tokens in the current verification tree: dispatch CPU AVX-512/AMX kernel directly in RAM (saves PCIe bandwidth).
   - If activated by `>= B_pcie` tokens (or promoted by W-TinyLFU heat): async H2D DMA to Tier-0 VRAM slab and execute coalesced CUDA GEMM.

## 4. Telemetry & Trace Events

Every tile fetch, hit, eviction, and stall emits a lock-free `TraceEvent` to the optional `--trace-out` ring buffer so both human engineers and autonomous optimization agents can measure exact Tier-0/1/2 hit rates, lookahead recall, and NVMe read amplification.

## 5. Failure-Injection & Test Requirements

- Artificial low VRAM/RAM budgets (`e.g. 2 slots in Tier 0, 4 slots in Tier 1`) must verify exact W-TinyLFU eviction without ever evicting a pinned (`pin_count > 0`) tile.
- Real `O_DIRECT` / `io_uring` reads against temporary `.mlt` files must verify exact byte parity and graceful error propagation on I/O truncation or checksum mismatch.
