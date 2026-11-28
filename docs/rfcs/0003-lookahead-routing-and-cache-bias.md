# RFC-0003: Multi-Layer Lookahead Routing Probes & $\epsilon$-Cache-Biased Soft Gating

- **Status:** Accepted
- **Created:** 2026-11-28
- **Crates Affected:** `moelith-core`, `moelith-format`, `moelith-router`, `moelith-vtm`, `moelith-spec`, `moelith-server`

## 1. Motivation & Problem Statement

In frontier MoE models (`125B`–`750B+` parameters) streaming cold experts off Gen4 NVMe (`5–14 GB/s`), synchronous demand-fetching at layer $L$ stalls the GPU/CPU compute pipeline for `0.2–1.5 ms` per cold expert. Because transformer residual streams evolve smoothly across adjacent layers, the hidden state $h_L$ at layer $L$ strongly predicts the router gate activations $z_{L+\Delta}$ at future layers $\Delta \in \{2, 4, 6\}$.

By running lightweight **rank-16 linear lookahead probes** at layer $L$ and submitting deduplicated `io_uring` + `O_DIRECT` prefetch batches to `moelith-vtm` for layers $L+2..L+6$, NVMe read latency is overlapped behind attention and FFN compute on layers $L..L+\Delta-1$.

Additionally, when two candidate experts have nearly identical router probabilities (within a user-configured tolerance $\epsilon \ge 0$), swapping a cold NVMe expert for an already-resident VRAM/RAM expert eliminates an entire NVMe stall with near-zero logit impact.

## 2. Detailed Design

### 2.1 Rank-16 Factored Linear Probe

For each calibrated `(source_layer, target_layer)` pair, a `Rank16Probe` approximates the target router logits from hidden state $h_L \in \mathbb{R}^H$:

$$\hat{z}_{L+\Delta} = U (V h_L) + b$$

where:
- $V \in \mathbb{R}^{r \times H}$ (projection into rank-$r$ bottleneck, $r \le 16$)
- $U \in \mathbb{R}^{E \times r}$ (expansion to $E$ expert logits)
- $b \in \mathbb{R}^E$ (per-expert bias)

Compute cost is $O(r(H + E))$ FLOPs (`< 10 µs` on CPU/GPU) and storage footprint is `4 * (r*H + E*r + E)` bytes (~140 KB per probe for $H=2048, E=128, r=16$).

### 2.2 Binary `.mlt` Probes Section Layout (`FileHeader.probes_offset`)

Stored at 4096B-aligned `FileHeader.probes_offset` when `FileHeader.flags & 0x02 != 0` (RFC-0001 §2.1):

| Offset | Size | Field | Description |
| :--- | :--- | :--- | :--- |
| `0` | `8` | `magic` | ASCII `"MLTPRB01"` |
| `8` | `2` | `version` | Format version (`1`) |
| `10` | `2` | `reserved` | Must be `0` |
| `12` | `4` | `probe_count` | Number of sequential `ProbeRecord` entries |

Each `ProbeRecord` (little-endian):
- `source_layer: u16`, `target_layer: u16`, `hidden_size: u32`, `expert_count: u16`, `rank: u16`
- `v_weights`: `rank * hidden_size` little-endian `f32`
- `u_weights`: `expert_count * rank` little-endian `f32`
- `bias`: `expert_count` little-endian `f32`

### 2.3 Calibration (`moelith-pack calibrate`)

`train_rank_r_probe` collects `(h_L, z_{L+\Delta})` calibration pairs on a short corpus and fits $(V, U, b)$ via deterministic L2-regularized mini-batch SGD minimizing MSE on router logits. Trained probes are serialized into the `.mlt` probes section (or standalone `.mlt.probes` sidecar).

### 2.4 Opt-In $\epsilon$-Cache-Biased Soft Gating

- Default `--cache-bias-eps 0.0` guarantees **strict exact routing parity** (`KL-div == 0.0` from routing).
- When `cache_bias_eps > 0.0`, `select_experts_with_cache_bias` adds `+eps` to `ResidentVram` experts and `+0.5 * eps` to `ResidentRam` experts before top-$k$ selection.

## 3. Numerical & Performance Invariants

- Strict mode (`cache_bias_eps == 0.0`): Lookahead prefetching **never alters logits** — it is purely a residency hint to `moelith-vtm`.
- Target lookahead recall on calibrated workloads: `lookahead_recall >= 85%` (`actual_prefetched_hits / total_activated_experts`).
- Zero-trust binary parsing: malformed magic, unsupported version, `rank == 0`, or truncated weight buffers must fail with `MoelithError::InvalidFormat`.

## 4. Verification & Adversarial Test Plan

- Round-trip serialization/deserialization of `ProbeBank` (`to_bytes` / `from_bytes`) + corruption/truncation rejection.
- Synthetic calibration test verifying `train_rank_r_probe` achieves `>= 90%` top-$k$ recall on correlated multi-layer hidden→router mappings.
- End-to-end `MoeForwardEngine` test verifying lookahead prefetching reduces demand NVMe misses while preserving bit-exact logits (`max_abs_err == 0.0` at `eps = 0.0`).

## 5. Alternatives Considered

- **Full-rank dense $E \times H$ probe:** $8\times$ larger memory footprint and $8\times$ slower evaluation with negligible recall gain over rank-16.
- **Markov-only transition table:** Useful as a zero-training fallback, but misses content-dependent routing shifts that linear probes on $h_L$ capture.
