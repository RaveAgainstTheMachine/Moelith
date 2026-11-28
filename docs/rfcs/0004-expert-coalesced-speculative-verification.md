# RFC-0004: Expert-Coalesced Speculative Tree Verification & Compute-Where-It-Lives Dispatch

- **Status:** Accepted
- **Created:** 2026-11-28
- **Crates Affected:** `moelith-core`, `moelith-router`, `moelith-vtm`, `moelith-kernels`, `moelith-spec`

## 1. Motivation & Problem Statement

Standard single-token MoE decoding moves an entire expert weight slab (`2–16 MB`) off NVMe or RAM to compute a single matrix-vector product (`GEMV`, batch size $K = 1$). This yields `< 1%` tensor-core utilization and leaves effective throughput strictly bottlenecked by NVMe/PCIe bandwidth.

Speculative decoding generates a draft sequence/tree of $K$ tokens using a small VRAM-resident draft head, then verifies all $K$ tokens in a single target-model forward pass. In MoE models, naive speculative verification can still suffer **cold-expert explosion** if $K$ is too large and each token activates disjoint cold experts.

Moelith solves both problems via three coordinated mechanisms:
1. **Expert-Coalesced Batched Verification:** Group all $K$ draft tokens by activated `expert_id` at each layer so each unique expert is fetched **at most once** from NVMe/RAM and evaluated as a batched GEMM across all assigned tokens.
2. **Compute-Where-It-Lives Dispatcher:** Only promote a RAM-resident or cold expert across PCIe to Tier-0 CUDA VRAM when its coalesced token count meets or exceeds $B_{\text{pcie}}$ (`batch_k >= b_pcie`); otherwise execute in-place on CPU SIMD in Tier-1 RAM to save PCIe bandwidth.
3. **Adaptive Speculation Depth Controller:** Dynamically scales draft depth $K \in [K_{\min}, K_{\max}]$ up when draft acceptance is high and backs off immediately when unique cold-expert fetches exceed the configured I/O budget.

## 2. Detailed Design

### 2.1 Expert Coalescing (`coalesce_expert_assignments`)

Given `token_experts: &[Vec<RoutedExpert>]` for $K$ draft tokens at layer $L$:
- Builds a deterministic map `expert_id -> Vec<TokenExpertWeight { token_idx, norm_weight }>` ordered by `(is_resident_vram desc, batch_k desc, expert_id asc)`.
- Emits `CoalescedLayerPlan`:
  - `batches: Vec<CoalescedExpertBatch>`
  - `naive_expert_evals: usize` ($\sum_{t=0}^{K-1} |E_t|$)
  - `unique_experts: usize` ($|\bigcup_t E_t|$)
  - `unique_cold_experts: usize` (count of unique experts currently `ColdOnDisk`)
  - `io_reduction_factor(): f64` (`naive_expert_evals / unique_experts`)

### 2.2 Compute-Where-It-Lives Policy (`choose_compute_placement`)

For each `CoalescedExpertBatch` with `batch_k = assignments.len()` and `residency = vtm.residency(tile)`:
- `ResidentVram` → `ComputePlacement::CudaDirect`
- `ResidentRam` and `batch_k < b_pcie` → `ComputePlacement::CpuInPlace`
- `ResidentRam` and `batch_k >= b_pcie` → `ComputePlacement::PromoteToCuda`
- `ColdOnDisk` and `batch_k < b_pcie` → `ComputePlacement::FetchRamThenCpu`
- `ColdOnDisk` and `batch_k >= b_pcie` → `ComputePlacement::FetchRamThenPromoteCuda`

### 2.3 Lossless Greedy Speculative Verification (`verify_draft_tokens`)

Given `draft_tokens: &[u32]` (length $K$) and target-model logits `verified_logits: &[Vec<f32>]` (length $K$, where `verified_logits[i]` is the target distribution predicting `draft_tokens[i]` — or length $K+1$ including the bonus token after all $K$ draft tokens):
- Accepts the longest prefix $0 \le a \le K$ where `argmax(verified_logits[i]) == draft_tokens[i]`.
- Emits the next authoritative token `argmax(verified_logits[a])` (either the correction token at mismatch index $a < K$, or the bonus token at index $K$ when all $K$ draft tokens match).
- Calls `SpecDepthController::observe(accepted, unique_cold_experts)` to adapt depth $K$ for the next step.

## 3. Numerical & Performance Invariants

- **Exact Equivalence:** `forward_batch_coalesced` at `cache_bias_eps == 0.0` must produce logits matching sequential `forward_token` within `max_abs_err < 1e-5` (exact same KV causal order and expert math).
- **Zero Duplicate Fetches:** Within a single $K$-token layer pass, no `TileId` is ever fetched more than once from Tier-2 NVMe.
- **Lossless Verification:** Greedy speculative verification guarantees 100% bit-identical token sequences to standard autoregressive greedy decoding regardless of draft model quality.

## 4. Verification & Adversarial Test Plan

- Unit & integration tests verifying `coalesce_expert_assignments` deduplication, `io_reduction_factor >= 1.0`, and exact `ComputePlacement` decisions across all `(ResidencyState, batch_k)` combinations.
- End-to-end parity test running `forward_batch_coalesced` vs sequential `forward_token` on a multi-layer MoE `.mlt` model verifying `max_abs_err < 1e-5` AND strictly fewer NVMe reads per token!
- Adversarial verification test with 0% draft accuracy, 50% draft accuracy, and 100% draft accuracy confirming identical greedy token stream to sequential decoding + adaptive depth backoff on cold-expert explosion.

## 5. Alternatives Considered

- **Token-major expert execution:** Forces $K \times$ redundant expert tile loads when multiple draft tokens hit the same expert.
- **Static speculation depth $K$:** Either under-utilizes bandwidth on high-acceptance code tokens or causes cold-expert NVMe thrashing on high-entropy prose.
