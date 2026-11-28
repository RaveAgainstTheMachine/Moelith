//! RFC-0004 Expert-Coalesced Speculative Tree Verification & Compute-Where-It-Lives Dispatch.

use std::collections::BTreeMap;

use moelith_core::{SliceKind, TileId};
use moelith_router::RoutedExpert;
use moelith_vtm::ResidencyState;

use crate::SpecDepthController;
use crate::forward::argmax_token;

/// Execution placement decision for a coalesced expert batch (RFC-0004 §2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputePlacement {
    /// Expert is already resident in Tier-0 VRAM -> dispatch CUDA kernel directly.
    CudaDirect,
    /// Expert is in Tier-1 RAM and `batch_k < b_pcie` -> execute in-place on CPU SIMD.
    CpuInPlace,
    /// Expert is in Tier-1 RAM and `batch_k >= b_pcie` -> H2D DMA to VRAM + CUDA GEMM.
    PromoteToCuda,
    /// Expert is `ColdOnDisk` and `batch_k < b_pcie` -> `io_uring` to RAM + CPU SIMD.
    FetchRamThenCpu,
    /// Expert is `ColdOnDisk` and `batch_k >= b_pcie` -> `io_uring` to RAM -> H2D -> CUDA GEMM.
    FetchRamThenPromoteCuda,
}

/// Decides compute placement given current tile residency and coalesced token batch size `batch_k`.
pub const fn choose_compute_placement(
    residency: ResidencyState,
    batch_k: usize,
    b_pcie: usize,
) -> ComputePlacement {
    let threshold = if b_pcie == 0 { 1 } else { b_pcie };
    match residency {
        ResidencyState::ResidentVram | ResidencyState::LoadingToVram => {
            ComputePlacement::CudaDirect
        }
        ResidencyState::ResidentRam | ResidencyState::LoadingToRam => {
            if batch_k >= threshold {
                ComputePlacement::PromoteToCuda
            } else {
                ComputePlacement::CpuInPlace
            }
        }
        ResidencyState::ColdOnDisk => {
            if batch_k >= threshold {
                ComputePlacement::FetchRamThenPromoteCuda
            } else {
                ComputePlacement::FetchRamThenCpu
            }
        }
    }
}

/// Single token's normalized routing weight for a coalesced expert.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenExpertAssignment {
    pub token_idx: usize,
    pub norm_weight: f32,
}

/// All draft tokens coalesced onto one unique `(layer_id, expert_id)` slab.
#[derive(Debug, Clone, PartialEq)]
pub struct CoalescedExpertBatch {
    pub layer_id: u16,
    pub expert_id: u16,
    pub tile_id: TileId,
    pub placement: ComputePlacement,
    pub assignments: Vec<TokenExpertAssignment>,
}

/// Layer-level coalesced execution plan for a batch of `K` draft tokens.
#[derive(Debug, Clone, PartialEq)]
pub struct CoalescedLayerPlan {
    pub batches: Vec<CoalescedExpertBatch>,
    pub naive_expert_evals: usize,
    pub unique_experts: usize,
    pub unique_cold_experts: usize,
}

impl CoalescedLayerPlan {
    /// Ratio of naive per-token expert fetches to coalesced unique expert fetches (`>= 1.0`).
    pub fn io_reduction_factor(&self) -> f64 {
        if self.unique_experts == 0 {
            return 1.0;
        }
        (self.naive_expert_evals as f64) / (self.unique_experts as f64)
    }
}

/// Coalesces per-token top-`k` expert lists into unique per-expert batches so each expert tile
/// is fetched at most once across all `K` speculative tokens (RFC-0004 §2.1).
pub fn coalesce_expert_assignments<F>(
    layer_id: u16,
    token_experts: &[Vec<RoutedExpert>],
    b_pcie: usize,
    mut residency_of: F,
) -> CoalescedLayerPlan
where
    F: FnMut(TileId) -> ResidencyState,
{
    let mut grouped: BTreeMap<u16, Vec<TokenExpertAssignment>> = BTreeMap::new();
    let mut naive_expert_evals = 0usize;

    for (token_idx, chosen) in token_experts.iter().enumerate() {
        let weight_sum: f32 = chosen.iter().map(|c| c.prob).sum::<f32>().max(1e-9);
        for expert in chosen {
            naive_expert_evals += 1;
            grouped
                .entry(expert.expert_id)
                .or_default()
                .push(TokenExpertAssignment {
                    token_idx,
                    norm_weight: expert.prob / weight_sum,
                });
        }
    }

    let mut unique_cold_experts = 0usize;
    let mut batches = Vec::with_capacity(grouped.len());
    for (expert_id, assignments) in grouped {
        let tile_id = TileId::new(layer_id, expert_id, SliceKind::Base);
        let residency = residency_of(tile_id);
        if residency == ResidencyState::ColdOnDisk {
            unique_cold_experts += 1;
        }
        let placement = choose_compute_placement(residency, assignments.len(), b_pcie);
        batches.push(CoalescedExpertBatch {
            layer_id,
            expert_id,
            tile_id,
            placement,
            assignments,
        });
    }

    // Prioritize VRAM-resident and highest-K batches first for cache locality.
    batches.sort_by(|a, b| {
        let a_vram = a.placement == ComputePlacement::CudaDirect;
        let b_vram = b.placement == ComputePlacement::CudaDirect;
        b_vram
            .cmp(&a_vram)
            .then_with(|| b.assignments.len().cmp(&a.assignments.len()))
            .then_with(|| a.expert_id.cmp(&b.expert_id))
    });

    let unique_experts = batches.len();
    CoalescedLayerPlan {
        batches,
        naive_expert_evals,
        unique_experts,
        unique_cold_experts,
    }
}

/// Outcome of lossless greedy speculative verification (RFC-0004 §2.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecVerifyOutcome {
    /// Number of draft tokens accepted (`0..=draft_tokens.len()`).
    pub accepted_draft_count: usize,
    /// Full authoritative token sequence emitted this pass (accepted prefix + correction/bonus token).
    pub emitted_tokens: Vec<u32>,
    /// Updated speculative draft depth `K` from [`SpecDepthController`].
    pub next_depth: usize,
}

/// Verifies `draft_tokens` (length `K`) against `target_logits` (length `K + 1`:
/// `target_logits[i]` predicts `draft_tokens[i]` for `i < K`, and `target_logits[K]` is the
/// bonus token distribution if all `K` draft tokens are accepted).
///
/// Guarantees 100% bit-identical token sequences to sequential greedy decoding.
pub fn verify_greedy_draft_sequence(
    draft_tokens: &[u32],
    target_logits: &[Vec<f32>],
    unique_cold_experts: usize,
    controller: &mut SpecDepthController,
) -> SpecVerifyOutcome {
    let k = draft_tokens.len();
    let mut accepted = 0usize;
    let mut emitted = Vec::with_capacity(k + 1);

    for (i, &draft_tok) in draft_tokens.iter().enumerate() {
        let Some(logits) = target_logits.get(i) else {
            break;
        };
        let target_tok = argmax_token(logits).unwrap_or(0);
        emitted.push(target_tok);
        if target_tok == draft_tok {
            accepted += 1;
        } else {
            // First mismatch: `target_tok` is the exact correction token; stop here.
            let next_depth = controller.observe(accepted, unique_cold_experts);
            return SpecVerifyOutcome {
                accepted_draft_count: accepted,
                emitted_tokens: emitted,
                next_depth,
            };
        }
    }

    // All `K` draft tokens matched: emit the bonus token if provided.
    if let Some(bonus_logits) = target_logits.get(k) {
        emitted.push(argmax_token(bonus_logits).unwrap_or(0));
    }
    let next_depth = controller.observe(accepted, unique_cold_experts);
    SpecVerifyOutcome {
        accepted_draft_count: accepted,
        emitted_tokens: emitted,
        next_depth,
    }
}
