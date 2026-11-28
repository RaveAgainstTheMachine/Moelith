//! Expert-coalesced speculative tree verification, adaptive speculation depth controller,
//! and Phase 1/2 `MoE` forward engine (RFC-0003 & RFC-0004).

pub mod backend;
pub mod bench;
pub mod coalesce;
pub mod cuda_exec;
pub mod forward;
pub mod grammar;
pub mod spec_decode;

pub use backend::{ComputeBackend, ExecutionPlacement};
pub use bench::{BenchPoint, kl_divergence_logits, run_phase2_pareto_bench};
pub use coalesce::{
    CoalescedExpertBatch, CoalescedLayerPlan, ComputePlacement, SpecVerifyOutcome,
    TokenExpertAssignment, choose_compute_placement, coalesce_expert_assignments,
    verify_greedy_draft_sequence,
};
pub use forward::{
    BatchForwardOutput, MoeForwardEngine, QuantPlacementSummary, QuantTypePlacement, argmax_token,
};
pub use grammar::{AllowedTokenSet, TokenConstraint, apply_logit_mask, prune_draft_tokens};
pub use spec_decode::{
    DraftModel, NgramDraftModel, SpecDecodeConfig, SpecDecodeResult, SpeculativeDecoder,
};

/// Dynamically bounds speculative draft depth `K` so cold-expert fetches never explode `PCIe`/`NVMe`.
#[derive(Debug, Clone, Copy)]
pub struct SpecDepthController {
    pub min_depth: usize,
    pub max_depth: usize,
    pub current_depth: usize,
    pub target_max_cold_experts: usize,
}

impl SpecDepthController {
    pub const fn new(min_depth: usize, max_depth: usize, target_max_cold_experts: usize) -> Self {
        Self {
            min_depth,
            max_depth,
            current_depth: min_depth,
            target_max_cold_experts,
        }
    }

    /// Updates depth after observing verified `accepted_tokens` and `unique_cold_experts`.
    pub fn observe(&mut self, accepted_tokens: usize, unique_cold_experts: usize) -> usize {
        if unique_cold_experts > self.target_max_cold_experts {
            self.current_depth = self.current_depth.saturating_sub(1).max(self.min_depth);
        } else if accepted_tokens >= self.current_depth && self.current_depth < self.max_depth {
            self.current_depth += 1;
        }
        self.current_depth
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_depth_scales_up_on_accept_and_backs_off_on_cold_explosion() {
        let mut ctrl = SpecDepthController::new(2, 8, 6);
        assert_eq!(ctrl.observe(2, 3), 3);
        assert_eq!(ctrl.observe(3, 4), 4);
        // Cold-expert explosion (> 6 unique cold experts) forces backoff
        assert_eq!(ctrl.observe(4, 12), 3);
    }
}
