//! Multi-layer lookahead routing probes and opt-in ε-cache-biased soft gating (RFC-0003).

pub mod lookahead;

pub use lookahead::{
    CalibrationConfig, CalibrationSample, LookaheadRecallStats, MLT_PROBES_MAGIC,
    MLT_PROBES_VERSION, ProbeBank, Rank16Probe, train_rank_r_probe,
};
use moelith_core::MemoryTier;

/// Candidate expert with router probability and current physical tier.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutedExpert {
    pub expert_id: u16,
    pub prob: f32,
    pub tier: MemoryTier,
}

/// Trait for rank-16 multi-layer lookahead predictors (`L+2..L+6`, RFC-0003).
pub trait LookaheadPredictor {
    fn predict_topk(&self, layer_id: u16, hidden: &[f32], k: usize) -> Vec<u16>;
}

/// Selects top-`k` experts with optional ε-cache-biased soft gating.
///
/// When `cache_bias_eps == 0.0` (strict parity default), selection is exact top-`k` by `prob`.
/// When `cache_bias_eps > 0.0`, VRAM/RAM-resident experts receive a bounded score boost up to
/// `cache_bias_eps` so borderline cold `NVMe` misses are swapped for resident equivalents.
pub fn select_experts_with_cache_bias(
    candidates: &[RoutedExpert],
    top_k: usize,
    cache_bias_eps: f32,
) -> Vec<RoutedExpert> {
    let eps = cache_bias_eps.max(0.0);
    let mut scored: Vec<(f32, RoutedExpert)> = candidates
        .iter()
        .copied()
        .map(|c| {
            let bonus = match c.tier {
                MemoryTier::Vram => eps,
                MemoryTier::Ram => eps * 0.5,
                MemoryTier::Nvme | MemoryTier::Mesh => 0.0,
            };
            (c.prob + bonus, c)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.into_iter().take(top_k).map(|(_, c)| c).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_parity_at_zero_eps_and_cache_swap_within_eps() {
        let cands = [
            RoutedExpert {
                expert_id: 1,
                prob: 0.405,
                tier: MemoryTier::Nvme,
            },
            RoutedExpert {
                expert_id: 2,
                prob: 0.400,
                tier: MemoryTier::Vram,
            },
            RoutedExpert {
                expert_id: 3,
                prob: 0.195,
                tier: MemoryTier::Vram,
            },
        ];

        // Strict mode (eps = 0.0) picks exact highest prob (expert 1 on NVMe)
        let strict = select_experts_with_cache_bias(&cands, 1, 0.0);
        assert_eq!(strict[0].expert_id, 1);

        // With eps = 0.008 (> 0.005 gap), VRAM-resident expert 2 wins and avoids NVMe stall
        let biased = select_experts_with_cache_bias(&cands, 1, 0.008);
        assert_eq!(biased[0].expert_id, 2);
    }
}
