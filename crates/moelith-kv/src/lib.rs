//! Hybrid linear-attention state & 3-tier PQ-indexed landmark KV cache (Phase 3).

/// Configuration for the 3-tier 1M+ token KV hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TieredKvConfig {
    /// Permanent attention-sink tokens pinned in Tier-0 VRAM.
    pub sink_tokens: usize,
    /// Local sliding window pinned in Tier-0 VRAM.
    pub local_window_tokens: usize,
    /// Block size for compressed Tier-1/Tier-2 landmark KV pages.
    pub block_tokens: usize,
    /// Top-K semantic landmark blocks fetched per step via 128-bit PQ index.
    pub top_k_blocks: usize,
}

impl Default for TieredKvConfig {
    fn default() -> Self {
        Self {
            sink_tokens: 128,
            local_window_tokens: 4096,
            block_tokens: 64,
            top_k_blocks: 32,
        }
    }
}

/// 128-bit compact landmark signature stored in VRAM for fast Hamming / PQ retrieval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LandmarkSig(pub u128);

impl LandmarkSig {
    pub const fn hamming_distance(self, other: Self) -> u32 {
        (self.0 ^ other.0).count_ones()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn landmark_hamming_distance_is_exact() {
        let a = LandmarkSig(0b1010_1100);
        let b = LandmarkSig(0b1001_1100);
        assert_eq!(a.hamming_distance(b), 2);
    }
}
