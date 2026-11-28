//! Hybrid linear-attention state & 3-tier PQ/SimHash landmark KV cache (RFC-0005).

pub mod tiered;

pub use tiered::{CompressedKvBlock, TieredKvCache, simhash_128};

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

/// Dense per-layer FP32 KV cache used by Phase 1 single-token decode (and Tier-0 local window).
#[derive(Debug, Clone)]
pub struct LayerKvCache {
    n_kv_heads: usize,
    head_dim: usize,
    max_seq_len: usize,
    seq_len: usize,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
}

impl LayerKvCache {
    /// Pre-allocates fixed KV storage for `max_seq_len` positions.
    pub fn new(n_kv_heads: usize, head_dim: usize, max_seq_len: usize) -> Self {
        let cap = max_seq_len * n_kv_heads * head_dim;
        Self {
            n_kv_heads,
            head_dim,
            max_seq_len,
            seq_len: 0,
            k_buf: vec![0.0; cap],
            v_buf: vec![0.0; cap],
        }
    }

    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn clear(&mut self) {
        self.seq_len = 0;
    }

    /// Rewinds active KV length to `new_seq_len` (used on speculative draft rejection).
    pub fn truncate(&mut self, new_seq_len: usize) {
        if new_seq_len < self.seq_len {
            self.seq_len = new_seq_len;
        }
    }

    /// Writes `k` and `v` vectors for token position `pos`.
    ///
    /// Returns an error if `pos >= max_seq_len` (no silent wrap-around that would evict
    /// BOS/attention sinks or corrupt `truncate()` on speculative rewind).
    pub fn write(&mut self, pos: usize, k: &[f32], v: &[f32]) -> moelith_core::Result<()> {
        let stride = self.n_kv_heads * self.head_dim;
        if k.len() != stride || v.len() != stride {
            return Err(moelith_core::MoelithError::InvalidArg(format!(
                "KV write vector length mismatch: expected {stride}, got ({}, {})",
                k.len(),
                v.len()
            )));
        }
        if pos >= self.max_seq_len {
            return Err(moelith_core::MoelithError::InvalidArg(format!(
                "KV cache context length exceeded: pos={pos} >= max_seq_len={}",
                self.max_seq_len
            )));
        }
        let off = pos * stride;
        self.k_buf[off..off + stride].copy_from_slice(k);
        self.v_buf[off..off + stride].copy_from_slice(v);
        if pos + 1 > self.seq_len {
            self.seq_len = pos + 1;
        }
        Ok(())
    }

    pub fn k_active(&self) -> &[f32] {
        &self.k_buf[..self.seq_len * self.n_kv_heads * self.head_dim]
    }

    pub fn v_active(&self) -> &[f32] {
        &self.v_buf[..self.seq_len * self.n_kv_heads * self.head_dim]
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

    #[test]
    fn layer_kv_cache_enforces_hard_limit_and_truncate_semantics() {
        let mut kv = LayerKvCache::new(2, 4, 3);
        let stride = 8;
        for pos in 0..3 {
            let k = vec![pos as f32 + 1.0; stride];
            let v = vec![pos as f32 + 10.0; stride];
            kv.write(pos, &k, &v).unwrap();
        }
        assert_eq!(kv.seq_len(), 3);
        // Writing at pos == max_seq_len must fail rather than silently overwriting BOS/sinks.
        let err = kv.write(3, &vec![99.0; stride], &vec![99.0; stride]);
        assert!(err.is_err());
        assert_eq!(kv.k_active()[0], 1.0); // BOS slot untouched.

        // Truncate rewinds seq_len cleanly and allows subsequent writes in bounds.
        kv.truncate(1);
        assert_eq!(kv.seq_len(), 1);
        assert_eq!(kv.k_active().len(), stride);
        kv.write(1, &vec![42.0; stride], &vec![43.0; stride])
            .unwrap();
        assert_eq!(kv.seq_len(), 2);
        assert_eq!(kv.k_active()[stride], 42.0);
    }
}
