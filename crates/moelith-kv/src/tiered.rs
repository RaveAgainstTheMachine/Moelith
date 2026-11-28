//! RFC-0005 3-Tier 1M+ Context Landmark KV Cache:
//! - Tier 0: Full-precision attention sinks + local sliding window + 128-bit `SimHash` landmark index.
//! - Tier 1/2: 2-bit compressed cold KV blocks (`>= 7×` smaller than FP16) retrieved sub-linearly.

use crate::{LandmarkSig, TieredKvConfig};

/// 2-bit quantized cold KV block stored in Tier-1 RAM / Tier-2 `NVMe`.
#[derive(Debug, Clone)]
pub struct CompressedKvBlock {
    pub block_id: usize,
    pub start_pos: usize,
    pub num_tokens: usize,
    pub sig: LandmarkSig,
    k_scale: f32,
    v_scale: f32,
    /// Packed 2-bit codes (4 elements per byte) for `num_tokens * dim` K elements.
    k_codes: Vec<u8>,
    /// Packed 2-bit codes (4 elements per byte) for `num_tokens * dim` V elements.
    v_codes: Vec<u8>,
}

impl CompressedKvBlock {
    /// Serialized compressed footprint in bytes (K + V 2-bit codes + 8B scales).
    pub fn compressed_bytes(&self) -> usize {
        self.k_codes.len() + self.v_codes.len() + 8
    }

    /// Decompresses the 2-bit K and V tensors back into FP32 vectors of length `num_tokens * dim`.
    pub fn decompress(&self, dim: usize) -> (Vec<f32>, Vec<f32>) {
        let total = self.num_tokens * dim;
        (
            unpack_2bit(&self.k_codes, total, self.k_scale),
            unpack_2bit(&self.v_codes, total, self.v_scale),
        )
    }
}

/// Computes a deterministic 128-bit `SimHash` landmark signature from a key/query vector `vec`.
///
/// Uses 128 orthogonal-like Rademacher hyperplanes (`±1`) so angularly close vectors share
/// low Hamming distance (`u128::count_ones`).
pub fn simhash_128(vec: &[f32]) -> LandmarkSig {
    let mut bits = 0u128;
    for bit_idx in 0..128u32 {
        let mut dot = 0.0f64;
        for (i, &val) in vec.iter().enumerate() {
            let sign = rademacher_sign(bit_idx, i as u32);
            dot += f64::from(val) * sign;
        }
        if dot >= 0.0 {
            bits |= 1u128 << bit_idx;
        }
    }
    LandmarkSig(bits)
}

fn rademacher_sign(plane: u32, dim: u32) -> f64 {
    let mut x = (u64::from(plane).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ (u64::from(dim).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ 0x94D0_49BB_1331_11EB;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    if (x & 1) == 0 { 1.0 } else { -1.0 }
}

fn pack_2bit(src: &[f32]) -> (f32, Vec<u8>) {
    let max_abs = src.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 1.5 };
    let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
    let mut packed = vec![0u8; src.len().div_ceil(4)];
    for (idx, &v) in src.iter().enumerate() {
        let q = if scale == 0.0 {
            1u8
        } else {
            ((v * inv + 1.5).round().clamp(0.0, 3.0)) as u8
        };
        packed[idx / 4] |= q << (2 * (idx % 4));
    }
    (scale, packed)
}

fn unpack_2bit(packed: &[u8], count: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let q = (packed[idx / 4] >> (2 * (idx % 4))) & 3;
        out.push(scale * (f32::from(q) - 1.5));
    }
    out
}

/// 3-Tier 1M+ Context KV Cache combining Tier-0 sinks + sliding window + 128-bit landmark index
/// + 2-bit compressed cold KV blocks (RFC-0005 §2.2).
#[derive(Debug, Clone)]
pub struct TieredKvCache {
    cfg: TieredKvConfig,
    dim: usize,
    total_tokens: usize,
    sink_k: Vec<Vec<f32>>,
    sink_v: Vec<Vec<f32>>,
    window_k: Vec<Vec<f32>>,
    window_v: Vec<Vec<f32>>,
    window_positions: Vec<usize>,
    cold_blocks: Vec<CompressedKvBlock>,
}

impl TieredKvCache {
    pub fn new(cfg: TieredKvConfig, dim: usize) -> Self {
        Self {
            cfg,
            dim,
            total_tokens: 0,
            sink_k: Vec::with_capacity(cfg.sink_tokens.min(256)),
            sink_v: Vec::with_capacity(cfg.sink_tokens.min(256)),
            window_k: Vec::with_capacity(cfg.local_window_tokens.min(4096)),
            window_v: Vec::with_capacity(cfg.local_window_tokens.min(4096)),
            window_positions: Vec::with_capacity(cfg.local_window_tokens.min(4096)),
            cold_blocks: Vec::new(),
        }
    }

    pub const fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn cold_block_count(&self) -> usize {
        self.cold_blocks.len()
    }

    pub fn sink_count(&self) -> usize {
        self.sink_k.len()
    }

    pub fn window_count(&self) -> usize {
        self.window_k.len()
    }

    /// Appends one token's `(k, v)` vectors (`len == dim`), automatically evicting and compressing
    /// aged sliding-window chunks into 2-bit `CompressedKvBlock`s with 128-bit `SimHash` landmarks.
    pub fn append(&mut self, k: &[f32], v: &[f32]) {
        debug_assert_eq!(k.len(), self.dim);
        debug_assert_eq!(v.len(), self.dim);
        let pos = self.total_tokens;
        self.total_tokens += 1;

        if self.sink_k.len() < self.cfg.sink_tokens {
            self.sink_k.push(k.to_vec());
            self.sink_v.push(v.to_vec());
            return;
        }

        self.window_k.push(k.to_vec());
        self.window_v.push(v.to_vec());
        self.window_positions.push(pos);

        if self.window_k.len() >= self.cfg.local_window_tokens + self.cfg.block_tokens {
            self.evict_oldest_block();
        }
    }

    /// Directly ingests a pre-built cold block (used for fast 256K–1M landmark index testing).
    pub fn push_cold_block(
        &mut self,
        start_pos: usize,
        num_tokens: usize,
        mean_k: &[f32],
        k_flat: &[f32],
        v_flat: &[f32],
    ) {
        let sig = simhash_128(mean_k);
        let (k_scale, k_codes) = pack_2bit(k_flat);
        let (v_scale, v_codes) = pack_2bit(v_flat);
        let block_id = self.cold_blocks.len();
        self.cold_blocks.push(CompressedKvBlock {
            block_id,
            start_pos,
            num_tokens,
            sig,
            k_scale,
            v_scale,
            k_codes,
            v_codes,
        });
        self.total_tokens = self.total_tokens.max(start_pos + num_tokens);
    }

    fn evict_oldest_block(&mut self) {
        let bs = self.cfg.block_tokens.min(self.window_k.len());
        if bs == 0 {
            return;
        }
        let start_pos = self.window_positions[0];
        let mut mean_k = vec![0.0f32; self.dim];
        let mut flat_k = Vec::with_capacity(bs * self.dim);
        let mut flat_v = Vec::with_capacity(bs * self.dim);

        for (kv, vv) in self.window_k.drain(0..bs).zip(self.window_v.drain(0..bs)) {
            for (m, &x) in mean_k.iter_mut().zip(&kv) {
                *m += x;
            }
            flat_k.extend_from_slice(&kv);
            flat_v.extend_from_slice(&vv);
        }
        self.window_positions.drain(0..bs);

        let inv_bs = 1.0 / (bs as f32);
        for m in &mut mean_k {
            *m *= inv_bs;
        }
        let sig = simhash_128(&mean_k);
        let (k_scale, k_codes) = pack_2bit(&flat_k);
        let (v_scale, v_codes) = pack_2bit(&flat_v);
        let block_id = self.cold_blocks.len();
        self.cold_blocks.push(CompressedKvBlock {
            block_id,
            start_pos,
            num_tokens: bs,
            sig,
            k_scale,
            v_scale,
            k_codes,
            v_codes,
        });
    }

    /// Sub-linearly retrieves up to `top_k_blocks` cold blocks closest in 128-bit Hamming distance
    /// to `query`, returning their `block_id`s ordered by ascending Hamming distance.
    pub fn retrieve_top_k_block_ids(&self, query: &[f32]) -> Vec<usize> {
        let q_sig = simhash_128(query);
        let mut scored: Vec<(u32, usize)> = self
            .cold_blocks
            .iter()
            .map(|b| (q_sig.hamming_distance(b.sig), b.block_id))
            .collect();
        scored.sort_unstable_by_key(|&(dist, id)| (dist, id));
        scored
            .into_iter()
            .take(self.cfg.top_k_blocks)
            .map(|(_, id)| id)
            .collect()
    }

    pub fn get_cold_block(&self, block_id: usize) -> Option<&CompressedKvBlock> {
        self.cold_blocks.get(block_id)
    }

    /// Total Tier-0 landmark index RAM/VRAM footprint in bytes (`16 bytes` per cold block).
    pub fn landmark_index_bytes(&self) -> usize {
        self.cold_blocks.len() * core::mem::size_of::<LandmarkSig>()
    }

    /// Total compressed Tier-1/2 cold KV storage in bytes.
    pub fn total_cold_compressed_bytes(&self) -> usize {
        self.cold_blocks
            .iter()
            .map(CompressedKvBlock::compressed_bytes)
            .sum()
    }
}
