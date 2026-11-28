//! Independent acceptance tests for RFC-0005 3-Tier 1M+ Landmark KV Cache (`AGENTS.md` §4).

use moelith_kv::{TieredKvCache, TieredKvConfig};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_signed_unit(&mut self) -> f32 {
        // Maps top 24 bits deterministically into [-1.0, 1.0].
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

fn random_unit_vec(rng: &mut SplitMix64, dim: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..dim).map(|_| rng.next_signed_unit()).collect();
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for x in &mut v {
            *x *= inv;
        }
    }
    v
}

#[test]
fn tiered_kv_append_eviction_and_compression_ratio() {
    let cfg = TieredKvConfig {
        sink_tokens: 16,
        local_window_tokens: 64,
        block_tokens: 32,
        top_k_blocks: 32,
    };
    let dim = 32usize;
    let mut cache = TieredKvCache::new(cfg, dim);
    let mut rng = SplitMix64(0x5EED_CAFE_1234_5678);

    for _ in 0..256 {
        let k: Vec<f32> = (0..dim).map(|_| rng.next_signed_unit()).collect();
        let v: Vec<f32> = (0..dim).map(|_| rng.next_signed_unit()).collect();
        cache.append(&k, &v);
    }

    assert_eq!(cache.total_tokens(), 256);
    assert_eq!(cache.sink_count(), 16);
    assert!(
        cache.window_count() <= 96,
        "expected window_count <= 96, got {}",
        cache.window_count()
    );
    assert!(
        cache.cold_block_count() >= 5,
        "expected cold_block_count >= 5, got {}",
        cache.cold_block_count()
    );

    let cold_tokens: usize = (0..cache.cold_block_count())
        .map(|id| cache.get_cold_block(id).unwrap().num_tokens)
        .sum();
    let fp16_bytes = 2 * cold_tokens * dim * 2;
    let compressed_bytes = cache.total_cold_compressed_bytes();
    let ratio = (fp16_bytes as f64) / (compressed_bytes as f64);
    eprintln!(
        "TieredKvCache append: cold_blocks={}, cold_tokens={cold_tokens}, \
         fp16_bytes={fp16_bytes}, compressed_bytes={compressed_bytes}, ratio={ratio:.2}x",
        cache.cold_block_count()
    );
    assert!(
        ratio >= 7.0,
        "expected 2-bit compression ratio >= 7.0x vs FP16, got {ratio:.2}x"
    );

    let blk0 = cache.get_cold_block(0).unwrap();
    let (k_dec, v_dec) = blk0.decompress(dim);
    assert_eq!(k_dec.len(), blk0.num_tokens * dim);
    assert_eq!(v_dec.len(), blk0.num_tokens * dim);
    assert!(k_dec.iter().all(|x| x.is_finite()));
    assert!(v_dec.iter().all(|x| x.is_finite()));
}

#[test]
fn tiered_kv_256k_needle_in_a_haystack_retrieval() {
    let num_blocks = 4096usize;
    let block_tokens = 64usize;
    let dim = 64usize;
    let cfg = TieredKvConfig {
        sink_tokens: 16,
        local_window_tokens: 64,
        block_tokens,
        top_k_blocks: 32,
    };
    let mut cache = TieredKvCache::new(cfg, dim);
    let mut rng = SplitMix64(0xA11C_E256_B10C_4096);

    // Pick 100 distinct needle blocks spread evenly across 0..4096.
    let needle_ids: Vec<usize> = (0..100).map(|i| i * 40 + 17).collect();
    let mut needle_means: Vec<(usize, Vec<f32>)> = Vec::with_capacity(needle_ids.len());

    // Reusable 64*64=4096-element payload template to avoid 256K redundant allocations.
    let k_template: Vec<f32> = (0..block_tokens * dim)
        .map(|i| ((i as f32) * 0.031).sin())
        .collect();
    let v_template: Vec<f32> = (0..block_tokens * dim)
        .map(|i| ((i as f32) * 0.023).cos())
        .collect();

    let mut next_needle_ptr = 0usize;
    for block_idx in 0..num_blocks {
        let mean_k = random_unit_vec(&mut rng, dim);
        if next_needle_ptr < needle_ids.len() && needle_ids[next_needle_ptr] == block_idx {
            needle_means.push((block_idx, mean_k.clone()));
            next_needle_ptr += 1;
        }
        cache.push_cold_block(
            block_idx * block_tokens,
            block_tokens,
            &mean_k,
            &k_template,
            &v_template,
        );
    }

    assert_eq!(needle_means.len(), 100);
    assert!(
        cache.total_tokens() >= 262_144,
        "expected total_tokens >= 262_144, got {}",
        cache.total_tokens()
    );
    assert_eq!(
        cache.landmark_index_bytes(),
        4096 * 16,
        "expected 64 KB landmark index (4096 * 16 bytes)"
    );

    let mut hits = 0usize;
    for (needle_id, mean_k) in &needle_means {
        let noisy_query: Vec<f32> = mean_k
            .iter()
            .map(|&v| v + rng.next_signed_unit() * 0.05)
            .collect();
        let top_k = cache.retrieve_top_k_block_ids(&noisy_query);
        assert_eq!(top_k.len(), 32);
        if top_k.contains(needle_id) {
            hits += 1;
        }
    }

    eprintln!(
        "256K Needle-in-a-Haystack: hits={hits}/100 ({hits}%), \
         total_tokens={}, landmark_index_bytes={}",
        cache.total_tokens(),
        cache.landmark_index_bytes()
    );
    assert!(
        hits >= 98,
        "expected >= 98% recall across 256K tokens (4096 blocks), got {hits}/100"
    );
}
