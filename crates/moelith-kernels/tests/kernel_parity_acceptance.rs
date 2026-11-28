//! Independent acceptance tests for `moelith-kernels` (`AGENTS.md` §3 & §4).
//!
//! All reference oracles in this file are implemented independently in FP64
//! rather than calling `moelith_kernels::reference_*` helpers.

use moelith_kernels::{
    cosine_similarity, cpu_dequant_q4_k_gemv, cpu_dequant_q8_0_gemv, cpu_gemv_f32,
    cpu_gqa_attention_f32, cpu_rope_f32, cuda_dequant_q4_k_gemv, cuda_rms_norm_f32,
    cuda_silu_mul_f32, has_cuda_kernels, max_abs_err,
};

fn fp16_bits_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 {
        -1.0f64
    } else {
        1.0f64
    };
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;
    match exp {
        0 => {
            if mant == 0 {
                sign * 0.0
            } else {
                sign * f64::from(mant) * 2.0f64.powi(-24)
            }
        }
        31 => {
            if mant == 0 {
                sign * f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => sign * (1.0 + f64::from(mant) / 1024.0) * 2.0f64.powi(i32::from(exp) - 15),
    }
}

fn fp64_rope_reference(
    input: &[f32],
    n_heads: usize,
    head_dim: usize,
    pos: u32,
    freq_base: f32,
) -> Vec<f32> {
    let mut out = input.to_vec();
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let exponent = -2.0 * (i as f64) / (head_dim as f64);
            let freq = f64::from(freq_base).powf(exponent);
            let angle = f64::from(pos) * freq;
            let c = angle.cos();
            let s = angle.sin();
            let x0 = f64::from(input[base + i]);
            let x1 = f64::from(input[base + i + half]);
            out[base + i] = (x0 * c - x1 * s) as f32;
            out[base + i + half] = (x0 * s + x1 * c) as f32;
        }
    }
    out
}

fn fp64_gqa_reference(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_q_heads: usize,
    n_kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_q_heads * head_dim];
    let group_size = n_q_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f64).sqrt();

    for qh in 0..n_q_heads {
        let kvh = qh / group_size;
        let q_head = &q[qh * head_dim..(qh + 1) * head_dim];
        let mut scores = Vec::with_capacity(seq_len);
        let mut max_score = f64::NEG_INFINITY;

        for t in 0..seq_len {
            let k_off = (t * n_kv_heads + kvh) * head_dim;
            let k_vec = &k_cache[k_off..k_off + head_dim];
            let dot: f64 = q_head
                .iter()
                .zip(k_vec)
                .map(|(&qi, &ki)| f64::from(qi) * f64::from(ki))
                .sum();
            let sc = dot * scale;
            if sc > max_score {
                max_score = sc;
            }
            scores.push(sc);
        }

        let weights: Vec<f64> = scores.iter().map(|&sc| (sc - max_score).exp()).collect();
        let denom: f64 = weights.iter().sum();

        for d in 0..head_dim {
            let mut acc = 0.0f64;
            for (t, &w) in weights.iter().enumerate() {
                let v_off = (t * n_kv_heads + kvh) * head_dim;
                acc += w * f64::from(v_cache[v_off + d]);
            }
            out[qh * head_dim + d] = (acc / denom) as f32;
        }
    }
    out
}

fn make_q8_0_blocks(rows: usize, cols: usize) -> Vec<u8> {
    let blocks_per_row = cols / 32;
    let mut blocks = vec![0u8; rows * blocks_per_row * 34];
    // IEEE-754 binary16 positive & negative scales: 0.5, -0.25, 0.125, -0.0625
    let scales: [u16; 4] = [0x3800, 0xB400, 0x3000, 0xAC00];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let off = (r * blocks_per_row + b) * 34;
            let d_bits = scales[(r + b) % scales.len()];
            blocks[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
            for i in 0..32 {
                let raw = i16::try_from((r * 29 + b * 17 + i * 11) % 251)
                    .expect("remainder < 251 fits in i16")
                    - 125;
                blocks[off + 2 + i] = (raw as i8).to_ne_bytes()[0];
            }
        }
    }
    blocks
}

fn fp64_q8_0_gemv_reference(blocks: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let blocks_per_row = cols / 32;
    let mut out = vec![0.0f32; rows];
    for (r, out_val) in out.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for b in 0..blocks_per_row {
            let off = (r * blocks_per_row + b) * 34;
            let d_bits = u16::from_le_bytes([blocks[off], blocks[off + 1]]);
            let d = fp16_bits_to_f64(d_bits);
            let mut block_dot = 0.0f64;
            for i in 0..32 {
                let q = i8::from_ne_bytes([blocks[off + 2 + i]]);
                block_dot += f64::from(q) * f64::from(x[b * 32 + i]);
            }
            acc += d * block_dot;
        }
        *out_val = acc as f32;
    }
    out
}

fn fp64_gemv_reference(weights: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for (r, out_val) in out.iter_mut().enumerate() {
        let row = &weights[r * cols..(r + 1) * cols];
        let acc: f64 = row
            .iter()
            .zip(x)
            .map(|(&w, &xi)| f64::from(w) * f64::from(xi))
            .sum();
        *out_val = acc as f32;
    }
    out
}

fn fp64_rms_norm_reference(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (x.len() as f64);
    let inv_rms = 1.0 / (mean_sq + f64::from(eps)).sqrt();
    x.iter()
        .zip(weight)
        .map(|(&xi, &wi)| (f64::from(xi) * inv_rms * f64::from(wi)) as f32)
        .collect()
}

fn fp64_silu_mul_reference(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
            let fg = f64::from(g);
            let sig = 1.0 / (1.0 + (-fg).exp());
            (fg * sig * f64::from(u)) as f32
        })
        .collect()
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn make_q4_k_blocks(rows: usize, cols: usize) -> Vec<u8> {
    let bpr = cols / 256;
    let mut buf = vec![0u8; rows * bpr * 144];
    for r in 0..rows {
        for b in 0..bpr {
            let off = (r * bpr + b) * 144;
            buf[off..off + 2].copy_from_slice(&0x3800u16.to_le_bytes());
            buf[off + 2..off + 4].copy_from_slice(&0x3400u16.to_le_bytes());
            for s in 0..12 {
                buf[off + 4 + s] = ((r * 7 + b * 3 + s + 1) & 0x3F) as u8;
            }
            for q in 0..128 {
                buf[off + 16 + q] = ((r * 13 + b * 5 + q) & 0xFF) as u8;
            }
        }
    }
    buf
}

fn fp64_q4_k_gemv_reference(blocks: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let bpr = cols / 256;
    let mut out = vec![0.0f32; rows];
    for (r, out_val) in out.iter_mut().enumerate() {
        let row_bytes = &blocks[r * bpr * 144..(r + 1) * bpr * 144];
        let mut acc = 0.0f64;
        for b in 0..bpr {
            let blk = &row_bytes[b * 144..(b + 1) * 144];
            let d = fp16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = fp16_bits_to_f64(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qs = &blk[16..144];
            let xb = &x[b * 256..(b + 1) * 256];
            for group in 0..4usize {
                let is = group * 2;
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let d1 = d * f64::from(sc1);
                let min1 = dmin * f64::from(m1);
                let d2 = d * f64::from(sc2);
                let min2 = dmin * f64::from(m2);
                let q = &qs[group * 32..(group + 1) * 32];
                for l in 0..32 {
                    acc += (d1 * f64::from(q[l] & 0x0F) - min1) * f64::from(xb[group * 64 + l]);
                    acc += (d2 * f64::from(q[l] >> 4) - min2) * f64::from(xb[group * 64 + 32 + l]);
                }
            }
        }
        *out_val = acc as f32;
    }
    out
}

#[test]
fn cpu_rope_f32_matches_fp64_reference_and_preserves_norm() {
    let n_heads = 4;
    let head_dim = 16;
    let pos = 7;
    let freq_base = 10_000.0f32;

    let input: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| ((i as f32) * 0.17 - 1.9).sin() * 2.5)
        .collect();
    let expected = fp64_rope_reference(&input, n_heads, head_dim, pos, freq_base);

    let mut actual = input.clone();
    cpu_rope_f32(&mut actual, n_heads, head_dim, pos, freq_base).unwrap();

    let err = max_abs_err(&expected, &actual).unwrap();
    assert!(err < 1e-5, "cpu_rope_f32 max_abs_err={err} >= 1e-5");

    // Verify per-head L2 norm preservation under orthogonal rotation.
    for h in 0..n_heads {
        let range = h * head_dim..(h + 1) * head_dim;
        let norm_before: f64 = input[range.clone()]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        let norm_after: f64 = actual[range]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        let norm_delta = (norm_before - norm_after).abs();
        assert!(
            norm_delta < 1e-5,
            "head {h} norm delta={norm_delta} >= 1e-5"
        );
    }
}

#[test]
fn cpu_gqa_attention_f32_matches_fp64_reference() {
    let n_q_heads = 4;
    let n_kv_heads = 2;
    let seq_len = 5;
    let head_dim = 8;

    let q: Vec<f32> = (0..n_q_heads * head_dim)
        .map(|i| ((i as f32) * 0.23 - 0.7).cos() * 1.4)
        .collect();
    let k_cache: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| ((i as f32) * 0.19 + 0.3).sin() * 1.8)
        .collect();
    let v_cache: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| ((i as f32) * 0.11 - 1.2).cos() * 2.1)
        .collect();

    let expected = fp64_gqa_reference(
        &q, &k_cache, &v_cache, n_q_heads, n_kv_heads, seq_len, head_dim,
    );
    let mut actual = vec![0.0f32; n_q_heads * head_dim];
    cpu_gqa_attention_f32(
        &q,
        &k_cache,
        &v_cache,
        &mut actual,
        n_q_heads,
        n_kv_heads,
        seq_len,
        head_dim,
    )
    .unwrap();

    let err = max_abs_err(&expected, &actual).unwrap();
    assert!(
        err < 1e-5,
        "cpu_gqa_attention_f32 max_abs_err={err} >= 1e-5"
    );
}

#[test]
fn cpu_dequant_q8_0_gemv_matches_fp64_reference() {
    let rows = 8;
    let cols = 128;
    let blocks = make_q8_0_blocks(rows, cols);
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.071 - 1.3).sin() * 0.85)
        .collect();

    let expected = fp64_q8_0_gemv_reference(&blocks, &x, rows, cols);
    let mut actual = vec![0.0f32; rows];
    cpu_dequant_q8_0_gemv(&blocks, &x, &mut actual, rows, cols).unwrap();

    let err = max_abs_err(&expected, &actual).unwrap();
    assert!(
        err < 1e-5,
        "cpu_dequant_q8_0_gemv max_abs_err={err} >= 1e-5"
    );
}

#[test]
fn cpu_gemv_f32_matches_fp64_reference() {
    let rows = 12;
    let cols = 96;
    let weights: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.037 - 0.5).cos() * 1.25)
        .collect();
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.053 + 0.2).sin() * 0.9)
        .collect();

    let expected = fp64_gemv_reference(&weights, &x, rows, cols);
    let mut actual = vec![0.0f32; rows];
    cpu_gemv_f32(&weights, &x, &mut actual, rows, cols).unwrap();

    let err = max_abs_err(&expected, &actual).unwrap();
    assert!(err < 1e-5, "cpu_gemv_f32 max_abs_err={err} >= 1e-5");
}

#[test]
fn invalid_dimensions_return_err() {
    // Q4_K requires cols % 256 == 0 (CPU and CUDA)
    let bad_q4_blocks = vec![0u8; 144];
    let bad_x = vec![1.0f32; 128];
    let mut bad_out = vec![0.0f32; 1];
    assert!(cpu_dequant_q4_k_gemv(&bad_q4_blocks, &bad_x, &mut bad_out, 1, 128).is_err());
    assert!(cuda_dequant_q4_k_gemv(&bad_q4_blocks, &bad_x, &mut bad_out, 1, 128).is_err());

    // Q8_0 requires cols % 32 == 0
    let bad_q8_blocks = vec![0u8; 34];
    let bad_x_q8 = vec![1.0f32; 30];
    assert!(cpu_dequant_q8_0_gemv(&bad_q8_blocks, &bad_x_q8, &mut bad_out, 1, 30).is_err());

    // RoPE requires even head_dim and positive freq_base
    let mut odd_rope = vec![1.0f32; 4 * 15];
    assert!(cpu_rope_f32(&mut odd_rope, 4, 15, 7, 10_000.0).is_err());
    let mut zero_base_rope = vec![1.0f32; 4 * 16];
    assert!(cpu_rope_f32(&mut zero_base_rope, 4, 16, 7, 0.0).is_err());

    // GQA requires n_q_heads % n_kv_heads == 0
    let q = vec![0.1f32; 5 * 8];
    let kv = vec![0.1f32; 3 * 2 * 8];
    let mut gqa_out = vec![0.0f32; 5 * 8];
    assert!(cpu_gqa_attention_f32(&q, &kv, &kv, &mut gqa_out, 5, 2, 3, 8).is_err());

    // GEMV rejects zero dims and mismatched lengths
    assert!(cpu_gemv_f32(&[], &[], &mut [], 0, 0).is_err());
    assert!(cpu_gemv_f32(&[1.0; 4], &[1.0; 2], &mut [0.0; 1], 2, 2).is_err());
}

#[test]
fn rtx_4090_cuda_kernels_are_compiled_and_pass_parity() {
    assert!(
        has_cuda_kernels(),
        "expected has_cuda_kernels() == true on this host"
    );

    let n = 512usize;
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.019 - 1.7).sin()).collect();
    let w: Vec<f32> = (0..n)
        .map(|i| 0.75 + ((i as f32) * 0.029).cos() * 0.5)
        .collect();
    let up: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.031).cos()).collect();

    // 1. CUDA RMSNorm parity
    let ref_rms = fp64_rms_norm_reference(&x, &w, 1e-6);
    let mut gpu_rms = vec![0.0f32; n];
    cuda_rms_norm_f32(&x, &w, 1e-6, &mut gpu_rms).unwrap();
    let rms_err = max_abs_err(&ref_rms, &gpu_rms).unwrap();
    assert!(rms_err < 1e-4, "cuda_rms_norm_f32 max_abs_err={rms_err}");
    assert!(cosine_similarity(&ref_rms, &gpu_rms).unwrap() > 0.999_999);

    // 2. CUDA SiLU * Up parity
    let ref_silu = fp64_silu_mul_reference(&x, &up);
    let mut gpu_silu = vec![0.0f32; n];
    cuda_silu_mul_f32(&x, &up, &mut gpu_silu).unwrap();
    let silu_err = max_abs_err(&ref_silu, &gpu_silu).unwrap();
    assert!(silu_err < 1e-4, "cuda_silu_mul_f32 max_abs_err={silu_err}");

    // 3. CUDA Q4_K GEMV parity
    let rows = 32usize;
    let blocks = make_q4_k_blocks(rows, n);
    let ref_q4 = fp64_q4_k_gemv_reference(&blocks, &x, rows, n);
    let mut gpu_q4 = vec![0.0f32; rows];
    cuda_dequant_q4_k_gemv(&blocks, &x, &mut gpu_q4, rows, n).unwrap();
    let q4_err = max_abs_err(&ref_q4, &gpu_q4).unwrap();
    assert!(q4_err < 1e-3, "cuda_dequant_q4_k_gemv max_abs_err={q4_err}");
    assert!(cosine_similarity(&ref_q4, &gpu_q4).unwrap() > 0.999_99);
}
