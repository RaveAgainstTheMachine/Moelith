//! Independent acceptance tests for `moelith-kernels` (`AGENTS.md` §3 & §4).
//!
//! All reference oracles in this file are implemented independently in FP64
//! rather than calling `moelith_kernels::reference_*` helpers.

use moelith_kernels::{
    cosine_similarity, cpu_dequant_q4_k_gemv, cpu_dequant_q8_0_gemv, cpu_gemv_f32,
    cpu_gqa_attention_f32, cpu_rope_f32, cuda_dequant_q4_k_gemm, cuda_dequant_q4_k_gemv,
    cuda_rms_norm_f32, cuda_silu_mul_f32, dequant_ggml_row, gemm_ggml_bytes, gemv_ggml_bytes,
    has_cuda_kernels, max_abs_err,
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

fn bf16_bits_to_f64(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

fn make_f16_bytes(rows: usize, cols: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        for c in 0..cols {
            let sign = u16::from((r + c).is_multiple_of(3)) << 15;
            let exp = 11u16 + (((r * 5 + c * 3) % 6) as u16); // 2^-4 .. 2^1
            let mant = ((r * 131 + c * 73) % 1024) as u16;
            let bits = sign | (exp << 10) | mant;
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
    }
    bytes
}

fn make_bf16_bytes(rows: usize, cols: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        for c in 0..cols {
            let sign = u16::from((r * 3 + c) % 4 == 1) << 15;
            let exp = 122u16 + (((r * 7 + c * 11) % 7) as u16); // 2^-5 .. 2^1
            let mant = ((r * 37 + c * 19) % 128) as u16;
            let bits = sign | (exp << 7) | mant;
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
    }
    bytes
}

fn make_q4_0_blocks(rows: usize, cols: usize) -> Vec<u8> {
    let bpr = cols / 32;
    let mut blocks = vec![0u8; rows * bpr * 18];
    let scales: [u16; 4] = [0x3400, 0xB000, 0x3000, 0xAC00]; // 0.25, -0.125, 0.125, -0.0625
    for r in 0..rows {
        for b in 0..bpr {
            let off = (r * bpr + b) * 18;
            let d_bits = scales[(r + b) % scales.len()];
            blocks[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
            for j in 0..16 {
                blocks[off + 2 + j] = ((r * 19 + b * 7 + j * 13) & 0xFF) as u8;
            }
        }
    }
    blocks
}

fn make_q6_k_blocks(rows: usize, cols: usize) -> Vec<u8> {
    let bpr = cols / 256;
    let mut blocks = vec![0u8; rows * bpr * 210];
    let scales_d: [u16; 4] = [0x3000, 0xAC00, 0x2C00, 0xB000]; // 0.125, -0.0625, 0.0625, -0.125
    for r in 0..rows {
        for b in 0..bpr {
            let off = (r * bpr + b) * 210;
            for i in 0..128 {
                blocks[off + i] = ((r * 23 + b * 11 + i * 7) & 0xFF) as u8;
            }
            for i in 0..64 {
                blocks[off + 128 + i] = ((r * 17 + b * 13 + i * 5) & 0xFF) as u8;
            }
            for i in 0..16 {
                let sc = i8::try_from((r * 7 + b * 3 + i * 5) % 25).unwrap() - 12;
                blocks[off + 192 + i] = sc.to_ne_bytes()[0];
            }
            let d_bits = scales_d[(r + b) % scales_d.len()];
            blocks[off + 208..off + 210].copy_from_slice(&d_bits.to_le_bytes());
        }
    }
    blocks
}

fn fp64_f16_gemv_reference(bytes: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for (r, out_val) in out.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for (c, &xi) in x.iter().enumerate() {
            let off = (r * cols + c) * 2;
            let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            acc += fp16_bits_to_f64(bits) * f64::from(xi);
        }
        *out_val = acc as f32;
    }
    out
}

fn fp64_bf16_gemv_reference(bytes: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for (r, out_val) in out.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for (c, &xi) in x.iter().enumerate() {
            let off = (r * cols + c) * 2;
            let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            acc += bf16_bits_to_f64(bits) * f64::from(xi);
        }
        *out_val = acc as f32;
    }
    out
}

fn fp64_q4_0_gemv_reference(blocks: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let bpr = cols / 32;
    let mut out = vec![0.0f32; rows];
    for (r, out_val) in out.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for b in 0..bpr {
            let off = (r * bpr + b) * 18;
            let d = fp16_bits_to_f64(u16::from_le_bytes([blocks[off], blocks[off + 1]]));
            let qs = &blocks[off + 2..off + 18];
            let xb = &x[b * 32..(b + 1) * 32];
            let mut block_dot = 0.0f64;
            for j in 0..16 {
                let v0 = i32::from(qs[j] & 0x0F) - 8;
                let v1 = i32::from(qs[j] >> 4) - 8;
                block_dot +=
                    f64::from(v0) * f64::from(xb[j]) + f64::from(v1) * f64::from(xb[j + 16]);
            }
            acc += d * block_dot;
        }
        *out_val = acc as f32;
    }
    out
}

fn fp64_q6_k_gemv_reference(blocks: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let bpr = cols / 256;
    let mut out = vec![0.0f32; rows];
    for (r, out_val) in out.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for b in 0..bpr {
            let blk = &blocks[(r * bpr + b) * 210..(r * bpr + b + 1) * 210];
            let ql = &blk[0..128];
            let qh = &blk[128..192];
            let sc = &blk[192..208];
            let d = fp16_bits_to_f64(u16::from_le_bytes([blk[208], blk[209]]));
            let xb = &x[b * 256..(b + 1) * 256];

            for n in (0..256).step_by(128) {
                let q_low = &ql[n / 2..];
                let q_high = &qh[n / 4..];
                let sc_n = &sc[n / 16..];
                let xn = &xb[n..];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = i32::from((q_low[l] & 0x0F) | ((q_high[l] & 3) << 4)) - 32;
                    let q2 = i32::from((q_low[l + 32] & 0x0F) | (((q_high[l] >> 2) & 3) << 4)) - 32;
                    let q3 = i32::from((q_low[l] >> 4) | (((q_high[l] >> 4) & 3) << 4)) - 32;
                    let q4 = i32::from((q_low[l + 32] >> 4) | (((q_high[l] >> 6) & 3) << 4)) - 32;
                    let s1 = i8::from_ne_bytes([sc_n[is]]);
                    let s2 = i8::from_ne_bytes([sc_n[is + 2]]);
                    let s3 = i8::from_ne_bytes([sc_n[is + 4]]);
                    let s4 = i8::from_ne_bytes([sc_n[is + 6]]);
                    acc += d * f64::from(s1) * f64::from(q1) * f64::from(xn[l]);
                    acc += d * f64::from(s2) * f64::from(q2) * f64::from(xn[l + 32]);
                    acc += d * f64::from(s3) * f64::from(q3) * f64::from(xn[l + 64]);
                    acc += d * f64::from(s4) * f64::from(q4) * f64::from(xn[l + 96]);
                }
            }
        }
        *out_val = acc as f32;
    }
    out
}

#[test]
fn gemv_ggml_bytes_f16_bf16_q4_0_q6_k_match_fp64_reference() {
    let rows = 8;
    let cols = 512;
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.043 - 0.8).sin() * 0.75)
        .collect();

    // F16 (ggml_type = 1)
    {
        let weights = make_f16_bytes(rows, cols);
        let expected = fp64_f16_gemv_reference(&weights, &x, rows, cols);
        let mut actual = vec![0.0f32; rows];
        gemv_ggml_bytes(1, &weights, &x, &mut actual, rows, cols).unwrap();
        let err = max_abs_err(&expected, &actual).unwrap();
        assert!(err < 1e-4, "F16 gemv max_abs_err={err} >= 1e-4");
    }

    // BF16 (ggml_type = 30)
    {
        let weights = make_bf16_bytes(rows, cols);
        let expected = fp64_bf16_gemv_reference(&weights, &x, rows, cols);
        let mut actual = vec![0.0f32; rows];
        gemv_ggml_bytes(30, &weights, &x, &mut actual, rows, cols).unwrap();
        let err = max_abs_err(&expected, &actual).unwrap();
        assert!(err < 1e-4, "BF16 gemv max_abs_err={err} >= 1e-4");
    }

    // Q4_0 (ggml_type = 2)
    {
        let blocks = make_q4_0_blocks(rows, cols);
        let expected = fp64_q4_0_gemv_reference(&blocks, &x, rows, cols);
        let mut actual = vec![0.0f32; rows];
        gemv_ggml_bytes(2, &blocks, &x, &mut actual, rows, cols).unwrap();
        let err = max_abs_err(&expected, &actual).unwrap();
        assert!(err < 1e-4, "Q4_0 gemv max_abs_err={err} >= 1e-4");
    }

    // Q6_K (ggml_type = 14)
    {
        let blocks = make_q6_k_blocks(rows, cols);
        let expected = fp64_q6_k_gemv_reference(&blocks, &x, rows, cols);
        let mut actual = vec![0.0f32; rows];
        gemv_ggml_bytes(14, &blocks, &x, &mut actual, rows, cols).unwrap();
        let err = max_abs_err(&expected, &actual).unwrap();
        assert!(err < 1e-4, "Q6_K gemv max_abs_err={err} >= 1e-4");
    }
}

#[test]
fn dequant_ggml_row_f32_f16_q8_0_q4_k_bf16_match_fp64_reference() {
    let rows = 4;
    let cols = 512;

    // F32 (ggml_type = 0)
    let mut f32_bytes = Vec::with_capacity(rows * cols * 4);
    let mut f32_vals = Vec::with_capacity(rows * cols);
    for i in 0..rows * cols {
        let v = ((i as f32) * 0.031 - 1.1).sin() * 2.5;
        f32_vals.push(v);
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut out = vec![0.0f32; cols];
    for r in 0..rows {
        dequant_ggml_row(0, &f32_bytes, r, cols, &mut out).unwrap();
        let err = max_abs_err(&f32_vals[r * cols..(r + 1) * cols], &out).unwrap();
        assert!(err == 0.0, "F32 dequant row {r} err={err}");
    }

    // F16 (ggml_type = 1)
    let f16_bytes = make_f16_bytes(rows, cols);
    for r in 0..rows {
        dequant_ggml_row(1, &f16_bytes, r, cols, &mut out).unwrap();
        let expected: Vec<f32> = (0..cols)
            .map(|c| {
                let off = (r * cols + c) * 2;
                fp16_bits_to_f64(u16::from_le_bytes([f16_bytes[off], f16_bytes[off + 1]])) as f32
            })
            .collect();
        let err = max_abs_err(&expected, &out).unwrap();
        assert!(err < 1e-6, "F16 dequant row {r} err={err}");
    }

    // Q8_0 (ggml_type = 8)
    let q8_blocks = make_q8_0_blocks(rows, cols);
    let bpr_q8 = cols / 32;
    for r in 0..rows {
        dequant_ggml_row(8, &q8_blocks, r, cols, &mut out).unwrap();
        let mut expected = vec![0.0f32; cols];
        for b in 0..bpr_q8 {
            let off = (r * bpr_q8 + b) * 34;
            let d = fp16_bits_to_f64(u16::from_le_bytes([q8_blocks[off], q8_blocks[off + 1]]));
            for i in 0..32 {
                let q = i8::from_ne_bytes([q8_blocks[off + 2 + i]]);
                expected[b * 32 + i] = (d * f64::from(q)) as f32;
            }
        }
        let err = max_abs_err(&expected, &out).unwrap();
        assert!(err < 1e-6, "Q8_0 dequant row {r} err={err}");
    }

    // Q4_K (ggml_type = 12)
    let q4k_blocks = make_q4_k_blocks(rows, cols);
    let bpr_q4k = cols / 256;
    for r in 0..rows {
        dequant_ggml_row(12, &q4k_blocks, r, cols, &mut out).unwrap();
        let mut expected = vec![0.0f32; cols];
        for b in 0..bpr_q4k {
            let blk = &q4k_blocks[(r * bpr_q4k + b) * 144..(r * bpr_q4k + b + 1) * 144];
            let d = fp16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = fp16_bits_to_f64(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qs = &blk[16..144];
            for group in 0..4usize {
                let (sc1, m1) = get_scale_min_k4(group * 2, scales);
                let (sc2, m2) = get_scale_min_k4(group * 2 + 1, scales);
                let d1 = d * f64::from(sc1);
                let min1 = dmin * f64::from(m1);
                let d2 = d * f64::from(sc2);
                let min2 = dmin * f64::from(m2);
                let q = &qs[group * 32..(group + 1) * 32];
                for l in 0..32 {
                    expected[b * 256 + group * 64 + l] =
                        (d1 * f64::from(q[l] & 0x0F) - min1) as f32;
                    expected[b * 256 + group * 64 + 32 + l] =
                        (d2 * f64::from(q[l] >> 4) - min2) as f32;
                }
            }
        }
        let err = max_abs_err(&expected, &out).unwrap();
        assert!(err < 1e-6, "Q4_K dequant row {r} err={err}");
    }

    // BF16 (ggml_type = 30)
    let bf16_bytes = make_bf16_bytes(rows, cols);
    for r in 0..rows {
        dequant_ggml_row(30, &bf16_bytes, r, cols, &mut out).unwrap();
        let expected: Vec<f32> = (0..cols)
            .map(|c| {
                let off = (r * cols + c) * 2;
                bf16_bits_to_f64(u16::from_le_bytes([bf16_bytes[off], bf16_bytes[off + 1]])) as f32
            })
            .collect();
        let err = max_abs_err(&expected, &out).unwrap();
        assert!(err == 0.0, "BF16 dequant row {r} err={err}");
    }
}

const KVALUES_IQ4NL_REF: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn make_q5_k_blocks(rows: usize, cols: usize) -> Vec<u8> {
    let bpr = cols / 256;
    let mut blocks = vec![0u8; rows * bpr * 176];
    let scales_d: [u16; 4] = [0x3400, 0xB000, 0x3000, 0xAC00]; // 0.25, -0.125, 0.125, -0.0625
    let scales_dmin: [u16; 4] = [0x3000, 0xAC00, 0x2C00, 0xB000]; // 0.125, -0.0625, 0.0625, -0.125
    for r in 0..rows {
        for b in 0..bpr {
            let off = (r * bpr + b) * 176;
            let d_bits = scales_d[(r + b) % scales_d.len()];
            let dmin_bits = scales_dmin[(r + b) % scales_dmin.len()];
            blocks[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
            blocks[off + 2..off + 4].copy_from_slice(&dmin_bits.to_le_bytes());
            for s in 0..12 {
                blocks[off + 4 + s] = ((r * 29 + b * 17 + s * 23 + 7) & 0xFF) as u8;
            }
            for i in 0..32 {
                blocks[off + 16 + i] = ((r * 19 + b * 11 + i * 37) & 0xFF) as u8;
            }
            for i in 0..128 {
                blocks[off + 48 + i] = ((r * 13 + b * 7 + i * 17) & 0xFF) as u8;
            }
        }
    }
    blocks
}

fn make_iq4_nl_blocks(rows: usize, cols: usize) -> Vec<u8> {
    let bpr = cols / 32;
    let mut blocks = vec![0u8; rows * bpr * 18];
    let scales_d: [u16; 4] = [0x2C00, 0xAC00, 0x2800, 0xA800]; // 0.0625, -0.0625, 0.03125, -0.03125
    for r in 0..rows {
        for b in 0..bpr {
            let off = (r * bpr + b) * 18;
            let d_bits = scales_d[(r + b) % scales_d.len()];
            blocks[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
            for j in 0..16 {
                let lo = ((r * 5 + b * 3 + j) & 0x0F) as u8;
                let hi = ((r * 7 + b * 11 + j * 3 + 1) & 0x0F) as u8;
                blocks[off + 2 + j] = lo | (hi << 4);
            }
        }
    }
    blocks
}

fn make_iq4_xs_blocks(rows: usize, cols: usize) -> Vec<u8> {
    let bpr = cols / 256;
    let mut blocks = vec![0u8; rows * bpr * 136];
    let scales_d: [u16; 4] = [0x2400, 0xA400, 0x2000, 0xA000]; // 2^-6, -2^-6, 2^-7, -2^-7
    for r in 0..rows {
        for b in 0..bpr {
            let off = (r * bpr + b) * 136;
            let d_bits = scales_d[(r + b) % scales_d.len()];
            blocks[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
            let scales_h = ((r * 0x1357 + b * 0x2468 + 0x5A3C) as u16).to_le_bytes();
            blocks[off + 2..off + 4].copy_from_slice(&scales_h);
            for i in 0..4 {
                blocks[off + 4 + i] = ((r * 31 + b * 17 + i * 43 + 5) & 0xFF) as u8;
            }
            for i in 0..128 {
                let lo = ((r * 3 + b * 5 + i) & 0x0F) as u8;
                let hi = ((r * 7 + b * 11 + i * 5 + 2) & 0x0F) as u8;
                blocks[off + 8 + i] = lo | (hi << 4);
            }
        }
    }
    blocks
}

fn fp64_q5_k_gemv_reference(blocks: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let bpr = cols / 256;
    let mut out = vec![0.0f32; rows];
    for (r, out_val) in out.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for b in 0..bpr {
            let blk = &blocks[(r * bpr + b) * 176..(r * bpr + b + 1) * 176];
            let d = fp16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = fp16_bits_to_f64(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qh = &blk[16..48];
            let qs = &blk[48..176];
            let xb = &x[b * 256..(b + 1) * 256];

            for group in 0..4usize {
                let is = group * 2;
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let d1 = d * f64::from(sc1);
                let min1 = dmin * f64::from(m1);
                let d2 = d * f64::from(sc2);
                let min2 = dmin * f64::from(m2);
                let u1 = 1u8 << (group * 2);
                let u2 = 2u8 << (group * 2);
                let ql = &qs[group * 32..(group + 1) * 32];
                for l in 0..32 {
                    let v0 = i32::from(ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                    let v1 = i32::from(ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                    acc += (d1 * f64::from(v0) - min1) * f64::from(xb[group * 64 + l]);
                    acc += (d2 * f64::from(v1) - min2) * f64::from(xb[group * 64 + 32 + l]);
                }
            }
        }
        *out_val = acc as f32;
    }
    out
}

fn fp64_iq4_nl_gemv_reference(blocks: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let bpr = cols / 32;
    let mut out = vec![0.0f32; rows];
    for (r, out_val) in out.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for b in 0..bpr {
            let blk = &blocks[(r * bpr + b) * 18..(r * bpr + b + 1) * 18];
            let d = fp16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = &blk[2..18];
            let xb = &x[b * 32..(b + 1) * 32];
            let mut block_dot = 0.0f64;
            for j in 0..16 {
                let v0 = KVALUES_IQ4NL_REF[usize::from(qs[j] & 0x0F)];
                let v1 = KVALUES_IQ4NL_REF[usize::from(qs[j] >> 4)];
                block_dot +=
                    f64::from(v0) * f64::from(xb[j]) + f64::from(v1) * f64::from(xb[j + 16]);
            }
            acc += d * block_dot;
        }
        *out_val = acc as f32;
    }
    out
}

fn fp64_iq4_xs_gemv_reference(blocks: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let bpr = cols / 256;
    let mut out = vec![0.0f32; rows];
    for (r, out_val) in out.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for b in 0..bpr {
            let blk = &blocks[(r * bpr + b) * 136..(r * bpr + b + 1) * 136];
            let d = fp16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            let scales_l = &blk[4..8];
            let qs = &blk[8..136];
            let xb = &x[b * 256..(b + 1) * 256];
            for ib in 0..8usize {
                let ls_lo = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
                let ls_hi = ((scales_h >> (2 * ib)) & 3) << 4;
                let ls = i32::from(ls_lo) | i32::from(ls_hi);
                let dl = d * f64::from(ls - 32);
                let q = &qs[ib * 16..(ib + 1) * 16];
                let xib = &xb[ib * 32..(ib + 1) * 32];
                let mut sub_dot = 0.0f64;
                for j in 0..16 {
                    let v0 = KVALUES_IQ4NL_REF[usize::from(q[j] & 0x0F)];
                    let v1 = KVALUES_IQ4NL_REF[usize::from(q[j] >> 4)];
                    sub_dot +=
                        f64::from(v0) * f64::from(xib[j]) + f64::from(v1) * f64::from(xib[j + 16]);
                }
                acc += dl * sub_dot;
            }
        }
        *out_val = acc as f32;
    }
    out
}

fn fp64_q6_k_dequant_row_reference(blocks: &[u8], row_idx: usize, cols: usize) -> Vec<f32> {
    let bpr = cols / 256;
    let mut out = vec![0.0f32; cols];
    let row_start = row_idx * bpr * 210;
    for b in 0..bpr {
        let blk = &blocks[row_start + b * 210..row_start + (b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = fp16_bits_to_f64(u16::from_le_bytes([blk[208], blk[209]]));
        for n in (0..256).step_by(128) {
            let q_low = &ql[n / 2..];
            let q_high = &qh[n / 4..];
            let sc_n = &sc[n / 16..];
            let base = b * 256 + n;
            for l in 0..32 {
                let is = l / 16;
                let q1 = i32::from((q_low[l] & 0x0F) | ((q_high[l] & 3) << 4)) - 32;
                let q2 = i32::from((q_low[l + 32] & 0x0F) | (((q_high[l] >> 2) & 3) << 4)) - 32;
                let q3 = i32::from((q_low[l] >> 4) | (((q_high[l] >> 4) & 3) << 4)) - 32;
                let q4 = i32::from((q_low[l + 32] >> 4) | (((q_high[l] >> 6) & 3) << 4)) - 32;
                let s1 = i8::from_ne_bytes([sc_n[is]]);
                let s2 = i8::from_ne_bytes([sc_n[is + 2]]);
                let s3 = i8::from_ne_bytes([sc_n[is + 4]]);
                let s4 = i8::from_ne_bytes([sc_n[is + 6]]);
                out[base + l] = (d * f64::from(s1) * f64::from(q1)) as f32;
                out[base + l + 32] = (d * f64::from(s2) * f64::from(q2)) as f32;
                out[base + l + 64] = (d * f64::from(s3) * f64::from(q3)) as f32;
                out[base + l + 96] = (d * f64::from(s4) * f64::from(q4)) as f32;
            }
        }
    }
    out
}

#[test]
fn gemv_ggml_bytes_q5_k_iq4_nl_iq4_xs_match_fp64_reference() {
    let rows = 8;
    let cols = 512;
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.043 - 0.8).sin() * 0.75)
        .collect();

    // Q5_K (ggml_type = 13)
    {
        let blocks = make_q5_k_blocks(rows, cols);
        let expected = fp64_q5_k_gemv_reference(&blocks, &x, rows, cols);
        let mut actual = vec![0.0f32; rows];
        gemv_ggml_bytes(13, &blocks, &x, &mut actual, rows, cols).unwrap();
        let err = max_abs_err(&expected, &actual).unwrap();
        assert!(err < 1e-4, "Q5_K gemv max_abs_err={err} >= 1e-4");
    }

    // IQ4_NL (ggml_type = 20)
    {
        let blocks = make_iq4_nl_blocks(rows, cols);
        let expected = fp64_iq4_nl_gemv_reference(&blocks, &x, rows, cols);
        let mut actual = vec![0.0f32; rows];
        gemv_ggml_bytes(20, &blocks, &x, &mut actual, rows, cols).unwrap();
        let err = max_abs_err(&expected, &actual).unwrap();
        assert!(err < 1e-4, "IQ4_NL gemv max_abs_err={err} >= 1e-4");
    }

    // IQ4_XS (ggml_type = 23)
    {
        let blocks = make_iq4_xs_blocks(rows, cols);
        let expected = fp64_iq4_xs_gemv_reference(&blocks, &x, rows, cols);
        let mut actual = vec![0.0f32; rows];
        gemv_ggml_bytes(23, &blocks, &x, &mut actual, rows, cols).unwrap();
        let err = max_abs_err(&expected, &actual).unwrap();
        assert!(err < 1e-4, "IQ4_XS gemv max_abs_err={err} >= 1e-4");
    }
}

#[test]
fn dequant_ggml_row_q6_k_matches_fp64_reference() {
    let rows = 4;
    let cols = 512;
    let q6k_blocks = make_q6_k_blocks(rows, cols);
    let mut out = vec![0.0f32; cols];
    for r in 0..rows {
        dequant_ggml_row(14, &q6k_blocks, r, cols, &mut out).unwrap();
        let expected = fp64_q6_k_dequant_row_reference(&q6k_blocks, r, cols);
        let err = max_abs_err(&expected, &out).unwrap();
        assert!(err < 1e-5, "Q6_K dequant row {r} err={err} >= 1e-5");
    }
}

#[test]
fn gemm_ggml_bytes_f32_and_q4_k_and_cuda_q4_k_match_fp64_reference() {
    assert!(
        has_cuda_kernels(),
        "expected has_cuda_kernels() == true on this host"
    );

    let batch_k = 6usize;
    let rows = 16usize;
    let cols = 512usize;

    let x: Vec<f32> = (0..batch_k * cols)
        .map(|i| ((i as f32) * 0.031 - 1.1).sin() * 0.8)
        .collect();

    // 1. F32 batched GEMM (ggml_type = 0)
    {
        let mut weights_f32 = Vec::with_capacity(rows * cols);
        let mut weight_bytes = Vec::with_capacity(rows * cols * 4);
        for i in 0..rows * cols {
            let w = ((i as f32) * 0.019 + 0.4).cos() * 1.1;
            weights_f32.push(w);
            weight_bytes.extend_from_slice(&w.to_le_bytes());
        }

        let mut expected = Vec::with_capacity(batch_k * rows);
        for k in 0..batch_k {
            expected.extend(fp64_gemv_reference(
                &weights_f32,
                &x[k * cols..(k + 1) * cols],
                rows,
                cols,
            ));
        }

        let mut actual = vec![0.0f32; batch_k * rows];
        gemm_ggml_bytes(0, &weight_bytes, &x, &mut actual, rows, cols, batch_k).unwrap();
        let err = max_abs_err(&expected, &actual).unwrap();
        assert!(err < 1e-4, "F32 gemm max_abs_err={err} >= 1e-4");
    }

    // 2. Q4_K batched CPU GEMM (ggml_type = 12) + native RTX 4090 CUDA Q4_K batched GEMM
    {
        let blocks = make_q4_k_blocks(rows, cols);
        let mut expected = Vec::with_capacity(batch_k * rows);
        for k in 0..batch_k {
            expected.extend(fp64_q4_k_gemv_reference(
                &blocks,
                &x[k * cols..(k + 1) * cols],
                rows,
                cols,
            ));
        }

        let mut cpu_actual = vec![0.0f32; batch_k * rows];
        gemm_ggml_bytes(12, &blocks, &x, &mut cpu_actual, rows, cols, batch_k).unwrap();
        let cpu_err = max_abs_err(&expected, &cpu_actual).unwrap();

        let mut cuda_actual = vec![0.0f32; batch_k * rows];
        cuda_dequant_q4_k_gemm(&blocks, &x, &mut cuda_actual, rows, cols, batch_k).unwrap();
        let cuda_err = max_abs_err(&expected, &cuda_actual).unwrap();
        let cuda_cos = cosine_similarity(&expected, &cuda_actual).unwrap();
        println!(
            "q4_k_gemm parity (batch_k={batch_k}, rows={rows}, cols={cols}): cpu_max_abs_err={cpu_err:.6e}, cuda_max_abs_err={cuda_err:.6e}, cuda_cos_sim={cuda_cos:.8}"
        );
        assert!(
            cpu_err < 1e-4,
            "CPU Q4_K gemm max_abs_err={cpu_err} >= 1e-4"
        );
        assert!(
            cuda_err < 1e-3,
            "CUDA Q4_K gemm max_abs_err={cuda_err} >= 1e-3"
        );
        assert!(
            cuda_cos > 0.999_99,
            "CUDA Q4_K gemm cosine_sim={cuda_cos} <= 0.99999"
        );
    }
}
