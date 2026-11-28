//! Standalone RTX 4090 numerical parity & error-handling acceptance tests for every
//! Phase 6 (`v0.6.0`) GPU-resident `*_dev` kernel in `moelith_kernels::cuda_dev` (`AGENTS.md` §3 & §4).
//!
//! All reference oracles are implemented independently in FP64.

use moelith_core::MoelithError;
use moelith_kernels::cuda_dev::{
    CudaDeviceBuf, CudaStreamHandle, cuda_argmax_f32_dev, cuda_axpy_f32_dev, cuda_gemv_ggml_dev,
    cuda_gqa_attention_f32_dev, cuda_head_rms_norm_f32_dev, cuda_rms_norm_f32_dev,
    cuda_rope_neox_f32_dev, cuda_silu_mul_f32_dev, cuda_stream_sync,
};
use moelith_kernels::{has_cuda_kernels, max_abs_err};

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

fn fp64_rms_norm_ref(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (x.len() as f64);
    let inv_rms = 1.0 / (mean_sq + f64::from(eps)).sqrt();
    x.iter()
        .zip(w)
        .map(|(&xi, &wi)| (f64::from(xi) * inv_rms * f64::from(wi)) as f32)
        .collect()
}

fn fp64_head_rms_norm_ref(
    buf: &[f32],
    w: &[f32],
    eps: f32,
    n_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(buf.len());
    for h in 0..n_heads {
        let head = &buf[h * head_dim..(h + 1) * head_dim];
        out.extend(fp64_rms_norm_ref(head, w, eps));
    }
    out
}

fn fp64_rope_neox_ref(
    buf: &[f32],
    cos_row: &[f32],
    sin_row: &[f32],
    n_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut out = buf.to_vec();
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let x0 = f64::from(buf[base + i]);
            let x1 = f64::from(buf[base + i + half]);
            let c = f64::from(cos_row[i]);
            let s = f64::from(sin_row[i]);
            out[base + i] = (x0 * c - x1 * s) as f32;
            out[base + i + half] = (x0 * s + x1 * c) as f32;
        }
    }
    out
}

fn fp64_silu_mul_ref(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
            let fg = f64::from(g);
            let sig = 1.0 / (1.0 + (-fg).exp());
            (fg * sig * f64::from(u)) as f32
        })
        .collect()
}

fn fp64_axpy_ref(y: &[f32], x: &[f32], alpha: f32) -> Vec<f32> {
    y.iter()
        .zip(x)
        .map(|(&yi, &xi)| (f64::from(yi) + f64::from(alpha) * f64::from(xi)) as f32)
        .collect()
}

fn fp64_gemv_f32_ref(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..rows)
        .map(|r| {
            let row = &w[r * cols..(r + 1) * cols];
            let acc: f64 = row
                .iter()
                .zip(x)
                .map(|(&wi, &xi)| f64::from(wi) * f64::from(xi))
                .sum();
            acc as f32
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
    let d_choices: [u16; 4] = [0x3400, 0x3000, 0x2C00, 0xB000];
    let dmin_choices: [u16; 4] = [0x3000, 0x2C00, 0x2800, 0x3400];
    for r in 0..rows {
        for b in 0..bpr {
            let off = (r * bpr + b) * 144;
            let d_bits = d_choices[(r + b) % d_choices.len()];
            let dmin_bits = dmin_choices[(r * 3 + b) % dmin_choices.len()];
            buf[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
            buf[off + 2..off + 4].copy_from_slice(&dmin_bits.to_le_bytes());
            for s in 0..12 {
                buf[off + 4 + s] = ((r * 19 + b * 7 + s * 13 + 5) & 0xFF) as u8;
            }
            for q in 0..128 {
                buf[off + 16 + q] = ((r * 23 + b * 11 + q * 5) & 0xFF) as u8;
            }
        }
    }
    buf
}

fn fp64_q4_k_gemv_ref(blocks: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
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

fn make_q6_k_blocks(rows: usize, cols: usize) -> Vec<u8> {
    let bpr = cols / 256;
    let mut buf = vec![0u8; rows * bpr * 210];
    let d_choices: [u16; 4] = [0x2C00, 0x2800, 0xAC00, 0x2E00];
    for r in 0..rows {
        for b in 0..bpr {
            let off = (r * bpr + b) * 210;
            for i in 0..128 {
                buf[off + i] = ((r * 31 + b * 17 + i * 7) & 0xFF) as u8;
            }
            for i in 0..64 {
                buf[off + 128 + i] = ((r * 13 + b * 29 + i * 11) & 0xFF) as u8;
            }
            for i in 0..16 {
                let raw = ((r * 7 + b * 5 + i * 13) % 41) as i8 - 20;
                buf[off + 192 + i] = raw.to_ne_bytes()[0];
            }
            let d_bits = d_choices[(r + b) % d_choices.len()];
            buf[off + 208..off + 210].copy_from_slice(&d_bits.to_le_bytes());
        }
    }
    buf
}

fn fp64_q6_k_gemv_ref(blocks: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let bpr = cols / 256;
    let mut out = vec![0.0f32; rows];
    for (r, out_val) in out.iter_mut().enumerate() {
        let row_bytes = &blocks[r * bpr * 210..(r + 1) * bpr * 210];
        let mut acc = 0.0f64;
        for b in 0..bpr {
            let blk = &row_bytes[b * 210..(b + 1) * 210];
            let ql = &blk[0..128];
            let qh = &blk[128..192];
            let sc = &blk[192..208];
            let d = fp16_bits_to_f64(u16::from_le_bytes([blk[208], blk[209]]));
            let xb = &x[b * 256..(b + 1) * 256];
            for n in (0..256).step_by(128) {
                let ql_n = &ql[n / 2..];
                let high_bits = &qh[n / 4..];
                let sc_n = &sc[n / 16..];
                let xn = &xb[n..];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = i32::from((ql_n[l] & 0x0F) | ((high_bits[l] & 3) << 4)) - 32;
                    let q2 =
                        i32::from((ql_n[l + 32] & 0x0F) | (((high_bits[l] >> 2) & 3) << 4)) - 32;
                    let q3 = i32::from((ql_n[l] >> 4) | (((high_bits[l] >> 4) & 3) << 4)) - 32;
                    let q4 = i32::from((ql_n[l + 32] >> 4) | (((high_bits[l] >> 6) & 3) << 4)) - 32;
                    acc += d * f64::from(sc_n[is].cast_signed()) * f64::from(q1) * f64::from(xn[l]);
                    acc += d
                        * f64::from(sc_n[is + 2].cast_signed())
                        * f64::from(q2)
                        * f64::from(xn[l + 32]);
                    acc += d
                        * f64::from(sc_n[is + 4].cast_signed())
                        * f64::from(q3)
                        * f64::from(xn[l + 64]);
                    acc += d
                        * f64::from(sc_n[is + 6].cast_signed())
                        * f64::from(q4)
                        * f64::from(xn[l + 96]);
                }
            }
        }
        *out_val = acc as f32;
    }
    out
}

fn fp64_gqa_ref(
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
            max_score = max_score.max(sc);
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

#[test]
fn cuda_dev_rms_norm_and_head_rms_norm_parity() {
    if !has_cuda_kernels() {
        return;
    }
    let st = CudaStreamHandle::default_stream();
    let eps = 1e-6f32;

    let n = 384;
    let x: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.13 - 1.7).sin() * 2.3)
        .collect();
    let w: Vec<f32> = (0..n)
        .map(|i| 0.8 + 0.3 * ((i as f32) * 0.07).cos())
        .collect();
    let expected = fp64_rms_norm_ref(&x, &w, eps);

    let mut d_x = CudaDeviceBuf::alloc(n).expect("alloc d_x");
    let mut d_w = CudaDeviceBuf::alloc(n).expect("alloc d_w");
    let mut d_out = CudaDeviceBuf::alloc(n).expect("alloc d_out");
    d_x.copy_from_host(&x, st).expect("h2d x");
    d_w.copy_from_host(&w, st).expect("h2d w");

    // SAFETY: `d_w` holds `n` f32 weights on device.
    unsafe { cuda_rms_norm_f32_dev(&d_x, d_w.as_ptr(), eps, &mut d_out, n, st) }
        .expect("cuda_rms_norm_f32_dev");
    let mut actual = vec![0.0f32; n];
    d_out.copy_to_host(&mut actual, st).expect("d2h out");
    let err = max_abs_err(&expected, &actual).expect("max_abs_err");
    assert!(
        err < 1e-4,
        "cuda_rms_norm_f32_dev max_abs_err={err} >= 1e-4"
    );

    let n_heads = 8;
    let head_dim = 64;
    let h_buf: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| ((i as f32) * 0.19 - 0.5).cos() * 1.9)
        .collect();
    let h_w: Vec<f32> = (0..head_dim)
        .map(|i| 1.0 + 0.25 * ((i as f32) * 0.11).sin())
        .collect();
    let expected_h = fp64_head_rms_norm_ref(&h_buf, &h_w, eps, n_heads, head_dim);

    let mut d_hbuf = CudaDeviceBuf::alloc(h_buf.len()).expect("alloc d_hbuf");
    let mut d_head_weight = CudaDeviceBuf::alloc(head_dim).expect("alloc d_head_weight");
    d_hbuf.copy_from_host(&h_buf, st).expect("h2d hbuf");
    d_head_weight.copy_from_host(&h_w, st).expect("h2d hw");

    // SAFETY: `d_head_weight` holds `head_dim` f32 weights on device.
    unsafe {
        cuda_head_rms_norm_f32_dev(
            &mut d_hbuf,
            d_head_weight.as_ptr(),
            eps,
            n_heads,
            head_dim,
            st,
        )
    }
    .expect("cuda_head_rms_norm_f32_dev");
    let mut actual_h = vec![0.0f32; h_buf.len()];
    d_hbuf.copy_to_host(&mut actual_h, st).expect("d2h hbuf");
    let h_err = max_abs_err(&expected_h, &actual_h).expect("max_abs_err");
    assert!(
        h_err < 1e-4,
        "cuda_head_rms_norm_f32_dev max_abs_err={h_err} >= 1e-4"
    );
}

#[test]
fn cuda_dev_rope_neox_parity() {
    if !has_cuda_kernels() {
        return;
    }
    let st = CudaStreamHandle::default_stream();
    let n_heads = 8;
    let head_dim = 64;
    let half = head_dim / 2;
    let max_seq = 16;
    let pos = 13;
    let mut cos_table = vec![0.0f32; max_seq * half];
    let mut sin_table = vec![0.0f32; max_seq * half];
    for p in 0..max_seq {
        for i in 0..half {
            let freq = 10_000.0f64.powf(-(2.0 * (i as f64)) / (head_dim as f64));
            let angle = (p as f64) * freq;
            cos_table[p * half + i] = angle.cos() as f32;
            sin_table[p * half + i] = angle.sin() as f32;
        }
    }
    let rope_in: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| ((i as f32) * 0.21 - 1.1).sin() * 3.0)
        .collect();
    let expected = fp64_rope_neox_ref(
        &rope_in,
        &cos_table[pos * half..(pos + 1) * half],
        &sin_table[pos * half..(pos + 1) * half],
        n_heads,
        head_dim,
    );

    let mut d_rope = CudaDeviceBuf::alloc(rope_in.len()).expect("alloc d_rope");
    let mut d_cos = CudaDeviceBuf::alloc(cos_table.len()).expect("alloc d_cos");
    let mut d_sin = CudaDeviceBuf::alloc(sin_table.len()).expect("alloc d_sin");
    d_rope.copy_from_host(&rope_in, st).expect("h2d rope");
    d_cos.copy_from_host(&cos_table, st).expect("h2d cos");
    d_sin.copy_from_host(&sin_table, st).expect("h2d sin");

    cuda_rope_neox_f32_dev(&mut d_rope, &d_cos, &d_sin, pos, n_heads, head_dim, st)
        .expect("cuda_rope_neox_f32_dev");
    let mut actual = vec![0.0f32; rope_in.len()];
    d_rope.copy_to_host(&mut actual, st).expect("d2h rope");
    let err = max_abs_err(&expected, &actual).expect("max_abs_err");
    assert!(
        err < 1e-4,
        "cuda_rope_neox_f32_dev max_abs_err={err} >= 1e-4"
    );
}

#[test]
fn cuda_dev_silu_mul_and_axpy_parity() {
    if !has_cuda_kernels() {
        return;
    }
    let st = CudaStreamHandle::default_stream();

    let n_silu = 768;
    let gate: Vec<f32> = (0..n_silu)
        .map(|i| ((i as f32) * 0.05).sin() * 4.0)
        .collect();
    let up: Vec<f32> = (0..n_silu)
        .map(|i| ((i as f32) * 0.09 - 0.8).cos() * 2.2)
        .collect();
    let expected_silu = fp64_silu_mul_ref(&gate, &up);

    let mut d_gate = CudaDeviceBuf::alloc(n_silu).expect("alloc d_gate");
    let mut d_up = CudaDeviceBuf::alloc(n_silu).expect("alloc d_up");
    let mut d_silu_out = CudaDeviceBuf::alloc(n_silu).expect("alloc d_silu_out");
    d_gate.copy_from_host(&gate, st).expect("h2d gate");
    d_up.copy_from_host(&up, st).expect("h2d up");

    cuda_silu_mul_f32_dev(&d_gate, &d_up, &mut d_silu_out, n_silu, st)
        .expect("cuda_silu_mul_f32_dev");
    let mut actual_silu = vec![0.0f32; n_silu];
    d_silu_out
        .copy_to_host(&mut actual_silu, st)
        .expect("d2h silu");
    let silu_err = max_abs_err(&expected_silu, &actual_silu).expect("max_abs_err");
    assert!(
        silu_err < 1e-4,
        "cuda_silu_mul_f32_dev max_abs_err={silu_err} >= 1e-4"
    );

    let n_axpy = 513;
    let y0: Vec<f32> = (0..n_axpy)
        .map(|i| ((i as f32) * 0.14).cos() * 1.5)
        .collect();
    let x0: Vec<f32> = (0..n_axpy)
        .map(|i| ((i as f32) * 0.27).sin() * 2.5)
        .collect();
    let alpha = -0.375f32;
    let expected_axpy = fp64_axpy_ref(&y0, &x0, alpha);

    let mut d_y = CudaDeviceBuf::alloc(n_axpy).expect("alloc d_y");
    let mut d_x = CudaDeviceBuf::alloc(n_axpy).expect("alloc d_x");
    d_y.copy_from_host(&y0, st).expect("h2d y0");
    d_x.copy_from_host(&x0, st).expect("h2d x0");

    cuda_axpy_f32_dev(&mut d_y, &d_x, alpha, n_axpy, st).expect("cuda_axpy_f32_dev");
    let mut actual_axpy = vec![0.0f32; n_axpy];
    d_y.copy_to_host(&mut actual_axpy, st).expect("d2h y");
    let axpy_err = max_abs_err(&expected_axpy, &actual_axpy).expect("max_abs_err");
    assert!(
        axpy_err < 1e-4,
        "cuda_axpy_f32_dev max_abs_err={axpy_err} >= 1e-4"
    );
}

#[test]
fn cuda_dev_gemv_f32_parity() {
    if !has_cuda_kernels() {
        return;
    }
    let st = CudaStreamHandle::default_stream();
    let rows = 67;
    let cols = 259;
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.031 - 0.5).sin() * 0.45)
        .collect();
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.077 + 0.2).cos() * 1.1)
        .collect();
    let expected = fp64_gemv_f32_ref(&w, &x, rows, cols);

    let mut d_w = CudaDeviceBuf::alloc(w.len()).expect("alloc d_w");
    let mut d_x = CudaDeviceBuf::alloc(cols).expect("alloc d_x");
    let mut d_out = CudaDeviceBuf::alloc(rows).expect("alloc d_out");
    d_w.copy_from_host(&w, st).expect("h2d w");
    d_x.copy_from_host(&x, st).expect("h2d x");

    // SAFETY: `d_w` holds `rows * cols` f32 elements.
    unsafe { cuda_gemv_ggml_dev(0, d_w.as_ptr().cast(), &d_x, &mut d_out, rows, cols, st) }
        .expect("cuda_gemv_ggml_dev(F32)");
    let mut actual = vec![0.0f32; rows];
    d_out.copy_to_host(&mut actual, st).expect("d2h f32");
    let err = max_abs_err(&expected, &actual).expect("max_abs_err");
    assert!(err < 1e-4, "gemv_f32_dev max_abs_err={err} >= 1e-4");
}

#[test]
fn cuda_dev_gemv_q4_k_and_q6_k_parity() {
    if !has_cuda_kernels() {
        return;
    }
    let st = CudaStreamHandle::default_stream();
    let cols = 512;
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.043 - 0.9).sin() * 0.35)
        .collect();
    let mut d_x = CudaDeviceBuf::alloc(cols).expect("alloc d_x");
    d_x.copy_from_host(&x, st).expect("h2d x");

    // Q4_K (type 12)
    let rows_q4 = 41;
    let q4_blocks = make_q4_k_blocks(rows_q4, cols);
    let expected_q4 = fp64_q4_k_gemv_ref(&q4_blocks, &x, rows_q4, cols);
    let mut d_q4 = CudaDeviceBuf::alloc(q4_blocks.len()).expect("alloc d_q4");
    let mut d_out_q4 = CudaDeviceBuf::alloc(rows_q4).expect("alloc d_out_q4");
    d_q4.copy_from_host(&q4_blocks, st).expect("h2d q4");
    // SAFETY: `d_q4` holds `rows_q4 * (cols / 256) * 144` bytes.
    unsafe {
        cuda_gemv_ggml_dev(
            12,
            d_q4.as_ptr().cast(),
            &d_x,
            &mut d_out_q4,
            rows_q4,
            cols,
            st,
        )
    }
    .expect("cuda_gemv_ggml_dev(Q4_K)");
    let mut actual_q4 = vec![0.0f32; rows_q4];
    d_out_q4.copy_to_host(&mut actual_q4, st).expect("d2h q4");
    let err_q4 = max_abs_err(&expected_q4, &actual_q4).expect("max_abs_err");
    assert!(
        err_q4 < 1e-3,
        "dequant_q4_k_gemv_dev max_abs_err={err_q4} >= 1e-3"
    );

    // Q6_K (type 14)
    let rows_q6 = 37;
    let q6_blocks = make_q6_k_blocks(rows_q6, cols);
    let expected_q6 = fp64_q6_k_gemv_ref(&q6_blocks, &x, rows_q6, cols);
    let mut d_q6 = CudaDeviceBuf::alloc(q6_blocks.len()).expect("alloc d_q6");
    let mut d_out_q6 = CudaDeviceBuf::alloc(rows_q6).expect("alloc d_out_q6");
    d_q6.copy_from_host(&q6_blocks, st).expect("h2d q6");
    // SAFETY: `d_q6` holds `rows_q6 * (cols / 256) * 210` bytes.
    unsafe {
        cuda_gemv_ggml_dev(
            14,
            d_q6.as_ptr().cast(),
            &d_x,
            &mut d_out_q6,
            rows_q6,
            cols,
            st,
        )
    }
    .expect("cuda_gemv_ggml_dev(Q6_K)");
    let mut actual_q6 = vec![0.0f32; rows_q6];
    d_out_q6.copy_to_host(&mut actual_q6, st).expect("d2h q6");
    let err_q6 = max_abs_err(&expected_q6, &actual_q6).expect("max_abs_err");
    assert!(
        err_q6 < 1e-3,
        "dequant_q6_k_gemv_dev max_abs_err={err_q6} >= 1e-3"
    );
}

#[test]
fn cuda_dev_gqa_attention_parity() {
    if !has_cuda_kernels() {
        return;
    }
    let st = CudaStreamHandle::default_stream();
    let n_q_heads = 12;
    let n_kv_heads = 4;
    let seq_len = 9;
    let head_dim = 64;

    let q: Vec<f32> = (0..n_q_heads * head_dim)
        .map(|i| ((i as f32) * 0.17 - 0.6).cos() * 1.4)
        .collect();
    let k_cache: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| ((i as f32) * 0.13 + 0.4).sin() * 1.6)
        .collect();
    let v_cache: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| ((i as f32) * 0.09 - 1.1).cos() * 2.0)
        .collect();

    let expected = fp64_gqa_ref(
        &q, &k_cache, &v_cache, n_q_heads, n_kv_heads, seq_len, head_dim,
    );

    let mut d_q = CudaDeviceBuf::alloc(q.len()).expect("alloc d_q");
    let mut d_k = CudaDeviceBuf::alloc(k_cache.len()).expect("alloc d_k");
    let mut d_v = CudaDeviceBuf::alloc(v_cache.len()).expect("alloc d_v");
    let mut d_out = CudaDeviceBuf::alloc(q.len()).expect("alloc d_out");
    d_q.copy_from_host(&q, st).expect("h2d q");
    d_k.copy_from_host(&k_cache, st).expect("h2d k");
    d_v.copy_from_host(&v_cache, st).expect("h2d v");

    cuda_gqa_attention_f32_dev(
        &d_q, &d_k, &d_v, &mut d_out, n_q_heads, n_kv_heads, seq_len, head_dim, st,
    )
    .expect("cuda_gqa_attention_f32_dev");
    let mut actual = vec![0.0f32; q.len()];
    d_out.copy_to_host(&mut actual, st).expect("d2h gqa");
    let err = max_abs_err(&expected, &actual).expect("max_abs_err");
    assert!(
        err < 1e-4,
        "cuda_gqa_attention_f32_dev max_abs_err={err} >= 1e-4"
    );
}

#[test]
fn cuda_dev_argmax_negative_ties_and_boundaries() {
    if !has_cuda_kernels() {
        return;
    }
    let st = CudaStreamHandle::default_stream();
    let n_logits = 1025;
    let mut d_logits = CudaDeviceBuf::alloc(n_logits).expect("alloc d_logits");
    let mut d_idx = CudaDeviceBuf::alloc(1).expect("alloc d_idx");

    let mut neg_logits: Vec<f32> = (0..n_logits)
        .map(|i| -50.0 + ((i % 97) as f32) * 0.25)
        .collect();
    neg_logits[777] = -0.0005;
    d_logits.copy_from_host(&neg_logits, st).expect("h2d neg");
    assert_eq!(
        cuda_argmax_f32_dev(&d_logits, &mut d_idx, n_logits, st).expect("argmax neg"),
        777
    );

    let mut tie_logits = vec![-5.0f32; n_logits];
    tie_logits[42] = 12.5;
    tie_logits[900] = 12.5;
    d_logits.copy_from_host(&tie_logits, st).expect("h2d tie");
    assert_eq!(
        cuda_argmax_f32_dev(&d_logits, &mut d_idx, n_logits, st).expect("argmax tie"),
        42
    );

    let mut first_logits = vec![-1.0f32; n_logits];
    first_logits[0] = 0.0;
    d_logits
        .copy_from_host(&first_logits, st)
        .expect("h2d first");
    assert_eq!(
        cuda_argmax_f32_dev(&d_logits, &mut d_idx, n_logits, st).expect("argmax first"),
        0
    );

    let mut last_logits = vec![1.0f32; n_logits];
    last_logits[n_logits - 1] = 999.0;
    d_logits.copy_from_host(&last_logits, st).expect("h2d last");
    assert_eq!(
        cuda_argmax_f32_dev(&d_logits, &mut d_idx, n_logits, st).expect("argmax last") as usize,
        n_logits - 1
    );
}

#[test]
fn cuda_dev_buffer_and_argument_error_handling() {
    let st = CudaStreamHandle::default_stream();
    if !has_cuda_kernels() {
        let err =
            CudaDeviceBuf::<f32>::alloc(4).expect_err("non-CUDA build must return Unsupported");
        assert!(matches!(err, MoelithError::Unsupported(_)));
        return;
    }

    let mut zero_buf = CudaDeviceBuf::<f32>::alloc(0).expect("alloc(0) succeeds with len=0");
    assert_eq!(zero_buf.len(), 0);
    assert!(zero_buf.is_empty());
    zero_buf
        .copy_from_host(&[], st)
        .expect("empty H2D copy is ok");
    zero_buf
        .copy_to_host(&mut [], st)
        .expect("empty D2H copy is ok");
    assert!(matches!(
        zero_buf.copy_from_host(&[1.0], st),
        Err(MoelithError::InvalidArg(_))
    ));
    assert!(matches!(
        zero_buf.copy_to_host(&mut [0.0], st),
        Err(MoelithError::InvalidArg(_))
    ));

    let mut buf4 = CudaDeviceBuf::<f32>::alloc(4).expect("alloc(4)");
    let buf2 = CudaDeviceBuf::<f32>::alloc(2).expect("alloc(2)");
    assert!(matches!(
        buf4.copy_from_host(&[1.0; 5], st),
        Err(MoelithError::InvalidArg(_))
    ));
    assert!(matches!(
        buf4.copy_to_host(&mut [0.0; 5], st),
        Err(MoelithError::InvalidArg(_))
    ));
    assert!(matches!(
        buf4.copy_from_device_at(3, &buf2, 2, st),
        Err(MoelithError::InvalidArg(_))
    ));
    assert!(matches!(
        buf4.copy_from_device_at(0, &buf2, 3, st),
        Err(MoelithError::InvalidArg(_))
    ));

    let mut out4 = CudaDeviceBuf::<f32>::alloc(4).expect("alloc out4");
    let buf8 = CudaDeviceBuf::<f32>::alloc(8).expect("alloc(8)");
    let mut out8 = CudaDeviceBuf::<f32>::alloc(8).expect("alloc out8");
    let mut idx_buf = CudaDeviceBuf::<u32>::alloc(1).expect("alloc idx");
    // SAFETY: Error checks short-circuit before launching any CUDA kernel.
    unsafe {
        assert!(matches!(
            cuda_rms_norm_f32_dev(&buf4, buf4.as_ptr(), 1e-6, &mut out4, 0, st),
            Err(MoelithError::InvalidArg(_))
        ));
        assert!(matches!(
            cuda_rms_norm_f32_dev(&buf4, buf4.as_ptr(), 1e-6, &mut out4, 5, st),
            Err(MoelithError::InvalidArg(_))
        ));
        assert!(matches!(
            cuda_head_rms_norm_f32_dev(&mut out4, buf4.as_ptr(), 1e-6, 2, 3, st),
            Err(MoelithError::InvalidArg(_))
        ));
        assert!(matches!(
            cuda_gemv_ggml_dev(99, buf4.as_ptr().cast(), &buf4, &mut out4, 2, 2, st),
            Err(MoelithError::Unsupported(_))
        ));
        assert!(matches!(
            cuda_gemv_ggml_dev(0, buf4.as_ptr().cast(), &buf4, &mut out4, 0, 2, st),
            Err(MoelithError::InvalidArg(_))
        ));
    }
    assert!(matches!(
        cuda_rope_neox_f32_dev(&mut out4, &buf4, &buf4, 0, 1, 3, st),
        Err(MoelithError::InvalidArg(_))
    ));
    assert!(matches!(
        cuda_silu_mul_f32_dev(&buf4, &buf4, &mut out4, 5, st),
        Err(MoelithError::InvalidArg(_))
    ));
    assert!(matches!(
        cuda_axpy_f32_dev(&mut out4, &buf4, 1.0, 0, st),
        Err(MoelithError::InvalidArg(_))
    ));
    assert!(matches!(
        cuda_gqa_attention_f32_dev(&buf8, &buf8, &buf8, &mut out8, 5, 2, 1, 1, st),
        Err(MoelithError::InvalidArg(_))
    ));
    assert!(matches!(
        cuda_argmax_f32_dev(&buf4, &mut idx_buf, 5, st),
        Err(MoelithError::InvalidArg(_))
    ));
    assert!(matches!(
        cuda_argmax_f32_dev(&buf4, &mut CudaDeviceBuf::<u32>::alloc(0).unwrap(), 4, st),
        Err(MoelithError::InvalidArg(_))
    ));
    cuda_stream_sync(st).expect("stream sync after rejected invalid args must remain clean");
}
