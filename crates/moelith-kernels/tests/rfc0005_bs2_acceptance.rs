//! Independent acceptance tests for RFC-0005 `BS2+2` bit-sliced quantization (`AGENTS.md` §3 & §4).
//!
//! Reference oracles are implemented independently in FP64 without calling
//! `moelith_kernels::fp16_bits_to_f32` or `moelith_kernels::reference_*`.

use moelith_kernels::{
    cosine_similarity, cpu_bs2_base_gemv, cpu_bs2_fused_gemv, cpu_gemv_f32, cuda_bs2_fused_gemv,
    has_cuda_kernels, max_abs_err, quantize_f32_to_bs2_pair, should_fetch_bs2_delta,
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

fn fp64_bs2_fused_gemv_reference(
    base_blocks: &[u8],
    delta_blocks: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let bpr = cols / 32;
    let mut out = vec![0.0f32; rows];
    for (r, out_val) in out.iter_mut().enumerate().take(rows) {
        let mut acc = 0.0f64;
        for b in 0..bpr {
            let boff = (r * bpr + b) * 10;
            let doff = (r * bpr + b) * 8;
            let s_bits = u16::from_le_bytes([base_blocks[boff], base_blocks[boff + 1]]);
            let scale = fp16_bits_to_f64(s_bits);
            let mut bdot = 0.0f64;
            for j in 0..8 {
                let bb = base_blocks[boff + 2 + j];
                let db = delta_blocks[doff + j];
                for sub in 0..4 {
                    let c_base = i32::from((bb >> (2 * sub)) & 3);
                    let c_delta = i32::from((db >> (2 * sub)) & 3);
                    let w = f64::from(c_base * 4 + c_delta) - 7.5;
                    bdot += w * f64::from(x[b * 32 + j * 4 + sub]);
                }
            }
            acc += scale * bdot;
        }
        *out_val = acc as f32;
    }
    out
}

fn fp64_bs2_base_gemv_reference(
    base_blocks: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let bpr = cols / 32;
    let mut out = vec![0.0f32; rows];
    for (r, out_val) in out.iter_mut().enumerate().take(rows) {
        let mut acc = 0.0f64;
        for b in 0..bpr {
            let boff = (r * bpr + b) * 10;
            let s_bits = u16::from_le_bytes([base_blocks[boff], base_blocks[boff + 1]]);
            let scale = fp16_bits_to_f64(s_bits);
            let mut bdot = 0.0f64;
            for j in 0..8 {
                let bb = base_blocks[boff + 2 + j];
                for sub in 0..4 {
                    let c_base = i32::from((bb >> (2 * sub)) & 3);
                    let w = 4.0 * f64::from(c_base) - 6.0;
                    bdot += w * f64::from(x[b * 32 + j * 4 + sub]);
                }
            }
            acc += scale * bdot;
        }
        *out_val = acc as f32;
    }
    out
}

fn deterministic_weights(rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| {
            let t = i as f32;
            (t * 0.037 + 0.15).sin() * 1.4 + (t * 0.013 - 0.7).cos() * 0.55
        })
        .collect()
}

fn deterministic_input(cols: usize) -> Vec<f32> {
    (0..cols)
        .map(|i| {
            let t = i as f32;
            (t * 0.029 - 1.1).sin() * 0.9 + (t * 0.011).cos() * 0.35
        })
        .collect()
}

#[test]
fn bs2_pair_footprint_and_nvme_reduction() {
    let rows = 32usize;
    let cols = 512usize;
    let weights = deterministic_weights(rows, cols);
    let (base, delta) = quantize_f32_to_bs2_pair(&weights, rows, cols).unwrap();

    assert_eq!(base.len(), 32 * (512 / 32) * 10);
    assert_eq!(delta.len(), 32 * (512 / 32) * 8);

    let reduction_pct = 100.0 * (delta.len() as f64) / ((base.len() + delta.len()) as f64);
    assert!(
        (reduction_pct - 44.444_444_444_444_44).abs() < 1e-6,
        "expected 44.44% NVMe byte reduction when delta is skipped, got {reduction_pct:.4}%"
    );
}

#[test]
fn bs2_fused_gemv_cpu_and_rtx4090_cuda_match_fp64_reference() {
    let rows = 32usize;
    let cols = 512usize;
    let weights = deterministic_weights(rows, cols);
    let x = deterministic_input(cols);
    let (base, delta) = quantize_f32_to_bs2_pair(&weights, rows, cols).unwrap();

    let ref_fused = fp64_bs2_fused_gemv_reference(&base, &delta, &x, rows, cols);

    let mut cpu_out = vec![0.0f32; rows];
    cpu_bs2_fused_gemv(&base, &delta, &x, &mut cpu_out, rows, cols).unwrap();

    let cpu_err = max_abs_err(&ref_fused, &cpu_out).unwrap();
    let cpu_cos = cosine_similarity(&ref_fused, &cpu_out).unwrap();
    assert!(
        cpu_err < 1e-4,
        "CPU BS2+2 fused max_abs_err={cpu_err:.3e} >= 1e-4"
    );
    assert!(
        cpu_cos > 0.999_999,
        "CPU BS2+2 fused cosine_similarity={cpu_cos:.9} <= 0.999999"
    );

    assert!(
        has_cuda_kernels(),
        "expected has_cuda_kernels() == true for RTX 4090 verification"
    );
    let mut gpu_out = vec![0.0f32; rows];
    cuda_bs2_fused_gemv(&base, &delta, &x, &mut gpu_out, rows, cols).unwrap();

    let gpu_err = max_abs_err(&ref_fused, &gpu_out).unwrap();
    let gpu_cos = cosine_similarity(&ref_fused, &gpu_out).unwrap();
    eprintln!(
        "BS2+2 fused parity: cpu_max_abs_err={cpu_err:.3e}, cpu_cos={cpu_cos:.9}, \
         cuda_max_abs_err={gpu_err:.3e}, cuda_cos={gpu_cos:.9}"
    );
    assert!(
        gpu_err < 1e-4,
        "CUDA BS2+2 fused max_abs_err={gpu_err:.3e} >= 1e-4"
    );
    assert!(
        gpu_cos > 0.999_999,
        "CUDA BS2+2 fused cosine_similarity={gpu_cos:.9} <= 0.999999"
    );
}

#[test]
fn bs2_fused_gemv_mse_strictly_better_than_base_only() {
    let rows = 32usize;
    let cols = 512usize;
    let weights = deterministic_weights(rows, cols);
    let x = deterministic_input(cols);
    let (base, delta) = quantize_f32_to_bs2_pair(&weights, rows, cols).unwrap();

    let mut true_f32 = vec![0.0f32; rows];
    cpu_gemv_f32(&weights, &x, &mut true_f32, rows, cols).unwrap();

    let mut base_out = vec![0.0f32; rows];
    cpu_bs2_base_gemv(&base, &x, &mut base_out, rows, cols).unwrap();

    let ref_base = fp64_bs2_base_gemv_reference(&base, &x, rows, cols);
    let base_ref_err = max_abs_err(&ref_base, &base_out).unwrap();
    assert!(
        base_ref_err < 1e-4,
        "CPU BS2_BASE max_abs_err={base_ref_err:.3e} >= 1e-4"
    );

    let mut fused_out = vec![0.0f32; rows];
    cpu_bs2_fused_gemv(&base, &delta, &x, &mut fused_out, rows, cols).unwrap();

    let mse_base: f64 = true_f32
        .iter()
        .zip(&base_out)
        .map(|(&t, &b)| {
            let d = f64::from(t) - f64::from(b);
            d * d
        })
        .sum::<f64>()
        / (rows as f64);

    let mse_fused: f64 = true_f32
        .iter()
        .zip(&fused_out)
        .map(|(&t, &f)| {
            let d = f64::from(t) - f64::from(f);
            d * d
        })
        .sum::<f64>()
        / (rows as f64);

    let improvement = mse_base / mse_fused;
    eprintln!(
        "BS2+2 MSE vs FP32: mse_base={mse_base:.6}, mse_fused={mse_fused:.6}, improvement={improvement:.2}x"
    );
    assert!(
        mse_fused < mse_base,
        "expected mse_fused ({mse_fused:.6}) < mse_base ({mse_base:.6})"
    );
    assert!(
        improvement >= 3.0,
        "expected >= 3.0x MSE improvement from BS2+2 fused over BS2_BASE, got {improvement:.2}x"
    );
}

#[test]
fn bs2_entropy_gate_skips_peaked_and_fetches_uniform() {
    let peaked = [0.98f32, 0.01, 0.01];
    let uniform = [0.125f32; 8];

    assert!(
        !should_fetch_bs2_delta(&peaked, 0.5),
        "peaked low-entropy distribution should skip BS2_DELTA"
    );
    assert!(
        should_fetch_bs2_delta(&uniform, 0.5),
        "uniform high-entropy distribution should fetch BS2_DELTA"
    );
}
