//! Compute micro-kernel FFI boundary (CUDA C++/PTX, Metal MSL, CPU AVX-512/AMX/NEON)
//! and deterministic FP32 reference oracles for numerical parity testing.

use moelith_core::{MoelithError, Result};

/// Hardware compute backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelBackend {
    CpuReference,
    CpuSimd,
    Cuda,
    Metal,
}

/// Deterministic FP32 reference dot product used as ground-truth oracle for native kernels.
pub fn reference_dot_f32(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(MoelithError::InvalidArg(format!(
            "dot product length mismatch: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    let mut acc = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += f64::from(x) * f64::from(y);
    }
    Ok(acc as f32)
}

/// Deterministic FP32 reference `RMSNorm` oracle (`y_i = x_i * w_i / sqrt(mean(x^2) + eps)`).
pub fn reference_rms_norm_f32(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<()> {
    if x.len() != weight.len() || x.len() != out.len() || x.is_empty() {
        return Err(MoelithError::InvalidArg(
            "rms_norm buffers must be non-empty and equal length".into(),
        ));
    }
    let mean_sq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (x.len() as f64);
    let inv_rms = 1.0 / (mean_sq + f64::from(eps)).sqrt();
    for ((&xi, &wi), yi) in x.iter().zip(weight.iter()).zip(out.iter_mut()) {
        *yi = (f64::from(xi) * inv_rms * f64::from(wi)) as f32;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_rms_norm_matches_analytic_values() {
        let x = [3.0f32, 4.0f32];
        let w = [1.0f32, 2.0f32];
        let mut out = [0.0f32; 2];
        reference_rms_norm_f32(&x, &w, 0.0, &mut out).unwrap();
        let rms = (12.5f32).sqrt();
        assert!((out[0] - 3.0 / rms).abs() < 1e-6);
        assert!((out[1] - 8.0 / rms).abs() < 1e-6);
    }
}
