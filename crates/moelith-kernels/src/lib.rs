//! Compute micro-kernel FFI boundary (CUDA C++/PTX, Metal MSL, CPU C11 SIMD)
//! and deterministic FP32 reference oracles for numerical parity testing (`AGENTS.md` §3).

pub mod cuda_dev;

use std::borrow::Cow;
use std::sync::OnceLock;

use moelith_core::{MoelithError, Result};
use rayon::prelude::*;

/// Hardware compute backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelBackend {
    CpuReference,
    CpuSimd,
    Cuda,
    Metal,
}

unsafe extern "C" {
    fn moelith_cpu_rms_norm_f32(
        x: *const f32,
        weight: *const f32,
        eps: f32,
        out: *mut f32,
        n: usize,
    ) -> i32;
    fn moelith_cpu_silu_mul_f32(gate: *const f32, up: *const f32, out: *mut f32, n: usize) -> i32;
    fn moelith_cpu_rope_f32(
        vec: *mut f32,
        n_heads: usize,
        head_dim: usize,
        pos: u32,
        freq_base: f32,
    ) -> i32;
    fn moelith_cpu_gemv_f32(
        weights: *const f32,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;
    fn moelith_cpu_dequant_q8_0_gemv(
        blocks: *const u8,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;
    fn moelith_cpu_dequant_q4_k_gemv(
        blocks: *const u8,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;
    fn moelith_cpu_gqa_attention_f32(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        out: *mut f32,
        n_q_heads: usize,
        n_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
    ) -> i32;
    fn moelith_cpu_gemv_f16(
        weights: *const u16,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;
    fn moelith_cpu_gemv_bf16(
        weights: *const u16,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;
    fn moelith_cpu_dequant_q4_0_gemv(
        blocks: *const u8,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;
    fn moelith_cpu_dequant_q6_k_gemv(
        blocks: *const u8,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;
    fn moelith_cpu_dequant_q5_k_gemv(
        blocks: *const u8,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;
    fn moelith_cpu_dequant_iq4_nl_gemv(
        blocks: *const u8,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;
    fn moelith_cpu_dequant_iq4_xs_gemv(
        blocks: *const u8,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;
    fn moelith_cpu_dequant_iq3_s_gemv(
        blocks: *const u8,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;
    fn moelith_iq3s_grid_ptr() -> *const u32;
    fn moelith_cpu_gemm_f32(
        weights: *const f32,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
        batch_k: usize,
    ) -> i32;
    fn moelith_cpu_dequant_q4_k_gemm(
        blocks: *const u8,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
        batch_k: usize,
    ) -> i32;
    fn moelith_cpu_bs2_base_gemv(
        base_blocks: *const u8,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;
    fn moelith_cpu_bs2_fused_gemv(
        base_blocks: *const u8,
        delta_blocks: *const u8,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;
}

#[cfg(moelith_has_cuda)]
unsafe extern "C" {
    fn moelith_cuda_rms_norm_f32_host(
        x: *const f32,
        weight: *const f32,
        eps: f32,
        out: *mut f32,
        n: usize,
    ) -> i32;
    fn moelith_cuda_silu_mul_f32_host(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n: usize,
    ) -> i32;
    fn moelith_cuda_dequant_q4_k_gemv_host(
        blocks: *const u8,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;
    fn moelith_cuda_dequant_q4_k_gemm_host(
        blocks: *const u8,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
        batch_k: usize,
    ) -> i32;
    fn moelith_cuda_bs2_fused_gemv_host(
        base_blocks: *const u8,
        delta_blocks: *const u8,
        x: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;
}

/// Returns true if native CUDA kernels were compiled into this binary.
pub const fn has_cuda_kernels() -> bool {
    cfg!(moelith_has_cuda)
}

/// Converts IEEE-754 binary16 bits to `f32`.
pub fn fp16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let mut exp = u32::from((h >> 10) & 0x1F);
    let mut mant = u32::from(h & 0x03FF);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            exp = 1;
            while (mant & 0x0400) == 0 {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x03FF;
            sign | ((exp + (127 - 15)) << 23) | (mant << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Computes `max_i |a_i - b_i|` between two slices.
pub fn max_abs_err(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() || a.is_empty() {
        return Err(MoelithError::InvalidArg("slice length mismatch".into()));
    }
    Ok(a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max))
}

/// Computes cosine similarity between two non-zero vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f64> {
    if a.len() != b.len() || a.is_empty() {
        return Err(MoelithError::InvalidArg("slice length mismatch".into()));
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let fx = f64::from(x);
        let fy = f64::from(y);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    let denom = (na * nb).sqrt();
    if denom == 0.0 {
        return Ok(1.0);
    }
    Ok(dot / denom)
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

/// Deterministic FP32 reference `SwiGLU` (`silu(gate) * up`) oracle.
pub fn reference_silu_mul_f32(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<()> {
    if gate.len() != up.len() || gate.len() != out.len() || gate.is_empty() {
        return Err(MoelithError::InvalidArg(
            "silu_mul buffers must be non-empty and equal length".into(),
        ));
    }
    for ((&g, &u), o) in gate.iter().zip(up).zip(out.iter_mut()) {
        let fg = f64::from(g);
        let sig = 1.0 / (1.0 + (-fg).exp());
        *o = (fg * sig * f64::from(u)) as f32;
    }
    Ok(())
}

/// Deterministic FP32 reference `Q4_K` dequantize + GEMV oracle.
pub fn reference_dequant_q4_k_gemv(
    blocks: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(256) {
        return Err(MoelithError::InvalidArg(
            "Q4_K cols must be a non-zero multiple of 256".into(),
        ));
    }
    let bpr = cols / 256;
    if blocks.len() < rows * bpr * 144 || x.len() != cols || out.len() != rows {
        return Err(MoelithError::InvalidArg("Q4_K buffer size mismatch".into()));
    }
    for (r, out_val) in out.iter_mut().enumerate().take(rows) {
        let row_bytes = &blocks[r * bpr * 144..(r + 1) * bpr * 144];
        let mut acc = 0.0f64;
        for b in 0..bpr {
            let blk = &row_bytes[b * 144..(b + 1) * 144];
            let d = f64::from(fp16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
            let dmin = f64::from(fp16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]])));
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
    Ok(())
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

/// Safe wrapper over C11 CPU `RMSNorm` kernel.
pub fn cpu_rms_norm_f32(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<()> {
    if x.len() != weight.len() || x.len() != out.len() || x.is_empty() {
        return Err(MoelithError::InvalidArg("rms_norm length mismatch".into()));
    }
    // SAFETY: All slices are valid and share exact length `x.len()`.
    let rc = unsafe {
        moelith_cpu_rms_norm_f32(x.as_ptr(), weight.as_ptr(), eps, out.as_mut_ptr(), x.len())
    };
    if rc != 0 {
        return Err(MoelithError::InvalidArg(format!("cpu_rms_norm rc={rc}")));
    }
    Ok(())
}

/// Safe wrapper over C11 CPU `SwiGLU` (`silu(gate) * up`) kernel.
pub fn cpu_silu_mul_f32(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<()> {
    if gate.len() != up.len() || gate.len() != out.len() || gate.is_empty() {
        return Err(MoelithError::InvalidArg("silu_mul length mismatch".into()));
    }
    // SAFETY: All slices share exact length `gate.len()`.
    let rc = unsafe {
        moelith_cpu_silu_mul_f32(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), gate.len())
    };
    if rc != 0 {
        return Err(MoelithError::InvalidArg(format!("cpu_silu_mul rc={rc}")));
    }
    Ok(())
}

/// Safe wrapper over C11 CPU `NeoX` half-split `RoPE` kernel.
pub fn cpu_rope_f32(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: u32,
    freq_base: f32,
) -> Result<()> {
    if n_heads == 0
        || head_dim == 0
        || !head_dim.is_multiple_of(2)
        || vec.len() != n_heads * head_dim
    {
        return Err(MoelithError::InvalidArg("rope dimensions mismatch".into()));
    }
    // SAFETY: `vec` contains `n_heads * head_dim` valid `f32` elements.
    let rc = unsafe { moelith_cpu_rope_f32(vec.as_mut_ptr(), n_heads, head_dim, pos, freq_base) };
    if rc != 0 {
        return Err(MoelithError::InvalidArg(format!("cpu_rope rc={rc}")));
    }
    Ok(())
}

/// Safe wrapper over C11 CPU FP32 GEMV kernel.
pub fn cpu_gemv_f32(
    weights: &[f32],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    if rows == 0
        || cols == 0
        || weights.len() != rows * cols
        || x.len() != cols
        || out.len() != rows
    {
        return Err(MoelithError::InvalidArg("gemv dimensions mismatch".into()));
    }
    // SAFETY: Slices match exact `rows * cols`, `cols`, and `rows` bounds.
    let rc =
        unsafe { moelith_cpu_gemv_f32(weights.as_ptr(), x.as_ptr(), out.as_mut_ptr(), rows, cols) };
    if rc != 0 {
        return Err(MoelithError::InvalidArg(format!("cpu_gemv rc={rc}")));
    }
    Ok(())
}

/// Safe wrapper over C11 CPU `Q8_0` dequantize + GEMV kernel.
pub fn cpu_dequant_q8_0_gemv(
    blocks: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
        return Err(MoelithError::InvalidArg(
            "Q8_0 cols must be multiple of 32".into(),
        ));
    }
    if blocks.len() < rows * (cols / 32) * 34 || x.len() != cols || out.len() != rows {
        return Err(MoelithError::InvalidArg("Q8_0 buffer mismatch".into()));
    }
    // SAFETY: Bounds verified above.
    let rc = unsafe {
        moelith_cpu_dequant_q8_0_gemv(blocks.as_ptr(), x.as_ptr(), out.as_mut_ptr(), rows, cols)
    };
    if rc != 0 {
        return Err(MoelithError::InvalidArg(format!("cpu_q8_0 rc={rc}")));
    }
    Ok(())
}

/// Safe wrapper over C11 CPU `Q4_K` dequantize + GEMV kernel.
pub fn cpu_dequant_q4_k_gemv(
    blocks: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(256) {
        return Err(MoelithError::InvalidArg(
            "Q4_K cols must be multiple of 256".into(),
        ));
    }
    if blocks.len() < rows * (cols / 256) * 144 || x.len() != cols || out.len() != rows {
        return Err(MoelithError::InvalidArg("Q4_K buffer mismatch".into()));
    }
    // SAFETY: Bounds verified above.
    let rc = unsafe {
        moelith_cpu_dequant_q4_k_gemv(blocks.as_ptr(), x.as_ptr(), out.as_mut_ptr(), rows, cols)
    };
    if rc != 0 {
        return Err(MoelithError::InvalidArg(format!("cpu_q4_k rc={rc}")));
    }
    Ok(())
}

/// Safe wrapper over C11 CPU single-token Grouped-Query Attention (GQA) decode kernel.
#[allow(clippy::too_many_arguments)]
pub fn cpu_gqa_attention_f32(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_q_heads: usize,
    n_kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
) -> Result<()> {
    if n_q_heads == 0
        || n_kv_heads == 0
        || seq_len == 0
        || head_dim == 0
        || !n_q_heads.is_multiple_of(n_kv_heads)
    {
        return Err(MoelithError::InvalidArg("invalid GQA dimensions".into()));
    }
    if q.len() != n_q_heads * head_dim
        || out.len() != n_q_heads * head_dim
        || k_cache.len() != seq_len * n_kv_heads * head_dim
        || v_cache.len() != seq_len * n_kv_heads * head_dim
    {
        return Err(MoelithError::InvalidArg("GQA buffer size mismatch".into()));
    }
    // SAFETY: All slice lengths checked above.
    let rc = unsafe {
        moelith_cpu_gqa_attention_f32(
            q.as_ptr(),
            k_cache.as_ptr(),
            v_cache.as_ptr(),
            out.as_mut_ptr(),
            n_q_heads,
            n_kv_heads,
            seq_len,
            head_dim,
        )
    };
    if rc != 0 {
        return Err(MoelithError::InvalidArg(format!("cpu_gqa rc={rc}")));
    }
    Ok(())
}

/// Safe wrapper over native CUDA `RMSNorm` kernel (returns `Unsupported` when built without CUDA).
pub fn cuda_rms_norm_f32(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<()> {
    #[cfg(moelith_has_cuda)]
    {
        if x.len() != weight.len() || x.len() != out.len() || x.is_empty() {
            return Err(MoelithError::InvalidArg("rms_norm length mismatch".into()));
        }
        // SAFETY: Slice lengths verified above.
        let rc = unsafe {
            moelith_cuda_rms_norm_f32_host(
                x.as_ptr(),
                weight.as_ptr(),
                eps,
                out.as_mut_ptr(),
                x.len(),
            )
        };
        if rc != 0 {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cuda_rms_norm failed rc={rc}"
            ))));
        }
        Ok(())
    }
    #[cfg(not(moelith_has_cuda))]
    {
        let _ = (x, weight, eps, out);
        Err(MoelithError::Unsupported(
            "CUDA kernels not compiled".into(),
        ))
    }
}

/// Safe wrapper over native CUDA `SwiGLU` (`silu(gate) * up`) kernel.
pub fn cuda_silu_mul_f32(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<()> {
    #[cfg(moelith_has_cuda)]
    {
        if gate.len() != up.len() || gate.len() != out.len() || gate.is_empty() {
            return Err(MoelithError::InvalidArg("silu_mul length mismatch".into()));
        }
        // SAFETY: Slice lengths verified above.
        let rc = unsafe {
            moelith_cuda_silu_mul_f32_host(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), gate.len())
        };
        if rc != 0 {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cuda_silu_mul failed rc={rc}"
            ))));
        }
        Ok(())
    }
    #[cfg(not(moelith_has_cuda))]
    {
        let _ = (gate, up, out);
        Err(MoelithError::Unsupported(
            "CUDA kernels not compiled".into(),
        ))
    }
}

/// Safe wrapper over native CUDA `Q4_K` dequantize + GEMV kernel.
pub fn cuda_dequant_q4_k_gemv(
    blocks: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    #[cfg(moelith_has_cuda)]
    {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(256) {
            return Err(MoelithError::InvalidArg(
                "Q4_K cols must be multiple of 256".into(),
            ));
        }
        if blocks.len() < rows * (cols / 256) * 144 || x.len() != cols || out.len() != rows {
            return Err(MoelithError::InvalidArg("Q4_K buffer mismatch".into()));
        }
        // SAFETY: Bounds verified above.
        let rc = unsafe {
            moelith_cuda_dequant_q4_k_gemv_host(
                blocks.as_ptr(),
                x.as_ptr(),
                out.as_mut_ptr(),
                rows,
                cols,
            )
        };
        if rc != 0 {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cuda_q4_k failed rc={rc}"
            ))));
        }
        Ok(())
    }
    #[cfg(not(moelith_has_cuda))]
    {
        let _ = (blocks, x, out, rows, cols);
        Err(MoelithError::Unsupported(
            "CUDA kernels not compiled".into(),
        ))
    }
}

/// Numerically stable in-place softmax over `logits`.
pub fn softmax_inplace_f32(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for v in logits.iter_mut() {
        let e = f64::from(*v - max_v).exp();
        *v = e as f32;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in logits.iter_mut() {
            *v = (f64::from(*v) * inv) as f32;
        }
    }
}

/// GGML tensor type IDs supported by [`gemv_ggml_bytes`].
pub const SUPPORTED_GEMV_TYPES: &[u32] = &[0, 1, 2, 8, 12, 13, 14, 20, 21, 23, 30];

/// GGML tensor type IDs supported by [`dequant_ggml_row`].
pub const SUPPORTED_ROW_TYPES: &[u32] = &[0, 1, 2, 8, 12, 13, 14, 20, 21, 23, 30];

/// Returns the vendored 512-entry `IQ3_S` codebook table (from `llama.cpp` `ggml/src/ggml-common.h`,
/// commit `b1b770d90d`, build `12359`, MIT license).
pub fn iq3s_grid() -> &'static [u32; 512] {
    // SAFETY: `moelith_iq3s_grid_ptr` returns a static 512-element `uint32_t` array.
    unsafe { &*moelith_iq3s_grid_ptr().cast::<[u32; 512]>() }
}

/// Safe wrapper over C11 `IQ3_S` dequantize + GEMV kernel (`110 B / 256 elems`).
pub fn cpu_dequant_iq3_s_gemv(
    blocks: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(256) || x.len() != cols || out.len() != rows {
        return Err(MoelithError::InvalidArg("IQ3_S dimension mismatch".into()));
    }
    if blocks.len() < rows * (cols / 256) * 110 {
        return Err(MoelithError::InvalidArg("IQ3_S buffer too short".into()));
    }
    // SAFETY: Bounds verified above.
    let rc = unsafe {
        moelith_cpu_dequant_iq3_s_gemv(blocks.as_ptr(), x.as_ptr(), out.as_mut_ptr(), rows, cols)
    };
    if rc != 0 {
        return Err(MoelithError::InvalidArg(format!("cpu_iq3_s rc={rc}")));
    }
    Ok(())
}

/// Human-readable GGML tensor type name for diagnostics and GGUF auditing.
pub const fn ggml_type_name(ggml_type: u32) -> &'static str {
    match ggml_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        _ => "UNKNOWN",
    }
}

/// Minimum output rows required before dispatching CPU GEMV across the persistent `rayon` pool.
pub const GEMV_PARALLEL_ROW_THRESHOLD: usize = 1024;

/// Returns a zero-copy `&[f32]` view when `bytes` is 4-byte aligned on little-endian targets,
/// falling back safely to an owned `Vec<f32>` copy when unaligned.
pub fn bytes_as_f32_cow(bytes: &[u8]) -> Result<Cow<'_, [f32]>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(MoelithError::InvalidArg(
            "F32 byte slice length is not a multiple of 4".into(),
        ));
    }
    #[cfg(target_endian = "little")]
    if let Ok(slice) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
        return Ok(Cow::Borrowed(slice));
    }
    let owned: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    Ok(Cow::Owned(owned))
}

fn bytes_as_u16_cow(bytes: &[u8]) -> Result<Cow<'_, [u16]>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(MoelithError::InvalidArg(
            "U16 byte slice length is not a multiple of 2".into(),
        ));
    }
    #[cfg(target_endian = "little")]
    if let Ok(slice) = bytemuck::try_cast_slice::<u8, u16>(bytes) {
        return Ok(Cow::Borrowed(slice));
    }
    let owned: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    Ok(Cow::Owned(owned))
}

/// Exact serialized byte stride for one row of length `cols` in `ggml_type`.
pub fn ggml_bytes_per_row(ggml_type: u32, cols: usize) -> Result<usize> {
    match ggml_type {
        0 => Ok(cols * 4),
        1 | 30 => Ok(cols * 2),
        2 | 20 => {
            if !cols.is_multiple_of(32) {
                return Err(MoelithError::InvalidArg(
                    "cols must be multiple of 32".into(),
                ));
            }
            Ok((cols / 32) * 18)
        }
        8 => {
            if !cols.is_multiple_of(32) {
                return Err(MoelithError::InvalidArg(
                    "cols must be multiple of 32".into(),
                ));
            }
            Ok((cols / 32) * 34)
        }
        12 => {
            if !cols.is_multiple_of(256) {
                return Err(MoelithError::InvalidArg(
                    "cols must be multiple of 256".into(),
                ));
            }
            Ok((cols / 256) * 144)
        }
        13 => {
            if !cols.is_multiple_of(256) {
                return Err(MoelithError::InvalidArg(
                    "cols must be multiple of 256".into(),
                ));
            }
            Ok((cols / 256) * 176)
        }
        14 => {
            if !cols.is_multiple_of(256) {
                return Err(MoelithError::InvalidArg(
                    "cols must be multiple of 256".into(),
                ));
            }
            Ok((cols / 256) * 210)
        }
        21 => {
            if !cols.is_multiple_of(256) {
                return Err(MoelithError::InvalidArg(
                    "cols must be multiple of 256".into(),
                ));
            }
            Ok((cols / 256) * 110)
        }
        23 => {
            if !cols.is_multiple_of(256) {
                return Err(MoelithError::InvalidArg(
                    "cols must be multiple of 256".into(),
                ));
            }
            Ok((cols / 256) * 136)
        }
        other => Err(MoelithError::Unsupported(format!(
            "unsupported ggml_type {other} in ggml_bytes_per_row"
        ))),
    }
}

fn gemv_thread_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let mut builder =
            rayon::ThreadPoolBuilder::new().thread_name(|i| format!("moelith-cpu-{i}"));
        if let Ok(val) = std::env::var("MOELITH_THREADS")
            && let Ok(n) = val.parse::<usize>()
            && n > 0
        {
            builder = builder.num_threads(n);
        }
        builder
            .build()
            .expect("failed to initialize Moelith rayon CPU GEMV thread pool")
    })
}

/// Returns the active thread count of the persistent CPU GEMV `rayon` pool.
pub fn cpu_gemv_thread_count() -> usize {
    gemv_thread_pool().current_num_threads()
}

/// Unified quantized/dense GEMV dispatcher supporting every ID in [`SUPPORTED_GEMV_TYPES`].
///
/// Automatically parallelizes row chunks across the persistent `rayon` pool (`MOELITH_THREADS`)
/// when `rows >= GEMV_PARALLEL_ROW_THRESHOLD` (`1024`).
pub fn gemv_ggml_bytes(
    ggml_type: u32,
    weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    if rows == 0 || cols == 0 || x.len() != cols || out.len() != rows {
        return Err(MoelithError::InvalidArg(
            "gemv_ggml_bytes dimension mismatch".into(),
        ));
    }
    if rows >= GEMV_PARALLEL_ROW_THRESHOLD {
        let row_bytes = ggml_bytes_per_row(ggml_type, cols)?;
        let need_bytes = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| MoelithError::InvalidArg("gemv_ggml_bytes size overflow".into()))?;
        if weights.len() < need_bytes {
            return Err(MoelithError::InvalidArg(
                "gemv_ggml_bytes weights too short".into(),
            ));
        }
        let pool = gemv_thread_pool();
        let n_threads = pool.current_num_threads().max(1);
        let chunk_rows = rows.div_ceil(n_threads * 2).max(64);
        return pool.install(|| {
            out.par_chunks_mut(chunk_rows)
                .enumerate()
                .try_for_each(|(chunk_idx, out_chunk)| {
                    let row_start = chunk_idx * chunk_rows;
                    let n_rows = out_chunk.len();
                    let w_start = row_start * row_bytes;
                    let w_end = w_start + n_rows * row_bytes;
                    gemv_ggml_bytes_serial(
                        ggml_type,
                        &weights[w_start..w_end],
                        x,
                        out_chunk,
                        n_rows,
                        cols,
                    )
                })
        });
    }
    gemv_ggml_bytes_serial(ggml_type, weights, x, out, rows, cols)
}

/// Single-threaded quantized/dense GEMV dispatcher (used directly for small projections and
/// inside each parallel row chunk).
#[allow(clippy::too_many_lines)]
pub fn gemv_ggml_bytes_serial(
    ggml_type: u32,
    weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    match ggml_type {
        0 => {
            if weights.len() < rows * cols * 4 {
                return Err(MoelithError::InvalidArg("F32 weights too short".into()));
            }
            let f32_buf = bytes_as_f32_cow(&weights[..rows * cols * 4])?;
            cpu_gemv_f32(&f32_buf, x, out, rows, cols)
        }
        1 => {
            if weights.len() < rows * cols * 2 {
                return Err(MoelithError::InvalidArg("F16 weights too short".into()));
            }
            let u16_buf = bytes_as_u16_cow(&weights[..rows * cols * 2])?;
            // SAFETY: Buffer lengths verified above.
            let rc = unsafe {
                moelith_cpu_gemv_f16(u16_buf.as_ptr(), x.as_ptr(), out.as_mut_ptr(), rows, cols)
            };
            if rc != 0 {
                return Err(MoelithError::InvalidArg(format!("cpu_gemv_f16 rc={rc}")));
            }
            Ok(())
        }
        2 => {
            if !cols.is_multiple_of(32) || weights.len() < rows * (cols / 32) * 18 {
                return Err(MoelithError::InvalidArg("Q4_0 buffer mismatch".into()));
            }
            // SAFETY: Bounds verified above.
            let rc = unsafe {
                moelith_cpu_dequant_q4_0_gemv(
                    weights.as_ptr(),
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    rows,
                    cols,
                )
            };
            if rc != 0 {
                return Err(MoelithError::InvalidArg(format!("cpu_q4_0 rc={rc}")));
            }
            Ok(())
        }
        8 => cpu_dequant_q8_0_gemv(weights, x, out, rows, cols),
        12 => cpu_dequant_q4_k_gemv(weights, x, out, rows, cols),
        13 => {
            if !cols.is_multiple_of(256) || weights.len() < rows * (cols / 256) * 176 {
                return Err(MoelithError::InvalidArg("Q5_K buffer mismatch".into()));
            }
            // SAFETY: Bounds verified above.
            let rc = unsafe {
                moelith_cpu_dequant_q5_k_gemv(
                    weights.as_ptr(),
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    rows,
                    cols,
                )
            };
            if rc != 0 {
                return Err(MoelithError::InvalidArg(format!("cpu_q5_k rc={rc}")));
            }
            Ok(())
        }
        14 => {
            if !cols.is_multiple_of(256) || weights.len() < rows * (cols / 256) * 210 {
                return Err(MoelithError::InvalidArg("Q6_K buffer mismatch".into()));
            }
            // SAFETY: Bounds verified above.
            let rc = unsafe {
                moelith_cpu_dequant_q6_k_gemv(
                    weights.as_ptr(),
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    rows,
                    cols,
                )
            };
            if rc != 0 {
                return Err(MoelithError::InvalidArg(format!("cpu_q6_k rc={rc}")));
            }
            Ok(())
        }
        20 => {
            if !cols.is_multiple_of(32) || weights.len() < rows * (cols / 32) * 18 {
                return Err(MoelithError::InvalidArg("IQ4_NL buffer mismatch".into()));
            }
            // SAFETY: Bounds verified above.
            let rc = unsafe {
                moelith_cpu_dequant_iq4_nl_gemv(
                    weights.as_ptr(),
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    rows,
                    cols,
                )
            };
            if rc != 0 {
                return Err(MoelithError::InvalidArg(format!("cpu_iq4_nl rc={rc}")));
            }
            Ok(())
        }
        21 => cpu_dequant_iq3_s_gemv(weights, x, out, rows, cols),
        23 => {
            if !cols.is_multiple_of(256) || weights.len() < rows * (cols / 256) * 136 {
                return Err(MoelithError::InvalidArg("IQ4_XS buffer mismatch".into()));
            }
            // SAFETY: Bounds verified above.
            let rc = unsafe {
                moelith_cpu_dequant_iq4_xs_gemv(
                    weights.as_ptr(),
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    rows,
                    cols,
                )
            };
            if rc != 0 {
                return Err(MoelithError::InvalidArg(format!("cpu_iq4_xs rc={rc}")));
            }
            Ok(())
        }
        30 => {
            if weights.len() < rows * cols * 2 {
                return Err(MoelithError::InvalidArg("BF16 weights too short".into()));
            }
            let u16_buf = bytes_as_u16_cow(&weights[..rows * cols * 2])?;
            // SAFETY: Buffer lengths verified above.
            let rc = unsafe {
                moelith_cpu_gemv_bf16(u16_buf.as_ptr(), x.as_ptr(), out.as_mut_ptr(), rows, cols)
            };
            if rc != 0 {
                return Err(MoelithError::InvalidArg(format!("cpu_gemv_bf16 rc={rc}")));
            }
            Ok(())
        }
        other => Err(MoelithError::Unsupported(format!(
            "unsupported ggml_type {other} in gemv_ggml_bytes"
        ))),
    }
}

/// Dequantizes a single embedding row `row_idx` (length `cols`) from `weights` into `out`.
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub fn dequant_ggml_row(
    ggml_type: u32,
    weights: &[u8],
    row_idx: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<()> {
    if out.len() != cols || cols == 0 {
        return Err(MoelithError::InvalidArg(
            "dequant_row output length mismatch".into(),
        ));
    }
    match ggml_type {
        0 => {
            let start = row_idx * cols * 4;
            let end = start + cols * 4;
            if end > weights.len() {
                return Err(MoelithError::InvalidArg("F32 row out of bounds".into()));
            }
            for (dst, &chunk) in out.iter_mut().zip(weights[start..end].as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(chunk);
            }
            Ok(())
        }
        1 => {
            let start = row_idx * cols * 2;
            let end = start + cols * 2;
            if end > weights.len() {
                return Err(MoelithError::InvalidArg("F16 row out of bounds".into()));
            }
            for (dst, &chunk) in out.iter_mut().zip(weights[start..end].as_chunks::<2>().0) {
                *dst = fp16_bits_to_f32(u16::from_le_bytes(chunk));
            }
            Ok(())
        }
        2 => {
            if !cols.is_multiple_of(32) {
                return Err(MoelithError::InvalidArg(
                    "Q4_0 cols must be multiple of 32".into(),
                ));
            }
            let bpr = cols / 32;
            let start = row_idx * bpr * 18;
            let end = start + bpr * 18;
            if end > weights.len() {
                return Err(MoelithError::InvalidArg("Q4_0 row out of bounds".into()));
            }
            for b in 0..bpr {
                let blk = &weights[start + b * 18..start + (b + 1) * 18];
                let d = fp16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                for j in 0..16 {
                    let q0 = i32::from(qs[j] & 0x0F) - 8;
                    let q1 = i32::from(qs[j] >> 4) - 8;
                    out[b * 32 + j] = d * (q0 as f32);
                    out[b * 32 + j + 16] = d * (q1 as f32);
                }
            }
            Ok(())
        }
        8 => {
            if !cols.is_multiple_of(32) {
                return Err(MoelithError::InvalidArg(
                    "Q8_0 cols must be multiple of 32".into(),
                ));
            }
            let bpr = cols / 32;
            let start = row_idx * bpr * 34;
            let end = start + bpr * 34;
            if end > weights.len() {
                return Err(MoelithError::InvalidArg("Q8_0 row out of bounds".into()));
            }
            for b in 0..bpr {
                let blk = &weights[start + b * 34..start + (b + 1) * 34];
                let d = fp16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for i in 0..32 {
                    out[b * 32 + i] = d * f32::from(blk[2 + i].cast_signed());
                }
            }
            Ok(())
        }
        12 => {
            if !cols.is_multiple_of(256) {
                return Err(MoelithError::InvalidArg(
                    "Q4_K cols must be multiple of 256".into(),
                ));
            }
            let bpr = cols / 256;
            let start = row_idx * bpr * 144;
            let end = start + bpr * 144;
            if end > weights.len() {
                return Err(MoelithError::InvalidArg("Q4_K row out of bounds".into()));
            }
            for b in 0..bpr {
                let blk = &weights[start + b * 144..start + (b + 1) * 144];
                let d = fp16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = fp16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                for group in 0..4usize {
                    let (sc1, m1) = get_scale_min_k4(group * 2, scales);
                    let (sc2, m2) = get_scale_min_k4(group * 2 + 1, scales);
                    let d1 = d * f32::from(sc1);
                    let min1 = dmin * f32::from(m1);
                    let d2 = d * f32::from(sc2);
                    let min2 = dmin * f32::from(m2);
                    let q = &qs[group * 32..(group + 1) * 32];
                    for l in 0..32 {
                        out[b * 256 + group * 64 + l] = d1 * f32::from(q[l] & 0x0F) - min1;
                        out[b * 256 + group * 64 + 32 + l] = d2 * f32::from(q[l] >> 4) - min2;
                    }
                }
            }
            Ok(())
        }
        13 => {
            if !cols.is_multiple_of(256) {
                return Err(MoelithError::InvalidArg(
                    "Q5_K cols must be multiple of 256".into(),
                ));
            }
            let bpr = cols / 256;
            let start = row_idx * bpr * 176;
            let end = start + bpr * 176;
            if end > weights.len() {
                return Err(MoelithError::InvalidArg("Q5_K row out of bounds".into()));
            }
            for b in 0..bpr {
                let blk = &weights[start + b * 176..start + (b + 1) * 176];
                let d = fp16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = fp16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                for group in 0..4usize {
                    let (sc1, m1) = get_scale_min_k4(group * 2, scales);
                    let (sc2, m2) = get_scale_min_k4(group * 2 + 1, scales);
                    let d1 = d * f32::from(sc1);
                    let min1 = dmin * f32::from(m1);
                    let d2 = d * f32::from(sc2);
                    let min2 = dmin * f32::from(m2);
                    let ql = &qs[group * 32..(group + 1) * 32];
                    for l in 0..32 {
                        let v0 = i32::from(ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let v1 = i32::from(ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out[b * 256 + group * 64 + l] = d1 * (v0 as f32) - min1;
                        out[b * 256 + group * 64 + 32 + l] = d2 * (v1 as f32) - min2;
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            Ok(())
        }
        14 => {
            if !cols.is_multiple_of(256) {
                return Err(MoelithError::InvalidArg(
                    "Q6_K cols must be multiple of 256".into(),
                ));
            }
            let bpr = cols / 256;
            let start = row_idx * bpr * 210;
            let end = start + bpr * 210;
            if end > weights.len() {
                return Err(MoelithError::InvalidArg("Q6_K row out of bounds".into()));
            }
            for b in 0..bpr {
                let blk = &weights[start + b * 210..start + (b + 1) * 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = fp16_bits_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                for n in (0..256).step_by(128) {
                    let ql_n = &ql[n / 2..];
                    let qh_n = &qh[n / 4..];
                    let sc_n = &sc[n / 16..];
                    let base = b * 256 + n;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = i32::from((ql_n[l] & 0x0F) | ((qh_n[l] & 3) << 4)) - 32;
                        let q2 =
                            i32::from((ql_n[l + 32] & 0x0F) | (((qh_n[l] >> 2) & 3) << 4)) - 32;
                        let q3 = i32::from((ql_n[l] >> 4) | (((qh_n[l] >> 4) & 3) << 4)) - 32;
                        let q4 = i32::from((ql_n[l + 32] >> 4) | (((qh_n[l] >> 6) & 3) << 4)) - 32;
                        out[base + l] = d * f32::from(sc_n[is].cast_signed()) * (q1 as f32);
                        out[base + l + 32] =
                            d * f32::from(sc_n[is + 2].cast_signed()) * (q2 as f32);
                        out[base + l + 64] =
                            d * f32::from(sc_n[is + 4].cast_signed()) * (q3 as f32);
                        out[base + l + 96] =
                            d * f32::from(sc_n[is + 6].cast_signed()) * (q4 as f32);
                    }
                }
            }
            Ok(())
        }
        20 => {
            const KVALUES_IQ4NL: [i8; 16] = [
                -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
            ];
            if !cols.is_multiple_of(32) {
                return Err(MoelithError::InvalidArg(
                    "IQ4_NL cols must be multiple of 32".into(),
                ));
            }
            let bpr = cols / 32;
            let start = row_idx * bpr * 18;
            let end = start + bpr * 18;
            if end > weights.len() {
                return Err(MoelithError::InvalidArg("IQ4_NL row out of bounds".into()));
            }
            for b in 0..bpr {
                let blk = &weights[start + b * 18..start + (b + 1) * 18];
                let d = fp16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                for j in 0..16 {
                    out[b * 32 + j] = d * f32::from(KVALUES_IQ4NL[usize::from(qs[j] & 0x0F)]);
                    out[b * 32 + j + 16] = d * f32::from(KVALUES_IQ4NL[usize::from(qs[j] >> 4)]);
                }
            }
            Ok(())
        }
        21 => {
            if !cols.is_multiple_of(256) {
                return Err(MoelithError::InvalidArg(
                    "IQ3_S cols must be multiple of 256".into(),
                ));
            }
            let bpr = cols / 256;
            let start = row_idx * bpr * 110;
            let end = start + bpr * 110;
            if end > weights.len() {
                return Err(MoelithError::InvalidArg("IQ3_S row out of bounds".into()));
            }
            let grid = iq3s_grid();
            for b in 0..bpr {
                let blk = &weights[start + b * 110..start + (b + 1) * 110];
                let d = fp16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let signs = &blk[74..106];
                let scales = &blk[106..110];
                for ib32 in 0..8usize {
                    let sc = u32::from((scales[ib32 / 2] >> (4 * (ib32 % 2))) & 0x0F);
                    let dl = d * (1 + 2 * sc) as f32;
                    let qh_b = qh[ib32];
                    for l in 0..4usize {
                        let idx1 = usize::from(qs[8 * ib32 + 2 * l])
                            | (usize::from((qh_b >> (2 * l)) & 1) << 8);
                        let idx2 = usize::from(qs[8 * ib32 + 2 * l + 1])
                            | (usize::from((qh_b >> (2 * l + 1)) & 1) << 8);
                        let g1 = grid[idx1];
                        let g2 = grid[idx2];
                        let sb = signs[4 * ib32 + l];
                        let base = b * 256 + 32 * ib32 + 8 * l;
                        for j in 0..4usize {
                            let b1 = ((g1 >> (8 * j)) & 0xFF) as f32;
                            let b2 = ((g2 >> (8 * j)) & 0xFF) as f32;
                            let s1 = if (sb & (1 << j)) != 0 { -dl } else { dl };
                            let s2 = if (sb & (1 << (j + 4))) != 0 { -dl } else { dl };
                            out[base + j] = s1 * b1;
                            out[base + 4 + j] = s2 * b2;
                        }
                    }
                }
            }
            Ok(())
        }
        23 => {
            const KVALUES_IQ4NL: [i8; 16] = [
                -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
            ];
            if !cols.is_multiple_of(256) {
                return Err(MoelithError::InvalidArg(
                    "IQ4_XS cols must be multiple of 256".into(),
                ));
            }
            let bpr = cols / 256;
            let start = row_idx * bpr * 136;
            let end = start + bpr * 136;
            if end > weights.len() {
                return Err(MoelithError::InvalidArg("IQ4_XS row out of bounds".into()));
            }
            for b in 0..bpr {
                let blk = &weights[start + b * 136..start + (b + 1) * 136];
                let d = fp16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8usize {
                    let ls = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                        | (i32::from((scales_h >> (2 * ib)) & 3) << 4);
                    let dl = d * (ls - 32) as f32;
                    let q = &qs[ib * 16..(ib + 1) * 16];
                    for j in 0..16 {
                        out[b * 256 + ib * 32 + j] =
                            dl * f32::from(KVALUES_IQ4NL[usize::from(q[j] & 0x0F)]);
                        out[b * 256 + ib * 32 + j + 16] =
                            dl * f32::from(KVALUES_IQ4NL[usize::from(q[j] >> 4)]);
                    }
                }
            }
            Ok(())
        }
        30 => {
            let start = row_idx * cols * 2;
            let end = start + cols * 2;
            if end > weights.len() {
                return Err(MoelithError::InvalidArg("BF16 row out of bounds".into()));
            }
            for (dst, &chunk) in out.iter_mut().zip(weights[start..end].as_chunks::<2>().0) {
                let bits = u32::from(u16::from_le_bytes(chunk)) << 16;
                *dst = f32::from_bits(bits);
            }
            Ok(())
        }
        other => Err(MoelithError::Unsupported(format!(
            "unsupported ggml_type {other} in dequant_ggml_row"
        ))),
    }
}

/// Safe wrapper over native CUDA batched `Q4_K` dequantize + GEMM kernel (`batch_k >= 1`).
pub fn cuda_dequant_q4_k_gemm(
    blocks: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    batch_k: usize,
) -> Result<()> {
    #[cfg(moelith_has_cuda)]
    {
        if rows == 0 || cols == 0 || batch_k == 0 || !cols.is_multiple_of(256) {
            return Err(MoelithError::InvalidArg(
                "invalid Q4_K GEMM dimensions".into(),
            ));
        }
        if blocks.len() < rows * (cols / 256) * 144
            || x.len() != batch_k * cols
            || out.len() != batch_k * rows
        {
            return Err(MoelithError::InvalidArg("Q4_K GEMM buffer mismatch".into()));
        }
        // SAFETY: Bounds verified above.
        let rc = unsafe {
            moelith_cuda_dequant_q4_k_gemm_host(
                blocks.as_ptr(),
                x.as_ptr(),
                out.as_mut_ptr(),
                rows,
                cols,
                batch_k,
            )
        };
        if rc != 0 {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cuda_q4_k_gemm failed rc={rc}"
            ))));
        }
        Ok(())
    }
    #[cfg(not(moelith_has_cuda))]
    {
        let _ = (blocks, x, out, rows, cols, batch_k);
        Err(MoelithError::Unsupported(
            "CUDA kernels not compiled".into(),
        ))
    }
}

/// Batched quantized/dense GEMM (`out[k, r] = dot(weights[r, :], x[k, :])`) amortizing
/// weight dequantization across `batch_k` coalesced tokens (RFC-0004).
pub fn gemm_ggml_bytes(
    ggml_type: u32,
    weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    batch_k: usize,
) -> Result<()> {
    if rows == 0 || cols == 0 || batch_k == 0 {
        return Err(MoelithError::InvalidArg("invalid GEMM dimensions".into()));
    }
    if x.len() != batch_k * cols || out.len() != batch_k * rows {
        return Err(MoelithError::InvalidArg(
            "GEMM buffer length mismatch".into(),
        ));
    }
    match ggml_type {
        0 => {
            if weights.len() < rows * cols * 4 {
                return Err(MoelithError::InvalidArg(
                    "F32 GEMM weights too short".into(),
                ));
            }
            let f32_buf: Vec<f32> = weights[..rows * cols * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            // SAFETY: Bounds verified above.
            let rc = unsafe {
                moelith_cpu_gemm_f32(
                    f32_buf.as_ptr(),
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    rows,
                    cols,
                    batch_k,
                )
            };
            if rc != 0 {
                return Err(MoelithError::InvalidArg(format!("cpu_gemm_f32 rc={rc}")));
            }
            Ok(())
        }
        12 => {
            if !cols.is_multiple_of(256) || weights.len() < rows * (cols / 256) * 144 {
                return Err(MoelithError::InvalidArg("Q4_K GEMM buffer mismatch".into()));
            }
            // SAFETY: Bounds verified above.
            let rc = unsafe {
                moelith_cpu_dequant_q4_k_gemm(
                    weights.as_ptr(),
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    rows,
                    cols,
                    batch_k,
                )
            };
            if rc != 0 {
                return Err(MoelithError::InvalidArg(format!("cpu_q4_k_gemm rc={rc}")));
            }
            Ok(())
        }
        _ => {
            for k in 0..batch_k {
                gemv_ggml_bytes(
                    ggml_type,
                    weights,
                    &x[k * cols..(k + 1) * cols],
                    &mut out[k * rows..(k + 1) * rows],
                    rows,
                    cols,
                )?;
            }
            Ok(())
        }
    }
}

/// Converts `f32` to IEEE-754 binary16 bits (round-to-nearest-even for normal values).
pub fn f32_to_fp16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF).cast_signed() - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

/// Quantizes row-major FP32 weights `[rows, cols]` into an RFC-0005 `(BS2_BASE, BS2_DELTA)` pair.
///
/// `BS2_BASE` is 10 bytes per 32 elements (2-bit MSB plane + `fp16` scale);
/// `BS2_DELTA` is 8 bytes per 32 elements (2-bit LSB refinement plane).
pub fn quantize_f32_to_bs2_pair(
    weights: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(32) || weights.len() != rows * cols {
        return Err(MoelithError::InvalidArg(
            "BS2+2 quantizer requires cols multiple of 32 and exact weights length".into(),
        ));
    }
    let bpr = cols / 32;
    let mut base_out = vec![0u8; rows * bpr * 10];
    let mut delta_out = vec![0u8; rows * bpr * 8];

    for r in 0..rows {
        for b in 0..bpr {
            let src = &weights[r * cols + b * 32..r * cols + (b + 1) * 32];
            let max_abs = src.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 7.5 };
            let scale_bits = f32_to_fp16_bits(scale);
            let eff_scale = fp16_bits_to_f32(scale_bits);
            let inv_scale = if eff_scale == 0.0 {
                0.0
            } else {
                1.0 / eff_scale
            };

            let boff = (r * bpr + b) * 10;
            let doff = (r * bpr + b) * 8;
            base_out[boff..boff + 2].copy_from_slice(&scale_bits.to_le_bytes());

            for j in 0..8 {
                let mut b_byte = 0u8;
                let mut d_byte = 0u8;
                for sub in 0..4 {
                    let v = src[j * 4 + sub];
                    let q4 = if eff_scale == 0.0 {
                        7u8
                    } else {
                        ((v * inv_scale + 7.5).round().clamp(0.0, 15.0)) as u8
                    };
                    let c_base = (q4 >> 2) & 3;
                    let c_delta = q4 & 3;
                    b_byte |= c_base << (2 * sub);
                    d_byte |= c_delta << (2 * sub);
                }
                base_out[boff + 2 + j] = b_byte;
                delta_out[doff + j] = d_byte;
            }
        }
    }

    Ok((base_out, delta_out))
}

/// Computes Shannon entropy (nats) of a probability slice and returns `true` if `BS2_DELTA`
/// should be fetched from `NVMe` (RFC-0005 §2.1).
pub fn should_fetch_bs2_delta(probs: &[f32], entropy_threshold: f64) -> bool {
    let mut h = 0.0f64;
    for &p in probs {
        let pf = f64::from(p);
        if pf > 1e-12 {
            h -= pf * pf.ln();
        }
    }
    h > entropy_threshold
}

/// Safe wrapper over C11 CPU `BS2_BASE`-only 2-bit GEMV kernel (skips `BS2_DELTA` fetch).
pub fn cpu_bs2_base_gemv(
    base_blocks: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
        return Err(MoelithError::InvalidArg(
            "BS2 cols must be multiple of 32".into(),
        ));
    }
    if base_blocks.len() < rows * (cols / 32) * 10 || x.len() != cols || out.len() != rows {
        return Err(MoelithError::InvalidArg("BS2_BASE buffer mismatch".into()));
    }
    // SAFETY: Bounds verified above.
    let rc = unsafe {
        moelith_cpu_bs2_base_gemv(
            base_blocks.as_ptr(),
            x.as_ptr(),
            out.as_mut_ptr(),
            rows,
            cols,
        )
    };
    if rc != 0 {
        return Err(MoelithError::InvalidArg(format!("cpu_bs2_base rc={rc}")));
    }
    Ok(())
}

/// Safe wrapper over C11 CPU fused `BS2+2` (exact 4-bit `BASE + DELTA`) GEMV kernel.
pub fn cpu_bs2_fused_gemv(
    base_blocks: &[u8],
    delta_blocks: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
        return Err(MoelithError::InvalidArg(
            "BS2 cols must be multiple of 32".into(),
        ));
    }
    if base_blocks.len() < rows * (cols / 32) * 10
        || delta_blocks.len() < rows * (cols / 32) * 8
        || x.len() != cols
        || out.len() != rows
    {
        return Err(MoelithError::InvalidArg(
            "BS2+2 fused buffer mismatch".into(),
        ));
    }
    // SAFETY: Bounds verified above.
    let rc = unsafe {
        moelith_cpu_bs2_fused_gemv(
            base_blocks.as_ptr(),
            delta_blocks.as_ptr(),
            x.as_ptr(),
            out.as_mut_ptr(),
            rows,
            cols,
        )
    };
    if rc != 0 {
        return Err(MoelithError::InvalidArg(format!("cpu_bs2_fused rc={rc}")));
    }
    Ok(())
}

/// Safe wrapper over native SM89 CUDA fused `BS2+2` (`BASE + DELTA`) GEMV kernel.
pub fn cuda_bs2_fused_gemv(
    base_blocks: &[u8],
    delta_blocks: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    #[cfg(moelith_has_cuda)]
    {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
            return Err(MoelithError::InvalidArg(
                "BS2 cols must be multiple of 32".into(),
            ));
        }
        if base_blocks.len() < rows * (cols / 32) * 10
            || delta_blocks.len() < rows * (cols / 32) * 8
            || x.len() != cols
            || out.len() != rows
        {
            return Err(MoelithError::InvalidArg(
                "BS2+2 CUDA buffer mismatch".into(),
            ));
        }
        // SAFETY: Bounds verified above.
        let rc = unsafe {
            moelith_cuda_bs2_fused_gemv_host(
                base_blocks.as_ptr(),
                delta_blocks.as_ptr(),
                x.as_ptr(),
                out.as_mut_ptr(),
                rows,
                cols,
            )
        };
        if rc != 0 {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cuda_bs2_fused failed rc={rc}"
            ))));
        }
        Ok(())
    }
    #[cfg(not(moelith_has_cuda))]
    {
        let _ = (base_blocks, delta_blocks, x, out, rows, cols);
        Err(MoelithError::Unsupported(
            "CUDA kernels not compiled".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_q4_k_blocks(rows: usize, cols: usize) -> Vec<u8> {
        let bpr = cols / 256;
        let mut buf = vec![0u8; rows * bpr * 144];
        for r in 0..rows {
            for b in 0..bpr {
                let off = (r * bpr + b) * 144;
                // d = 0.5 (fp16 0x3800), dmin = 0.25 (fp16 0x3400)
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

    #[test]
    fn cpu_and_cuda_kernels_match_fp32_reference_within_1e4() {
        let n = 512usize;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013 - 2.5).sin()).collect();
        let w: Vec<f32> = (0..n).map(|i| 0.5 + ((i as f32) * 0.017).cos()).collect();
        let up: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.021).cos()).collect();

        // 1. RMSNorm parity
        let mut ref_rms = vec![0.0f32; n];
        let mut cpu_rms = vec![0.0f32; n];
        reference_rms_norm_f32(&x, &w, 1e-6, &mut ref_rms).unwrap();
        cpu_rms_norm_f32(&x, &w, 1e-6, &mut cpu_rms).unwrap();
        assert!(max_abs_err(&ref_rms, &cpu_rms).unwrap() < 1e-6);

        // 2. SwiGLU parity
        let mut ref_silu = vec![0.0f32; n];
        let mut cpu_silu = vec![0.0f32; n];
        reference_silu_mul_f32(&x, &up, &mut ref_silu).unwrap();
        cpu_silu_mul_f32(&x, &up, &mut cpu_silu).unwrap();
        assert!(max_abs_err(&ref_silu, &cpu_silu).unwrap() < 1e-6);

        // 3. Q4_K GEMV parity
        let rows = 16;
        let blocks = make_q4_k_blocks(rows, n);
        let mut ref_q4 = vec![0.0f32; rows];
        let mut cpu_q4 = vec![0.0f32; rows];
        reference_dequant_q4_k_gemv(&blocks, &x, &mut ref_q4, rows, n).unwrap();
        cpu_dequant_q4_k_gemv(&blocks, &x, &mut cpu_q4, rows, n).unwrap();
        assert!(max_abs_err(&ref_q4, &cpu_q4).unwrap() < 1e-5);
        assert!(cosine_similarity(&ref_q4, &cpu_q4).unwrap() > 0.999_999);

        // 4. Native RTX 4090 CUDA kernel parity (when built with nvcc)
        if has_cuda_kernels() {
            let mut gpu_rms = vec![0.0f32; n];
            cuda_rms_norm_f32(&x, &w, 1e-6, &mut gpu_rms).unwrap();
            assert!(max_abs_err(&ref_rms, &gpu_rms).unwrap() < 1e-4);
            assert!(cosine_similarity(&ref_rms, &gpu_rms).unwrap() > 0.999_999);

            let mut gpu_silu = vec![0.0f32; n];
            cuda_silu_mul_f32(&x, &up, &mut gpu_silu).unwrap();
            assert!(max_abs_err(&ref_silu, &gpu_silu).unwrap() < 1e-4);

            let mut gpu_q4 = vec![0.0f32; rows];
            cuda_dequant_q4_k_gemv(&blocks, &x, &mut gpu_q4, rows, n).unwrap();
            assert!(max_abs_err(&ref_q4, &gpu_q4).unwrap() < 1e-3);
            assert!(cosine_similarity(&ref_q4, &gpu_q4).unwrap() > 0.999_99);
        }
    }

    #[test]
    fn supported_ggml_type_consts_match_dispatchers_exhaustively() {
        let cols = 256usize;
        let rows = 1usize;
        let buf = vec![0u8; rows * cols * 4];
        let x = vec![0.0f32; cols];
        let mut gemv_out = vec![0.0f32; rows];
        let mut row_out = vec![0.0f32; cols];

        for ggml_type in 0u32..=40 {
            let gemv_res = gemv_ggml_bytes(ggml_type, &buf, &x, &mut gemv_out, rows, cols);
            if SUPPORTED_GEMV_TYPES.contains(&ggml_type) {
                assert!(
                    gemv_res.is_ok(),
                    "SUPPORTED_GEMV_TYPES includes {ggml_type} ({}) but gemv_ggml_bytes failed: {gemv_res:?}",
                    ggml_type_name(ggml_type)
                );
            } else {
                assert!(
                    matches!(gemv_res, Err(MoelithError::Unsupported(_))),
                    "unlisted ggml_type {ggml_type} ({}) should return Unsupported in gemv_ggml_bytes, got: {gemv_res:?}",
                    ggml_type_name(ggml_type)
                );
            }

            let row_res = dequant_ggml_row(ggml_type, &buf, 0, cols, &mut row_out);
            if SUPPORTED_ROW_TYPES.contains(&ggml_type) {
                assert!(
                    row_res.is_ok(),
                    "SUPPORTED_ROW_TYPES includes {ggml_type} ({}) but dequant_ggml_row failed: {row_res:?}",
                    ggml_type_name(ggml_type)
                );
            } else {
                assert!(
                    matches!(row_res, Err(MoelithError::Unsupported(_))),
                    "unlisted ggml_type {ggml_type} ({}) should return Unsupported in dequant_ggml_row, got: {row_res:?}",
                    ggml_type_name(ggml_type)
                );
            }
        }
    }

    #[test]
    fn parallel_gemv_chunk_boundaries_match_serial_bit_exactly() {
        let rows = 1283usize; // > GEMV_PARALLEL_ROW_THRESHOLD, odd non-multiple of chunk size
        let cols = 256usize;
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.031 - 1.1).sin())
            .collect();

        // F32
        let f32_w: Vec<u8> = (0..rows * cols)
            .flat_map(|i| (((i as f32) * 0.007).cos() * 0.5).to_le_bytes())
            .collect();
        let mut out_ser = vec![0.0f32; rows];
        let mut out_par = vec![0.0f32; rows];
        gemv_ggml_bytes_serial(0, &f32_w, &x, &mut out_ser, rows, cols).unwrap();
        gemv_ggml_bytes(0, &f32_w, &x, &mut out_par, rows, cols).unwrap();
        assert_eq!(out_ser, out_par);

        // Q4_K
        let q4k_w = make_q4_k_blocks(rows, cols);
        gemv_ggml_bytes_serial(12, &q4k_w, &x, &mut out_ser, rows, cols).unwrap();
        gemv_ggml_bytes(12, &q4k_w, &x, &mut out_par, rows, cols).unwrap();
        assert_eq!(out_ser, out_par);
    }

    #[test]
    fn cuda_dev_supported_types_are_subset_of_cpu_supported_types() {
        for &t in cuda_dev::SUPPORTED_CUDA_DEV_GEMV_TYPES {
            assert!(
                SUPPORTED_GEMV_TYPES.contains(&t),
                "SUPPORTED_CUDA_DEV_GEMV_TYPES contains {t} ({}) missing from SUPPORTED_GEMV_TYPES",
                ggml_type_name(t)
            );
            assert!(
                SUPPORTED_ROW_TYPES.contains(&t),
                "SUPPORTED_CUDA_DEV_GEMV_TYPES contains {t} ({}) missing from SUPPORTED_ROW_TYPES",
                ggml_type_name(t)
            );
        }
        assert_eq!(
            cuda_dev::SUPPORTED_CUDA_DEV_GEMV_TYPES,
            SUPPORTED_GEMV_TYPES
        );
    }

    #[test]
    fn iq3s_grid_matches_pinned_ggml_sha256() {
        use sha2::{Digest, Sha256};
        use std::fmt::Write as _;
        let mut hasher = Sha256::new();
        for &w in iq3s_grid() {
            hasher.update(w.to_le_bytes());
        }
        let mut hex = String::with_capacity(64);
        for b in hasher.finalize() {
            let _ = write!(hex, "{b:02x}");
        }
        assert_eq!(
            hex, "bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f",
            "IQ3_S codebook SHA-256 drifted from llama.cpp b1b770d90d (build 12359)"
        );
    }

    #[test]
    fn all_11_types_match_committed_libggml_golden_vectors_cpu_and_cuda() {
        let fixture = include_bytes!("../tests/fixtures/ggml_dequant_golden.bin");
        assert!(fixture.len() >= 12 && &fixture[..8] == b"MLTGLD01");
        let n_types = u32::from_le_bytes(fixture[8..12].try_into().unwrap()) as usize;
        assert_eq!(n_types, SUPPORTED_GEMV_TYPES.len());

        let mut off = 12usize;
        let x: Vec<f32> = (0..256)
            .map(|i| ((i as f32) * 0.137 - 0.5).sin() * 0.75)
            .collect();

        for _ in 0..n_types {
            let ggml_type = u32::from_le_bytes(fixture[off..off + 4].try_into().unwrap());
            let rows = u32::from_le_bytes(fixture[off + 4..off + 8].try_into().unwrap()) as usize;
            let cols = u32::from_le_bytes(fixture[off + 8..off + 12].try_into().unwrap()) as usize;
            let raw_bytes =
                u32::from_le_bytes(fixture[off + 12..off + 16].try_into().unwrap()) as usize;
            off += 16;

            let raw = &fixture[off..off + raw_bytes];
            off += raw_bytes;
            let exp_bytes = &fixture[off..off + rows * cols * 4];
            off += rows * cols * 4;
            let expected: Vec<f32> = exp_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();

            // 1. Row-by-row dequant parity against libggml-base.so ground truth.
            let mut row_buf = vec![0.0f32; cols];
            for r in 0..rows {
                dequant_ggml_row(ggml_type, raw, r, cols, &mut row_buf).unwrap();
                for c in 0..cols {
                    let got = row_buf[c];
                    let exp = expected[r * cols + c];
                    let abs_err = (got - exp).abs();
                    let denom = exp.abs().max(1.0);
                    assert!(
                        abs_err / denom < 1e-5,
                        "dequant_ggml_row mismatch for {} (type={ggml_type}) row={r} col={c}: got={got} exp={exp}",
                        ggml_type_name(ggml_type)
                    );
                }
            }

            // 2. CPU GEMV parity against FP64 dot over libggml ground truth.
            let mut ref_gemv = vec![0.0f32; rows];
            for r in 0..rows {
                let mut acc = 0.0f64;
                for c in 0..cols {
                    acc += f64::from(expected[r * cols + c]) * f64::from(x[c]);
                }
                ref_gemv[r] = acc as f32;
            }
            let mut cpu_out = vec![0.0f32; rows];
            gemv_ggml_bytes(ggml_type, raw, &x, &mut cpu_out, rows, cols).unwrap();
            for r in 0..rows {
                let abs_err = (cpu_out[r] - ref_gemv[r]).abs();
                let denom = ref_gemv[r].abs().max(1.0);
                assert!(
                    abs_err / denom < 1e-5,
                    "CPU GEMV mismatch for {} (type={ggml_type}) row={r}: got={} exp={}",
                    ggml_type_name(ggml_type),
                    cpu_out[r],
                    ref_gemv[r]
                );
            }

            // 3. CUDA *_dev GEMV parity against libggml ground truth (when compiled with CUDA).
            if has_cuda_kernels() {
                let stream = cuda_dev::CudaStreamHandle::default_stream();
                let mut d_w = cuda_dev::CudaDeviceBuf::<u8>::alloc(raw.len()).unwrap();
                let mut d_x = cuda_dev::CudaDeviceBuf::<f32>::alloc(cols).unwrap();
                let mut d_out = cuda_dev::CudaDeviceBuf::<f32>::alloc(rows).unwrap();
                d_w.copy_from_host(raw, stream).unwrap();
                d_x.copy_from_host(&x, stream).unwrap();
                // SAFETY: `d_w` holds `raw` matching `rows * ggml_bytes_per_row(ggml_type, cols)`.
                unsafe {
                    cuda_dev::cuda_gemv_ggml_dev(
                        ggml_type,
                        d_w.as_ptr().cast(),
                        &d_x,
                        &mut d_out,
                        rows,
                        cols,
                        stream,
                    )
                    .unwrap();
                }
                let mut gpu_out = vec![0.0f32; rows];
                d_out.copy_to_host(&mut gpu_out, stream).unwrap();
                for r in 0..rows {
                    let abs_err = (gpu_out[r] - ref_gemv[r]).abs();
                    let denom = ref_gemv[r].abs().max(1.0);
                    assert!(
                        abs_err / denom < 1e-4,
                        "CUDA *_dev GEMV mismatch for {} (type={ggml_type}) row={r}: got={} exp={}",
                        ggml_type_name(ggml_type),
                        gpu_out[r],
                        ref_gemv[r]
                    );
                }
            }
        }
        assert_eq!(off, fixture.len());
    }
}
