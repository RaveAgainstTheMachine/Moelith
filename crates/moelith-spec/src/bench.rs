//! Reproducible Phase 2 benchmark & ε-cache-bias Pareto harness (RFC-0003 & RFC-0004).

use std::path::Path;
use std::time::Instant;

use moelith_core::Result;
use moelith_vtm::{IoBackendKind, VtmConfig};

use crate::backend::ComputeBackend;
use crate::forward::MoeForwardEngine;

/// Single point on the Phase 2 `(cache_bias_eps, KL-div, NVMe reads, tok/s)` Pareto curve.
#[derive(Debug, Clone)]
pub struct BenchPoint {
    pub mode: String,
    pub batch_k: usize,
    pub cache_bias_eps: f32,
    pub tokens_evaluated: usize,
    pub elapsed_ms: f64,
    pub effective_tok_s: f64,
    pub nvme_reads: u64,
    pub nvme_bytes: u64,
    pub ram_evictions: u64,
    pub vram_evictions: u64,
    pub io_reduction_factor: f64,
    pub mean_kl_div: f64,
    pub max_abs_logit_err: f32,
    pub io_backend: IoBackendKind,
    pub cuda_active: bool,
}

impl BenchPoint {
    pub const CSV_HEADER: &'static str = "mode,batch_k,cache_bias_eps,tokens,elapsed_ms,tok_s,nvme_reads,nvme_bytes,ram_evictions,vram_evictions,io_reduction,mean_kl_div,max_abs_err,io_backend,cuda_active";

    pub fn to_csv_row(&self) -> String {
        format!(
            "{},{},{:.4},{},{:.3},{:.2},{},{},{},{},{:.4},{:.6e},{:.6e},{:?},{}",
            self.mode,
            self.batch_k,
            self.cache_bias_eps,
            self.tokens_evaluated,
            self.elapsed_ms,
            self.effective_tok_s,
            self.nvme_reads,
            self.nvme_bytes,
            self.ram_evictions,
            self.vram_evictions,
            self.io_reduction_factor,
            self.mean_kl_div,
            self.max_abs_logit_err,
            self.io_backend,
            self.cuda_active
        )
    }
}

/// Computes `KL(P || Q)` in FP64 log-softmax space between reference logits `p_logits`
/// and candidate logits `q_logits` (zero FP32 probability underflow).
pub fn kl_divergence_logits(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    if p_logits.len() != q_logits.len() || p_logits.is_empty() {
        return f64::INFINITY;
    }
    let p_max = p_logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, |acc, v| acc.max(f64::from(v)));
    let q_max = q_logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, |acc, v| acc.max(f64::from(v)));
    let p_sum: f64 = p_logits.iter().map(|&v| (f64::from(v) - p_max).exp()).sum();
    let q_sum: f64 = q_logits.iter().map(|&v| (f64::from(v) - q_max).exp()).sum();
    if p_sum <= 0.0 || q_sum <= 0.0 || !p_sum.is_finite() || !q_sum.is_finite() {
        return f64::INFINITY;
    }
    let p_lse = p_max + p_sum.ln();
    let q_lse = q_max + q_sum.ln();

    let mut kl = 0.0f64;
    for (&pv, &qv) in p_logits.iter().zip(q_logits) {
        let lp = f64::from(pv) - p_lse;
        let lq = f64::from(qv) - q_lse;
        let p = lp.exp();
        if p > 0.0 {
            kl += p * (lp - lq);
        }
    }
    kl.max(0.0)
}

/// Runs a reproducible side-by-side Phase 2 benchmark on `mlt_path`:
/// 1. Baseline single-token sequential (`K = 1, eps = 0.0`)
/// 2. Coalesced batched speculative verification (`K = batch_k`) across every `eps` in `eps_sweep`.
pub fn run_phase2_pareto_bench(
    mlt_path: impl AsRef<Path>,
    vtm_cfg: VtmConfig,
    tokens: &[u32],
    batch_k: usize,
    eps_sweep: &[f32],
    b_pcie: usize,
) -> Result<Vec<BenchPoint>> {
    let mut results = Vec::with_capacity(1 + eps_sweep.len());
    let max_seq = tokens.len() + 16;

    // 1. Sequential K=1 reference baseline (eps = 0.0, matched CPU backend for apples-to-apples
    // cache-tier comparison against CPU `forward_batch_coalesced`).
    let mut seq_engine = MoeForwardEngine::open_with_backend(
        mlt_path.as_ref(),
        vtm_cfg,
        max_seq,
        ComputeBackend::Cpu,
    )?;
    let mut ref_logits = Vec::with_capacity(tokens.len());
    let t0 = Instant::now();
    for (pos, &tok) in tokens.iter().enumerate() {
        let l = seq_engine.forward_token(tok, pos, 0.0)?;
        ref_logits.push(l.to_vec());
    }
    let seq_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let seq_stats = seq_engine.vtm_stats();
    drop(seq_engine);
    results.push(BenchPoint {
        mode: "sequential_k1".to_owned(),
        batch_k: 1,
        cache_bias_eps: 0.0,
        tokens_evaluated: tokens.len(),
        elapsed_ms: seq_ms,
        effective_tok_s: (tokens.len() as f64) / (seq_ms / 1000.0).max(1e-9),
        nvme_reads: seq_stats.nvme_reads,
        nvme_bytes: seq_stats.nvme_bytes,
        ram_evictions: seq_stats.ram_evictions,
        vram_evictions: seq_stats.vram_evictions,
        io_reduction_factor: 1.0,
        mean_kl_div: 0.0,
        max_abs_logit_err: 0.0,
        io_backend: seq_stats.io_backend,
        cuda_active: seq_stats.cuda_active,
    });

    // 2. Coalesced batched verification across `eps_sweep`.
    let k = batch_k.max(1);
    for &eps in eps_sweep {
        let mut batch_engine = MoeForwardEngine::open(mlt_path.as_ref(), vtm_cfg, max_seq)?;
        let mut batch_logits = Vec::with_capacity(tokens.len());
        let mut naive_total = 0usize;
        let mut unique_total = 0usize;

        let tb = Instant::now();
        let mut pos = 0usize;
        for chunk in tokens.chunks(k) {
            let out = batch_engine.forward_batch_coalesced(chunk, pos, eps, b_pcie)?;
            naive_total += out.total_naive_expert_evals;
            unique_total += out.total_unique_experts;
            batch_logits.extend(out.logits);
            pos += chunk.len();
        }
        let batch_ms = tb.elapsed().as_secs_f64() * 1000.0;
        let b_stats = batch_engine.vtm_stats();
        drop(batch_engine);

        let mut kl_sum = 0.0f64;
        let mut max_err = 0.0f32;
        for (r_l, b_l) in ref_logits.iter().zip(&batch_logits) {
            kl_sum += kl_divergence_logits(r_l, b_l);
            for (&a, &b) in r_l.iter().zip(b_l) {
                max_err = max_err.max((a - b).abs());
            }
        }
        let mean_kl = if ref_logits.is_empty() {
            0.0
        } else {
            kl_sum / (ref_logits.len() as f64)
        };
        let io_red = if unique_total == 0 {
            1.0
        } else {
            (naive_total as f64) / (unique_total as f64)
        };

        results.push(BenchPoint {
            mode: format!("coalesced_k{k}"),
            batch_k: k,
            cache_bias_eps: eps,
            tokens_evaluated: tokens.len(),
            elapsed_ms: batch_ms,
            effective_tok_s: (tokens.len() as f64) / (batch_ms / 1000.0).max(1e-9),
            nvme_reads: b_stats.nvme_reads,
            nvme_bytes: b_stats.nvme_bytes,
            ram_evictions: b_stats.ram_evictions,
            vram_evictions: b_stats.vram_evictions,
            io_reduction_factor: io_red,
            mean_kl_div: mean_kl,
            max_abs_logit_err: max_err,
            io_backend: b_stats.io_backend,
            cuda_active: b_stats.cuda_active,
        });
    }

    Ok(results)
}
