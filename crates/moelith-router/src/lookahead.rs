//! RFC-0003 Rank-16 multi-layer lookahead router probes, binary `.mlt` serialization,
//! calibration trainer (`moelith-pack calibrate`), and recall telemetry.

use moelith_core::{MoelithError, Result};

use crate::LookaheadPredictor;

/// Magic header for RFC-0003 binary probes section (`FileHeader.probes_offset`).
pub const MLT_PROBES_MAGIC: [u8; 8] = *b"MLTPRB01";
pub const MLT_PROBES_VERSION: u16 = 1;
const PROBES_HEADER_SIZE: usize = 16;

/// Factored rank-`r` (`r <= 16`) linear probe predicting router logits at `target_layer`
/// from hidden state `h` at `source_layer`: `z_hat = U * (V * h) + bias`.
#[derive(Debug, Clone, PartialEq)]
pub struct Rank16Probe {
    pub source_layer: u16,
    pub target_layer: u16,
    pub hidden_size: usize,
    pub expert_count: usize,
    pub rank: usize,
    /// Row-major `[rank, hidden_size]`.
    pub v_weights: Vec<f32>,
    /// Row-major `[expert_count, rank]`.
    pub u_weights: Vec<f32>,
    /// Length `expert_count`.
    pub bias: Vec<f32>,
}

impl Rank16Probe {
    /// Creates a zero-initialized probe with validated dimensions.
    pub fn new(
        source_layer: u16,
        target_layer: u16,
        hidden_size: usize,
        expert_count: usize,
        rank: usize,
    ) -> Result<Self> {
        if hidden_size == 0 || expert_count == 0 || rank == 0 || rank > 16 {
            return Err(MoelithError::InvalidArg(format!(
                "invalid probe dimensions: hidden={hidden_size}, experts={expert_count}, rank={rank}"
            )));
        }
        Ok(Self {
            source_layer,
            target_layer,
            hidden_size,
            expert_count,
            rank,
            v_weights: vec![0.0; rank * hidden_size],
            u_weights: vec![0.0; expert_count * rank],
            bias: vec![0.0; expert_count],
        })
    }

    /// Evaluates `z_hat = U * (V * hidden) + bias` into a logits vector of length `expert_count`.
    pub fn predict_logits(&self, hidden: &[f32]) -> Result<Vec<f32>> {
        if hidden.len() != self.hidden_size {
            return Err(MoelithError::InvalidArg(format!(
                "probe hidden len mismatch: got {}, expected {}",
                hidden.len(),
                self.hidden_size
            )));
        }
        let mut mid = vec![0.0f32; self.rank];
        for (r, m_val) in mid.iter_mut().enumerate() {
            let v_row = &self.v_weights[r * self.hidden_size..(r + 1) * self.hidden_size];
            let mut acc = 0.0f64;
            for (&w, &h) in v_row.iter().zip(hidden) {
                acc += f64::from(w) * f64::from(h);
            }
            *m_val = acc as f32;
        }

        let mut out = vec![0.0f32; self.expert_count];
        for (e, out_val) in out.iter_mut().enumerate() {
            let u_row = &self.u_weights[e * self.rank..(e + 1) * self.rank];
            let mut acc = f64::from(self.bias[e]);
            for (&w, &m) in u_row.iter().zip(&mid) {
                acc += f64::from(w) * f64::from(m);
            }
            *out_val = acc as f32;
        }
        Ok(out)
    }

    /// Predicts the top-`k` expert IDs for `target_layer` given `hidden` at `source_layer`.
    pub fn predict_topk_experts(&self, hidden: &[f32], k: usize) -> Result<Vec<u16>> {
        let logits = self.predict_logits(hidden)?;
        let mut indexed: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(indexed
            .into_iter()
            .take(k.min(self.expert_count))
            .map(|(idx, _)| idx as u16)
            .collect())
    }
}

/// Collection of calibrated multi-layer lookahead probes stored in a `.mlt` probes section.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProbeBank {
    pub probes: Vec<Rank16Probe>,
}

impl ProbeBank {
    pub fn new(probes: Vec<Rank16Probe>) -> Self {
        Self { probes }
    }

    /// Returns all probes anchored at `source_layer` (e.g. predicting `L+2`, `L+4`, `L+6`).
    pub fn probes_for_source(&self, source_layer: u16) -> impl Iterator<Item = &Rank16Probe> {
        self.probes
            .iter()
            .filter(move |p| p.source_layer == source_layer)
    }

    /// Serializes the bank into RFC-0003 little-endian binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(PROBES_HEADER_SIZE + self.probes.len() * 64);
        out.extend_from_slice(&MLT_PROBES_MAGIC);
        out.extend_from_slice(&MLT_PROBES_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(self.probes.len() as u32).to_le_bytes());

        for p in &self.probes {
            out.extend_from_slice(&p.source_layer.to_le_bytes());
            out.extend_from_slice(&p.target_layer.to_le_bytes());
            out.extend_from_slice(&(p.hidden_size as u32).to_le_bytes());
            out.extend_from_slice(&(p.expert_count as u16).to_le_bytes());
            out.extend_from_slice(&(p.rank as u16).to_le_bytes());
            for &w in &p.v_weights {
                out.extend_from_slice(&w.to_le_bytes());
            }
            for &w in &p.u_weights {
                out.extend_from_slice(&w.to_le_bytes());
            }
            for &b in &p.bias {
                out.extend_from_slice(&b.to_le_bytes());
            }
        }
        out
    }

    /// Parses and validates an RFC-0003 binary probes blob with zero-trust bounds checks.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        if buf.len() < PROBES_HEADER_SIZE {
            return Err(MoelithError::InvalidFormat(
                "truncated .mlt probes header".into(),
            ));
        }
        if buf[0..8] != MLT_PROBES_MAGIC {
            return Err(MoelithError::InvalidFormat("bad .mlt probes magic".into()));
        }
        let version = u16::from_le_bytes([buf[8], buf[9]]);
        if version != MLT_PROBES_VERSION {
            return Err(MoelithError::InvalidFormat(format!(
                "unsupported .mlt probes version: {version}"
            )));
        }
        let count = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]) as usize;
        let mut off = PROBES_HEADER_SIZE;
        let mut probes = Vec::with_capacity(count.min(4096));

        for _ in 0..count {
            if off + 12 > buf.len() {
                return Err(MoelithError::InvalidFormat(
                    "truncated probe record header".into(),
                ));
            }
            let source_layer = u16::from_le_bytes([buf[off], buf[off + 1]]);
            let target_layer = u16::from_le_bytes([buf[off + 2], buf[off + 3]]);
            let hidden_size =
                u32::from_le_bytes([buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7]])
                    as usize;
            let expert_count = u16::from_le_bytes([buf[off + 8], buf[off + 9]]) as usize;
            let rank = u16::from_le_bytes([buf[off + 10], buf[off + 11]]) as usize;
            off += 12;

            if hidden_size == 0 || expert_count == 0 || rank == 0 || rank > 16 {
                return Err(MoelithError::InvalidFormat(format!(
                    "invalid probe dims in binary blob: h={hidden_size} e={expert_count} r={rank}"
                )));
            }

            let v_elems = rank
                .checked_mul(hidden_size)
                .ok_or_else(|| MoelithError::InvalidFormat("probe V size overflow".into()))?;
            let u_elems = expert_count
                .checked_mul(rank)
                .ok_or_else(|| MoelithError::InvalidFormat("probe U size overflow".into()))?;
            let total_f32 = v_elems
                .checked_add(u_elems)
                .and_then(|s| s.checked_add(expert_count))
                .ok_or_else(|| MoelithError::InvalidFormat("probe total size overflow".into()))?;
            let total_bytes = total_f32
                .checked_mul(4)
                .ok_or_else(|| MoelithError::InvalidFormat("probe byte size overflow".into()))?;

            if off + total_bytes > buf.len() {
                return Err(MoelithError::InvalidFormat(
                    "truncated probe weights payload".into(),
                ));
            }

            let v_weights = read_f32_slice(&buf[off..off + v_elems * 4]);
            off += v_elems * 4;
            let u_weights = read_f32_slice(&buf[off..off + u_elems * 4]);
            off += u_elems * 4;
            let bias = read_f32_slice(&buf[off..off + expert_count * 4]);
            off += expert_count * 4;

            probes.push(Rank16Probe {
                source_layer,
                target_layer,
                hidden_size,
                expert_count,
                rank,
                v_weights,
                u_weights,
                bias,
            });
        }

        Ok(Self { probes })
    }
}

fn read_f32_slice(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

impl LookaheadPredictor for ProbeBank {
    fn predict_topk(&self, layer_id: u16, hidden: &[f32], k: usize) -> Vec<u16> {
        // Return prediction for the nearest lookahead probe anchored at `layer_id`.
        self.probes
            .iter()
            .filter(|p| p.source_layer == layer_id)
            .min_by_key(|p| p.target_layer)
            .and_then(|p| p.predict_topk_experts(hidden, k).ok())
            .unwrap_or_default()
    }
}

/// Calibration sample pair `(hidden_state_at_source_layer, target_router_logits)`.
#[derive(Debug, Clone)]
pub struct CalibrationSample {
    pub hidden: Vec<f32>,
    pub target_logits: Vec<f32>,
}

/// Hyperparameters for [`train_rank_r_probe`].
#[derive(Debug, Clone, Copy)]
pub struct CalibrationConfig {
    pub rank: usize,
    pub epochs: usize,
    pub learning_rate: f32,
    pub l2_reg: f32,
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self {
            rank: 16,
            epochs: 60,
            learning_rate: 0.05,
            l2_reg: 1e-4,
        }
    }
}

/// Trains a deterministic rank-`r` linear lookahead probe on `(h_L, z_{L+delta})` calibration pairs.
pub fn train_rank_r_probe(
    source_layer: u16,
    target_layer: u16,
    samples: &[CalibrationSample],
    cfg: CalibrationConfig,
) -> Result<Rank16Probe> {
    if samples.is_empty() {
        return Err(MoelithError::InvalidArg(
            "calibration requires at least one sample".into(),
        ));
    }
    let h = samples[0].hidden.len();
    let e = samples[0].target_logits.len();
    let r = cfg.rank.clamp(1, 16.min(h).min(e));
    let mut probe = Rank16Probe::new(source_layer, target_layer, h, e, r)?;

    // Deterministic small Xavier-like initialization (no external RNG crate needed).
    let scale_v = (1.0 / (h as f32)).sqrt() * 0.5;
    let scale_u = (1.0 / (r as f32)).sqrt() * 0.5;
    for (idx, w) in probe.v_weights.iter_mut().enumerate() {
        *w = det_init(idx as u64 + 1) * scale_v;
    }
    for (idx, w) in probe.u_weights.iter_mut().enumerate() {
        *w = det_init(idx as u64 + 10_007) * scale_u;
    }

    let n_samples = samples.len() as f32;
    let mut mid = vec![0.0f32; r];
    let mut pred = vec![0.0f32; e];
    let mut err = vec![0.0f32; e];
    let mut grad_mid = vec![0.0f32; r];

    let mut grad_v = vec![0.0f32; r * h];
    let mut grad_u = vec![0.0f32; e * r];
    let mut grad_b = vec![0.0f32; e];

    for _epoch in 0..cfg.epochs {
        grad_v.fill(0.0);
        grad_u.fill(0.0);
        grad_b.fill(0.0);

        for s in samples {
            if s.hidden.len() != h || s.target_logits.len() != e {
                return Err(MoelithError::InvalidArg(
                    "inconsistent calibration sample dimensions".into(),
                ));
            }
            // Forward: mid = V * h, pred = U * mid + b
            for (ri, mv) in mid.iter_mut().enumerate() {
                let row = &probe.v_weights[ri * h..(ri + 1) * h];
                let mut acc = 0.0f32;
                for (&w, &x) in row.iter().zip(&s.hidden) {
                    acc += w * x;
                }
                *mv = acc;
            }
            for ei in 0..e {
                let row = &probe.u_weights[ei * r..(ei + 1) * r];
                let mut acc = probe.bias[ei];
                for (&w, &m) in row.iter().zip(&mid) {
                    acc += w * m;
                }
                pred[ei] = acc;
                err[ei] = 2.0 * (acc - s.target_logits[ei]) / (n_samples * e as f32);
            }

            // Backward: dL/db, dL/dU, dL/dmid, dL/dV
            grad_mid.fill(0.0);
            for ei in 0..e {
                let d_e = err[ei];
                grad_b[ei] += d_e;
                let u_row = &probe.u_weights[ei * r..(ei + 1) * r];
                let gu_row = &mut grad_u[ei * r..(ei + 1) * r];
                for ri in 0..r {
                    gu_row[ri] += d_e * mid[ri];
                    grad_mid[ri] += d_e * u_row[ri];
                }
            }
            for ri in 0..r {
                let gm = grad_mid[ri];
                let gv_row = &mut grad_v[ri * h..(ri + 1) * h];
                for (g, &x) in gv_row.iter_mut().zip(&s.hidden) {
                    *g += gm * x;
                }
            }
        }

        let lr = cfg.learning_rate;
        let reg = cfg.l2_reg;
        for (w, &g) in probe.v_weights.iter_mut().zip(&grad_v) {
            *w -= lr * (g + reg * *w);
        }
        for (w, &g) in probe.u_weights.iter_mut().zip(&grad_u) {
            *w -= lr * (g + reg * *w);
        }
        for (b, &g) in probe.bias.iter_mut().zip(&grad_b) {
            *b -= lr * g;
        }
    }

    Ok(probe)
}

fn det_init(mut x: u64) -> f32 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let unit = ((x >> 40) as f32) / ((1u32 << 24) as f32);
    unit * 2.0 - 1.0
}

/// Live lookahead prefetch recall tracker (`target >= 85%` per RFC-0003).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LookaheadRecallStats {
    pub total_actual_experts: u64,
    pub prefetched_hits: u64,
}

impl LookaheadRecallStats {
    pub fn observe(&mut self, predicted: &[u16], actual: &[u16]) {
        for &a in actual {
            self.total_actual_experts += 1;
            if predicted.contains(&a) {
                self.prefetched_hits += 1;
            }
        }
    }

    pub fn recall(&self) -> f64 {
        if self.total_actual_experts == 0 {
            return 1.0;
        }
        (self.prefetched_hits as f64) / (self.total_actual_experts as f64)
    }
}
