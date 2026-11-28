//! Phase 1 Single-Token `MoE` Forward Pass orchestrating `moelith-vtm`, `moelith-router`,
//! `moelith-kv`, and `moelith-kernels` over RFC-0001 `.mlt` containers.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use moelith_core::{MemoryTier, MoelithError, Result, SliceKind, TileId};
use moelith_format::{ManifestSubTensor, MltManifest, read_mlt_probes};
use moelith_kernels::cuda_dev::{
    CudaStreamHandle, SUPPORTED_CUDA_DEV_GEMV_TYPES, cuda_argmax_f32_dev, cuda_axpy_f32_dev,
    cuda_gemv_ggml_dev, cuda_gqa_attention_f32_dev, cuda_head_rms_norm_f32_dev,
    cuda_rms_norm_f32_dev, cuda_rope_neox_f32_dev, cuda_silu_mul_f32_dev,
};
use moelith_kernels::{
    bytes_as_f32_cow, cpu_gqa_attention_f32, cpu_rms_norm_f32, cpu_silu_mul_f32, dequant_ggml_row,
    gemm_ggml_bytes, gemv_ggml_bytes, ggml_type_name, has_cuda_kernels, softmax_inplace_f32,
};
use moelith_kv::LayerKvCache;
use moelith_router::{
    CalibrationConfig, CalibrationSample, LookaheadRecallStats, ProbeBank, RoutedExpert,
    select_experts_with_cache_bias, train_rank_r_probe,
};
use moelith_vtm::{ResidencyState, VirtualTensorPager, VtmConfig, VtmEngine, VtmStats};
use serde::{Deserialize, Serialize};

use crate::backend::ComputeBackend;
use crate::coalesce::{ComputePlacement, coalesce_expert_assignments};
use crate::cuda_exec::CudaForwardState;

/// Output and I/O coalescing telemetry from [`MoeForwardEngine::forward_batch_coalesced`].
#[derive(Debug, Clone)]
pub struct BatchForwardOutput {
    /// Output logits `[vocab_size]` for each token in the input batch.
    pub logits: Vec<Vec<f32>>,
    /// Total naive per-token expert evaluations across all layers.
    pub total_naive_expert_evals: usize,
    /// Total unique coalesced expert tile evaluations across all layers.
    pub total_unique_experts: usize,
    /// Total unique cold (`ColdOnDisk`) experts encountered across all layers.
    pub total_unique_cold_experts: usize,
}

impl BatchForwardOutput {
    pub fn io_reduction_factor(&self) -> f64 {
        if self.total_unique_experts == 0 {
            return 1.0;
        }
        (self.total_naive_expert_evals as f64) / (self.total_unique_experts as f64)
    }
}

/// Pre-allocated scratch buffers so `forward_token` performs zero hot-path scratch reallocations.
#[derive(Debug)]
struct ScratchBuffers {
    hidden: Vec<f32>,
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    router_logits: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    swiglu_buf: Vec<f32>,
    down_buf: Vec<f32>,
    moe_acc: Vec<f32>,
    logits: Vec<f32>,
}

impl ScratchBuffers {
    fn new(m: &MltManifest) -> Self {
        let h = m.hidden_size as usize;
        let q_dim = (m.head_count as usize) * (m.head_dim as usize);
        let kv_dim = (m.head_count_kv as usize) * (m.head_dim as usize);
        let effn = m.expert_ffn_dim as usize;
        let n_exp = (m.expert_count as usize).max(1);
        let vocab = m.vocab_size as usize;
        Self {
            hidden: vec![0.0; h],
            normed: vec![0.0; h],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn_out: vec![0.0; q_dim],
            proj_out: vec![0.0; h],
            router_logits: vec![0.0; n_exp],
            gate_buf: vec![0.0; effn],
            up_buf: vec![0.0; effn],
            swiglu_buf: vec![0.0; effn],
            down_buf: vec![0.0; h],
            moe_acc: vec![0.0; h],
            logits: vec![0.0; vocab],
        }
    }
}

/// Precomputed `NeoX` `RoPE` `cos`/`sin` table (`[max_seq_len * (head_dim / 2)]`) so hot-path
/// inference never recomputes `pow`/`cos`/`sin` per head per token.
#[derive(Debug)]
struct RopeTable {
    cos: Vec<f32>,
    sin: Vec<f32>,
    half_dim: usize,
    max_seq_len: usize,
}

impl RopeTable {
    fn new(max_seq_len: usize, head_dim: usize, freq_base: f32) -> Self {
        let half = head_dim / 2;
        let mut inv_freq = Vec::with_capacity(half);
        let base = f64::from(freq_base);
        for i in 0..half {
            let exp = (2.0 * (i as f64)) / (head_dim as f64);
            inv_freq.push(base.powf(-exp));
        }
        let mut cos = vec![0.0f32; max_seq_len * half];
        let mut sin = vec![0.0f32; max_seq_len * half];
        for pos in 0..max_seq_len {
            let p = pos as f64;
            let row = pos * half;
            for i in 0..half {
                let angle = p * inv_freq[i];
                cos[row + i] = angle.cos() as f32;
                sin[row + i] = angle.sin() as f32;
            }
        }
        Self {
            cos,
            sin,
            half_dim: half,
            max_seq_len,
        }
    }

    fn apply_neox(
        &self,
        buf: &mut [f32],
        n_heads: usize,
        head_dim: usize,
        pos: usize,
    ) -> Result<()> {
        if pos >= self.max_seq_len {
            return Err(MoelithError::InvalidArg(format!(
                "RoPE position {pos} exceeds max_seq_len {}",
                self.max_seq_len
            )));
        }
        let half = self.half_dim;
        let row = pos * half;
        let c_row = &self.cos[row..row + half];
        let s_row = &self.sin[row..row + half];
        for h in 0..n_heads {
            let base = h * head_dim;
            for i in 0..half {
                let x0 = buf[base + i];
                let x1 = buf[base + i + half];
                let c = c_row[i];
                let s = s_row[i];
                buf[base + i] = x0 * c - x1 * s;
                buf[base + i + half] = x0 * s + x1 * c;
            }
        }
        Ok(())
    }
}

/// Per-`ggml_type` execution placement summary computed at model load time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantTypePlacement {
    pub ggml_type: u32,
    pub type_name: String,
    pub tensor_count: usize,
    /// `"cuda"`, `"cpu"`, or `"cpu_fallback"`.
    pub placement: String,
}

/// Aggregated quant placement diagnostics across all model weight tensors.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantPlacementSummary {
    pub entries: Vec<QuantTypePlacement>,
    pub has_cpu_fallback: bool,
}

impl QuantPlacementSummary {
    pub fn from_manifest(manifest: &MltManifest, backend: ComputeBackend) -> Self {
        let mut counts: BTreeMap<(u32, &'static str), usize> = BTreeMap::new();
        let mut has_cpu_fallback = false;

        for tile in &manifest.tiles {
            for t in &tile.tensors {
                let placement = if backend == ComputeBackend::Cpu {
                    "cpu"
                } else {
                    let is_norm = t.name.ends_with("norm.weight");
                    let gpu_ok = if is_norm {
                        t.ggml_type == 0
                    } else {
                        SUPPORTED_CUDA_DEV_GEMV_TYPES.contains(&t.ggml_type)
                    };
                    if gpu_ok {
                        "cuda"
                    } else {
                        has_cpu_fallback = true;
                        "cpu_fallback"
                    }
                };
                *counts.entry((t.ggml_type, placement)).or_insert(0) += 1;
            }
        }

        let entries = counts
            .into_iter()
            .map(
                |((ggml_type, placement), tensor_count)| QuantTypePlacement {
                    ggml_type,
                    type_name: ggml_type_name(ggml_type).to_owned(),
                    tensor_count,
                    placement: placement.to_owned(),
                },
            )
            .collect();

        Self {
            entries,
            has_cpu_fallback,
        }
    }
}

/// Full single-token `MoE` transformer forward engine backed by 3-tier `VtmEngine`.
#[derive(Debug)]
pub struct MoeForwardEngine {
    vtm: VtmEngine,
    manifest: MltManifest,
    tile_tensors: HashMap<TileId, Vec<ManifestSubTensor>>,
    kv_caches: Vec<LayerKvCache>,
    rope_table: RopeTable,
    max_seq_len: usize,
    scratch: ScratchBuffers,
    active_backend: ComputeBackend,
    cuda_state: Option<CudaForwardState>,
    promote_hot_to_vram: bool,
    probe_bank: Option<ProbeBank>,
    lookahead_stats: LookaheadRecallStats,
    quant_placement: QuantPlacementSummary,
    cuda_cpu_fallback_ops: u64,
}

impl MoeForwardEngine {
    /// Opens a `.mlt` model using [`ComputeBackend::Auto`] (CUDA when available + VRAM active, else CPU).
    pub fn open(path: impl AsRef<Path>, vtm_cfg: VtmConfig, max_seq_len: usize) -> Result<Self> {
        Self::open_with_backend(path, vtm_cfg, max_seq_len, ComputeBackend::Auto)
    }

    /// Opens a `.mlt` model with an explicit [`ComputeBackend`] (`Auto`, `Cpu`, or `Cuda`).
    /// Respects `MOELITH_CUDA_STRICT=1` if set in the environment.
    pub fn open_with_backend(
        path: impl AsRef<Path>,
        vtm_cfg: VtmConfig,
        max_seq_len: usize,
        backend: ComputeBackend,
    ) -> Result<Self> {
        let env_strict = std::env::var("MOELITH_CUDA_STRICT")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Self::open_with_options(path, vtm_cfg, max_seq_len, backend, env_strict)
    }

    /// Opens a `.mlt` model with an explicit [`ComputeBackend`] and optional `strict_cuda` gate
    /// (refusing to load if any weight tensor requires CPU fallback under CUDA).
    pub fn open_with_options(
        path: impl AsRef<Path>,
        vtm_cfg: VtmConfig,
        max_seq_len: usize,
        backend: ComputeBackend,
        strict_cuda: bool,
    ) -> Result<Self> {
        let vtm = VtmEngine::open(path.as_ref(), vtm_cfg)?;
        let active_backend = backend.resolve(has_cuda_kernels(), vtm.stats().cuda_active)?;
        let probe_bank = match read_mlt_probes(path.as_ref())? {
            Some(blob) => Some(ProbeBank::from_bytes(&blob)?),
            None => None,
        };
        let manifest: MltManifest = serde_json::from_str(&vtm.index().manifest_json)
            .map_err(|e| MoelithError::InvalidFormat(format!("invalid .mlt manifest json: {e}")))?;

        // Explicit architecture gate: MoE routing currently implements Qwen3 softmax-then-top-k
        // without shared experts. Reject other architectures loudly instead of silently wrong logits.
        if !matches!(manifest.arch.as_str(), "qwen3" | "qwen3moe") {
            return Err(MoelithError::Unsupported(format!(
                "unsupported architecture '{}': only 'qwen3' and 'qwen3moe' are currently verified",
                manifest.arch
            )));
        }

        if manifest.hidden_size == 0
            || manifest.head_count == 0
            || manifest.head_count_kv == 0
            || manifest.head_dim == 0
            || manifest.vocab_size == 0
        {
            return Err(MoelithError::InvalidFormat(
                "manifest missing required transformer hyperparameters".into(),
            ));
        }

        let mut tile_tensors = HashMap::with_capacity(manifest.tiles.len());
        for t in &manifest.tiles {
            let sk = SliceKind::try_from(t.slice_kind)?;
            tile_tensors.insert(TileId::new(t.layer_id, t.expert_id, sk), t.tensors.clone());
        }

        let capped_seq = max_seq_len.max(1);
        let kv_caches = (0..manifest.layer_count)
            .map(|_| {
                LayerKvCache::new(
                    manifest.head_count_kv as usize,
                    manifest.head_dim as usize,
                    capped_seq,
                )
            })
            .collect();
        let rope_table = RopeTable::new(
            capped_seq,
            manifest.head_dim as usize,
            manifest.rope_freq_base,
        );

        let cuda_state = if active_backend == ComputeBackend::Cuda {
            Some(CudaForwardState::new(
                &manifest,
                capped_seq,
                &rope_table.cos,
                &rope_table.sin,
            )?)
        } else {
            None
        };

        let quant_placement = QuantPlacementSummary::from_manifest(&manifest, active_backend);
        if active_backend == ComputeBackend::Cuda && strict_cuda && quant_placement.has_cpu_fallback
        {
            let fallback_types: Vec<String> = quant_placement
                .entries
                .iter()
                .filter(|e| e.placement == "cpu_fallback")
                .map(|e| format!("{}({})x{}", e.type_name, e.ggml_type, e.tensor_count))
                .collect();
            return Err(MoelithError::Unsupported(format!(
                "strict_cuda enabled: refusing load due to cpu_fallback tensor types: {}",
                fallback_types.join(", ")
            )));
        }

        let scratch = ScratchBuffers::new(&manifest);
        let promote_hot_to_vram = vtm.stats().cuda_active;

        Ok(Self {
            vtm,
            manifest,
            tile_tensors,
            kv_caches,
            rope_table,
            max_seq_len: capped_seq,
            scratch,
            active_backend,
            cuda_state,
            promote_hot_to_vram,
            probe_bank,
            lookahead_stats: LookaheadRecallStats::default(),
            quant_placement,
            cuda_cpu_fallback_ops: 0,
        })
    }

    pub const fn active_backend(&self) -> ComputeBackend {
        self.active_backend
    }

    pub const fn quant_placement_summary(&self) -> &QuantPlacementSummary {
        &self.quant_placement
    }

    pub const fn cuda_cpu_fallback_ops(&self) -> u64 {
        self.cuda_cpu_fallback_ops
    }

    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Attaches a calibrated RFC-0003 [`ProbeBank`] for lookahead expert prefetching.
    pub fn set_probe_bank(&mut self, bank: ProbeBank) {
        self.probe_bank = Some(bank);
    }

    pub const fn has_probe_bank(&self) -> bool {
        self.probe_bank.is_some()
    }

    pub const fn lookahead_stats(&self) -> LookaheadRecallStats {
        self.lookahead_stats
    }

    /// Rewinds all layer KV caches to `new_seq_len` (used on speculative draft rejection).
    pub fn truncate_kv(&mut self, new_seq_len: usize) {
        for kv in &mut self.kv_caches {
            kv.truncate(new_seq_len);
        }
        if let Some(gpu) = &mut self.cuda_state {
            gpu.truncate_kv(new_seq_len);
        }
    }

    /// Runs `tokens` through the model, captures `(h_L, router_logits_{L+delta})` calibration
    /// pairs, and trains an RFC-0003 [`ProbeBank`] for every requested layer offset in `deltas`.
    pub fn calibrate_probes(
        &mut self,
        tokens: &[u32],
        deltas: &[u16],
        cfg: CalibrationConfig,
    ) -> Result<ProbeBank> {
        let n_layers = self.manifest.layer_count as usize;
        let n_exp = self.manifest.expert_count as usize;
        if n_layers < 2 || n_exp == 0 || tokens.is_empty() {
            return Err(MoelithError::InvalidArg(
                "probe calibration requires an MoE model with >= 2 layers and non-empty tokens"
                    .into(),
            ));
        }

        self.reset_kv();
        let h = self.manifest.hidden_size as usize;
        let mut hiddens_by_layer: Vec<Vec<Vec<f32>>> =
            vec![Vec::with_capacity(tokens.len()); n_layers];
        let mut router_by_layer: Vec<Vec<Vec<f32>>> =
            vec![Vec::with_capacity(tokens.len()); n_layers];

        for (pos, &tok) in tokens.iter().enumerate() {
            let global_tid =
                TileId::new(TileId::GLOBAL_LAYER, TileId::DENSE_EXPERT, SliceKind::Dense);
            let emb_spec = self.find_tensor(global_tid, "token_embd.weight")?.clone();
            {
                let tile_bytes = self.vtm.load_to_ram(global_tid)?;
                dequant_ggml_row(
                    emb_spec.ggml_type,
                    sub_slice(tile_bytes, &emb_spec)?,
                    tok as usize,
                    h,
                    &mut self.scratch.hidden,
                )?;
            }
            for layer_id in 0..self.manifest.layer_count {
                hiddens_by_layer[layer_id as usize].push(self.scratch.hidden.clone());
                self.run_layer(layer_id, pos, 0.0)?;
                router_by_layer[layer_id as usize]
                    .push(self.scratch.router_logits[..n_exp].to_vec());
            }
        }
        self.reset_kv();

        let mut probes = Vec::new();
        for &delta in deltas {
            if delta == 0 {
                continue;
            }
            for src in 0..self.manifest.layer_count {
                let dst = src + delta;
                if dst >= self.manifest.layer_count {
                    continue;
                }
                let samples: Vec<CalibrationSample> = hiddens_by_layer[src as usize]
                    .iter()
                    .zip(&router_by_layer[dst as usize])
                    .map(|(hv, rv)| CalibrationSample {
                        hidden: hv.clone(),
                        target_logits: rv.clone(),
                    })
                    .collect();
                probes.push(train_rank_r_probe(src, dst, &samples, cfg)?);
            }
        }
        Ok(ProbeBank::new(probes))
    }

    pub const fn manifest(&self) -> &MltManifest {
        &self.manifest
    }

    pub const fn vtm_stats(&self) -> VtmStats {
        self.vtm.stats()
    }

    pub fn reset_kv(&mut self) {
        for kv in &mut self.kv_caches {
            kv.clear();
        }
        if let Some(gpu) = &mut self.cuda_state {
            gpu.reset_kv();
        }
    }

    /// Executes one full autoregressive forward pass and returns the greedy argmax token ID.
    ///
    /// When [`ComputeBackend::Cuda`] is active, uses `cuda_argmax_f32_dev` on GPU so only 4 bytes
    /// are copied D2H instead of the entire `[vocab_size]` logit vector.
    pub fn forward_token_argmax(
        &mut self,
        token_id: u32,
        pos: usize,
        cache_bias_eps: f32,
    ) -> Result<u32> {
        if self.active_backend == ComputeBackend::Cuda {
            return self.forward_token_cuda(token_id, pos, cache_bias_eps, false, true);
        }
        let logits = self.forward_token(token_id, pos, cache_bias_eps)?;
        Ok(argmax_token(logits).unwrap_or(0))
    }

    /// Prefills a prompt slice `tokens` starting at `start_pos`, skipping final `RMSNorm` + LM Head
    /// (and the dead final-layer attention-output/FFN/MoE work after KV write) for all intermediate
    /// tokens `0..tokens.len()-1`, then computing the greedy argmax token ID on the final token.
    ///
    /// `on_token(pos)` is called before each token; returning `false` cancels prefill cleanly and
    /// returns `Ok(None)`.
    pub fn prefill_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        cache_bias_eps: f32,
        mut on_token: impl FnMut(usize) -> bool,
    ) -> Result<Option<u32>> {
        if tokens.is_empty() {
            return Err(MoelithError::InvalidArg(
                "prefill_tokens requires at least one token".into(),
            ));
        }
        let end_pos = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| MoelithError::InvalidArg("prefill_tokens position overflow".into()))?;
        if end_pos > self.max_seq_len {
            return Err(MoelithError::InvalidArg(format!(
                "prefill length {end_pos} exceeds max_seq_len {}",
                self.max_seq_len
            )));
        }

        let last_idx = tokens.len() - 1;
        let mut next_tok = 0u32;
        for (idx, &tok) in tokens.iter().enumerate() {
            let pos = start_pos + idx;
            if !on_token(pos) {
                return Ok(None);
            }
            let compute_lm_head = idx == last_idx;
            if self.active_backend == ComputeBackend::Cuda {
                next_tok =
                    self.forward_token_cuda(tok, pos, cache_bias_eps, false, compute_lm_head)?;
            } else {
                let _ = self.forward_token_cpu_inner(tok, pos, cache_bias_eps, compute_lm_head)?;
                if compute_lm_head {
                    next_tok = argmax_token(&self.scratch.logits).unwrap_or(0);
                }
            }
        }
        Ok(Some(next_tok))
    }

    /// Executes one full autoregressive `MoE` forward pass for `token_id` at sequence `pos`
    /// and returns a slice of `[vocab_size]` output logits.
    pub fn forward_token(
        &mut self,
        token_id: u32,
        pos: usize,
        cache_bias_eps: f32,
    ) -> Result<&[f32]> {
        if self.active_backend == ComputeBackend::Cuda {
            let _ = self.forward_token_cuda(token_id, pos, cache_bias_eps, true, true)?;
            return Ok(&self.scratch.logits);
        }
        self.forward_token_cpu_inner(token_id, pos, cache_bias_eps, true)
    }

    fn forward_token_cpu_inner(
        &mut self,
        token_id: u32,
        pos: usize,
        cache_bias_eps: f32,
        compute_lm_head: bool,
    ) -> Result<&[f32]> {
        let vocab = self.manifest.vocab_size as usize;
        if (token_id as usize) >= vocab {
            return Err(MoelithError::InvalidArg(format!(
                "token_id {token_id} out of range for vocab_size {vocab}"
            )));
        }

        // 1. Embedding lookup from Global Dense tile.
        let global_tid = TileId::new(TileId::GLOBAL_LAYER, TileId::DENSE_EXPERT, SliceKind::Dense);
        let emb_spec = self.find_tensor(global_tid, "token_embd.weight")?.clone();
        {
            let tile_bytes = self.vtm.load_to_ram(global_tid)?;
            let slice = sub_slice(tile_bytes, &emb_spec)?;
            dequant_ggml_row(
                emb_spec.ggml_type,
                slice,
                token_id as usize,
                self.manifest.hidden_size as usize,
                &mut self.scratch.hidden,
            )?;
        }

        // 2. Transformer layers (Dense Attention + Sparse Top-K MoE).
        let n_layers = self.manifest.layer_count;
        for layer_id in 0..n_layers {
            let kv_only = !compute_lm_head && layer_id + 1 == n_layers;
            self.run_layer_inner(layer_id, pos, cache_bias_eps, kv_only)?;
        }

        if !compute_lm_head {
            return Ok(&self.scratch.logits);
        }

        // 3. Final RMSNorm + LM Head projection (falls back to tied `token_embd.weight` if `output.weight` absent).
        let out_norm_spec = self.find_tensor(global_tid, "output_norm.weight")?.clone();
        let lm_head_spec = self
            .find_tensor(global_tid, "output.weight")
            .or_else(|_| self.find_tensor(global_tid, "token_embd.weight"))?
            .clone();
        {
            let tile_bytes = self.vtm.load_to_ram(global_tid)?;
            let norm_w = bytes_to_f32_vec(sub_slice(tile_bytes, &out_norm_spec)?)?;
            cpu_rms_norm_f32(
                &self.scratch.hidden,
                &norm_w,
                self.manifest.rms_norm_eps,
                &mut self.scratch.normed,
            )?;
            let lm_w = sub_slice(tile_bytes, &lm_head_spec)?;
            gemv_ggml_bytes(
                lm_head_spec.ggml_type,
                lm_w,
                &self.scratch.normed,
                &mut self.scratch.logits,
                vocab,
                self.manifest.hidden_size as usize,
            )?;
        }

        Ok(&self.scratch.logits)
    }

    /// Executes an expert-coalesced multi-token forward pass over `tokens` (RFC-0004).
    ///
    /// Loads each layer's dense tile once and each activated expert tile **at most once**
    /// across all `K = tokens.len()` tokens, while issuing RFC-0003 lookahead prefetches
    /// when a [`ProbeBank`] is attached. Produces exact parity (`max_abs_err < 1e-5`) with
    /// sequential [`Self::forward_token`] at `cache_bias_eps == 0.0`.
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    pub fn forward_batch_coalesced(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        cache_bias_eps: f32,
        b_pcie: usize,
    ) -> Result<BatchForwardOutput> {
        if tokens.is_empty() {
            return Err(MoelithError::InvalidArg("empty token batch".into()));
        }
        let k_batch = tokens.len();
        let h = self.manifest.hidden_size as usize;
        let vocab = self.manifest.vocab_size as usize;
        let eps = self.manifest.rms_norm_eps;
        let q_heads = self.manifest.head_count as usize;
        let kv_heads = self.manifest.head_count_kv as usize;
        let head_dim = self.manifest.head_dim as usize;
        let q_dim = q_heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let effn = self.manifest.expert_ffn_dim as usize;
        let n_exp = self.manifest.expert_count as usize;

        for &tok in tokens {
            if (tok as usize) >= vocab {
                return Err(MoelithError::InvalidArg(format!(
                    "token_id {tok} out of range for vocab_size {vocab}"
                )));
            }
        }

        // 1. Embed all K tokens from Global Dense tile in a single tile load.
        let global_tid = TileId::new(TileId::GLOBAL_LAYER, TileId::DENSE_EXPERT, SliceKind::Dense);
        let emb_spec = self.find_tensor(global_tid, "token_embd.weight")?.clone();
        let mut hiddens = vec![vec![0.0f32; h]; k_batch];
        {
            let tile_bytes = self.vtm.load_to_ram(global_tid)?;
            let slice = sub_slice(tile_bytes, &emb_spec)?;
            for (t_idx, &tok) in tokens.iter().enumerate() {
                dequant_ggml_row(
                    emb_spec.ggml_type,
                    slice,
                    tok as usize,
                    h,
                    &mut hiddens[t_idx],
                )?;
            }
        }

        let mut total_naive_expert_evals = 0usize;
        let mut total_unique_experts = 0usize;
        let mut total_unique_cold_experts = 0usize;
        let mut pending_predictions: HashMap<u16, Vec<u16>> = HashMap::new();

        // 2. Layer-by-layer causal attention + expert-coalesced MoE.
        for layer_id in 0..self.manifest.layer_count {
            let dense_tid = TileId::new(layer_id, TileId::DENSE_EXPERT, SliceKind::Dense);
            let attn_norm_spec = self
                .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_norm.weight"))?
                .clone();
            let wq_spec = self
                .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_q.weight"))?
                .clone();
            let wk_spec = self
                .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_k.weight"))?
                .clone();
            let wv_spec = self
                .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_v.weight"))?
                .clone();
            let wo_spec = self
                .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_output.weight"))?
                .clone();
            let q_norm_spec = self
                .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_q_norm.weight"))
                .ok()
                .cloned();
            let k_norm_spec = self
                .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_k_norm.weight"))
                .ok()
                .cloned();
            let ffn_norm_spec = self
                .find_tensor(dense_tid, &format!("blk.{layer_id}.ffn_norm.weight"))?
                .clone();
            let is_moe = n_exp > 0;
            let router_spec = if is_moe {
                Some(
                    self.find_tensor(dense_tid, &format!("blk.{layer_id}.ffn_gate_inp.weight"))?
                        .clone(),
                )
            } else {
                None
            };
            let dense_ffn_specs = if is_moe {
                None
            } else {
                Some((
                    self.find_tensor(dense_tid, &format!("blk.{layer_id}.ffn_gate.weight"))?
                        .clone(),
                    self.find_tensor(dense_tid, &format!("blk.{layer_id}.ffn_up.weight"))?
                        .clone(),
                    self.find_tensor(dense_tid, &format!("blk.{layer_id}.ffn_down.weight"))?
                        .clone(),
                ))
            };

            let _ = self.vtm.load_to_ram(dense_tid)?;
            self.vtm.pin(dense_tid)?;

            let mut ffn_normed = vec![vec![0.0f32; h]; k_batch];
            let mut token_experts: Vec<Vec<RoutedExpert>> = Vec::with_capacity(k_batch);

            let expert_tiers: Vec<MemoryTier> = (0..n_exp)
                .map(|e| {
                    let etid = TileId::new(layer_id, e as u16, SliceKind::Base);
                    match self.vtm.residency(etid) {
                        ResidencyState::ResidentVram | ResidencyState::LoadingToVram => {
                            MemoryTier::Vram
                        }
                        ResidencyState::ResidentRam | ResidencyState::LoadingToRam => {
                            MemoryTier::Ram
                        }
                        ResidencyState::ColdOnDisk => MemoryTier::Nvme,
                    }
                })
                .collect();

            let dense_res = (|| -> Result<()> {
                let tile_bytes = self.vtm.load_to_ram(dense_tid)?;
                let attn_norm_w = bytes_to_f32_vec(sub_slice(tile_bytes, &attn_norm_spec)?)?;
                let ffn_norm_w = bytes_to_f32_vec(sub_slice(tile_bytes, &ffn_norm_spec)?)?;
                let qn_w = match &q_norm_spec {
                    Some(s) => Some(bytes_to_f32_vec(sub_slice(tile_bytes, s)?)?),
                    None => None,
                };
                let kn_w = match &k_norm_spec {
                    Some(s) => Some(bytes_to_f32_vec(sub_slice(tile_bytes, s)?)?),
                    None => None,
                };

                for t_idx in 0..k_batch {
                    let pos = start_pos + t_idx;
                    cpu_rms_norm_f32(&hiddens[t_idx], &attn_norm_w, eps, &mut self.scratch.normed)?;
                    gemv_ggml_bytes(
                        wq_spec.ggml_type,
                        sub_slice(tile_bytes, &wq_spec)?,
                        &self.scratch.normed,
                        &mut self.scratch.q,
                        q_dim,
                        h,
                    )?;
                    gemv_ggml_bytes(
                        wk_spec.ggml_type,
                        sub_slice(tile_bytes, &wk_spec)?,
                        &self.scratch.normed,
                        &mut self.scratch.k,
                        kv_dim,
                        h,
                    )?;
                    gemv_ggml_bytes(
                        wv_spec.ggml_type,
                        sub_slice(tile_bytes, &wv_spec)?,
                        &self.scratch.normed,
                        &mut self.scratch.v,
                        kv_dim,
                        h,
                    )?;
                    if let Some(w) = &qn_w {
                        apply_head_rms_norm(&mut self.scratch.q, q_heads, head_dim, w, eps)?;
                    }
                    if let Some(w) = &kn_w {
                        apply_head_rms_norm(&mut self.scratch.k, kv_heads, head_dim, w, eps)?;
                    }
                    self.rope_table
                        .apply_neox(&mut self.scratch.q, q_heads, head_dim, pos)?;
                    self.rope_table
                        .apply_neox(&mut self.scratch.k, kv_heads, head_dim, pos)?;

                    let kv = &mut self.kv_caches[layer_id as usize];
                    kv.write(pos, &self.scratch.k, &self.scratch.v)?;
                    cpu_gqa_attention_f32(
                        &self.scratch.q,
                        kv.k_active(),
                        kv.v_active(),
                        &mut self.scratch.attn_out,
                        q_heads,
                        kv_heads,
                        kv.seq_len(),
                        head_dim,
                    )?;
                    gemv_ggml_bytes(
                        wo_spec.ggml_type,
                        sub_slice(tile_bytes, &wo_spec)?,
                        &self.scratch.attn_out,
                        &mut self.scratch.proj_out,
                        h,
                        q_dim,
                    )?;
                    for (dst, &src) in hiddens[t_idx].iter_mut().zip(&self.scratch.proj_out) {
                        *dst += src;
                    }

                    cpu_rms_norm_f32(&hiddens[t_idx], &ffn_norm_w, eps, &mut ffn_normed[t_idx])?;

                    if let Some((gate_spec, up_spec, down_spec)) = &dense_ffn_specs {
                        gemv_ggml_bytes(
                            gate_spec.ggml_type,
                            sub_slice(tile_bytes, gate_spec)?,
                            &ffn_normed[t_idx],
                            &mut self.scratch.gate_buf,
                            effn,
                            h,
                        )?;
                        gemv_ggml_bytes(
                            up_spec.ggml_type,
                            sub_slice(tile_bytes, up_spec)?,
                            &ffn_normed[t_idx],
                            &mut self.scratch.up_buf,
                            effn,
                            h,
                        )?;
                        cpu_silu_mul_f32(
                            &self.scratch.gate_buf,
                            &self.scratch.up_buf,
                            &mut self.scratch.swiglu_buf,
                        )?;
                        gemv_ggml_bytes(
                            down_spec.ggml_type,
                            sub_slice(tile_bytes, down_spec)?,
                            &self.scratch.swiglu_buf,
                            &mut self.scratch.down_buf,
                            h,
                            effn,
                        )?;
                        for (dst, &src) in hiddens[t_idx].iter_mut().zip(&self.scratch.down_buf) {
                            *dst += src;
                        }
                    } else if let Some(r_spec) = &router_spec {
                        gemv_ggml_bytes(
                            r_spec.ggml_type,
                            sub_slice(tile_bytes, r_spec)?,
                            &ffn_normed[t_idx],
                            &mut self.scratch.router_logits[..n_exp],
                            n_exp,
                            h,
                        )?;
                        softmax_inplace_f32(&mut self.scratch.router_logits[..n_exp]);
                        let candidates: Vec<RoutedExpert> = (0..n_exp)
                            .map(|e| RoutedExpert {
                                expert_id: e as u16,
                                prob: self.scratch.router_logits[e],
                                tier: expert_tiers[e],
                            })
                            .collect();
                        let top_k = (self.manifest.expert_used_count as usize).clamp(1, n_exp);
                        token_experts.push(select_experts_with_cache_bias(
                            &candidates,
                            top_k,
                            cache_bias_eps,
                        ));
                    }
                }
                Ok(())
            })();

            let _ = self.vtm.unpin(dense_tid);
            dense_res?;

            if !is_moe {
                continue;
            }

            // RFC-0003: Lookahead probes anchored at `layer_id` issue async/batched prefetch for future layers.
            if let Some(bank) = &self.probe_bank {
                let top_k = (self.manifest.expert_used_count as usize).clamp(1, n_exp);
                let mut prefetch_tids = Vec::new();
                for probe in bank.probes_for_source(layer_id) {
                    if probe.target_layer < self.manifest.layer_count {
                        for h_vec in &hiddens {
                            if let Ok(pred_exps) = probe.predict_topk_experts(h_vec, top_k) {
                                for &e in &pred_exps {
                                    prefetch_tids.push(TileId::new(
                                        probe.target_layer,
                                        e,
                                        SliceKind::Base,
                                    ));
                                }
                                pending_predictions
                                    .entry(probe.target_layer)
                                    .or_default()
                                    .extend(pred_exps);
                            }
                        }
                    }
                }
                if !prefetch_tids.is_empty() {
                    let _ = self.vtm.prefetch_batch_to_ram(&prefetch_tids);
                }
            }

            // RFC-0004: Coalesce K tokens -> unique experts so each expert slab is fetched at most once.
            let plan = coalesce_expert_assignments(layer_id, &token_experts, b_pcie, |tid| {
                self.vtm.residency(tid)
            });
            total_naive_expert_evals += plan.naive_expert_evals;
            total_unique_experts += plan.unique_experts;
            total_unique_cold_experts += plan.unique_cold_experts;

            if let Some(preds) = pending_predictions.remove(&layer_id) {
                let actual: Vec<u16> = plan.batches.iter().map(|b| b.expert_id).collect();
                self.lookahead_stats.observe(&preds, &actual);
            }

            let unique_tids: Vec<TileId> = plan.batches.iter().map(|b| b.tile_id).collect();
            let _ = self.vtm.prefetch_batch_to_ram(&unique_tids)?;

            let mut moe_accs = vec![vec![0.0f32; h]; k_batch];
            for batch in &plan.batches {
                let etid = batch.tile_id;
                let gate_spec = self.find_expert_tensor(etid, "ffn_gate")?.clone();
                let up_spec = self.find_expert_tensor(etid, "ffn_up")?.clone();
                let down_spec = self.find_expert_tensor(etid, "ffn_down")?.clone();

                // Compute-where-it-lives: only promote across PCIe when `batch_k >= b_pcie`.
                if self.promote_hot_to_vram
                    && matches!(
                        batch.placement,
                        ComputePlacement::PromoteToCuda | ComputePlacement::FetchRamThenPromoteCuda
                    )
                {
                    let _ = self.vtm.promote_to_vram(etid);
                }

                let tile_bytes = self.vtm.load_to_ram(etid)?;
                let gate_bytes = sub_slice(tile_bytes, &gate_spec)?;
                let up_bytes = sub_slice(tile_bytes, &up_spec)?;
                let down_bytes = sub_slice(tile_bytes, &down_spec)?;

                let bk = batch.assignments.len();
                let mut x_batch = Vec::with_capacity(bk * h);
                for assign in &batch.assignments {
                    x_batch.extend_from_slice(&ffn_normed[assign.token_idx]);
                }
                let mut gate_batch = vec![0.0f32; bk * effn];
                let mut up_batch = vec![0.0f32; bk * effn];
                let mut swiglu_batch = vec![0.0f32; bk * effn];
                let mut down_batch = vec![0.0f32; bk * h];

                gemm_ggml_bytes(
                    gate_spec.ggml_type,
                    gate_bytes,
                    &x_batch,
                    &mut gate_batch,
                    effn,
                    h,
                    bk,
                )?;
                gemm_ggml_bytes(
                    up_spec.ggml_type,
                    up_bytes,
                    &x_batch,
                    &mut up_batch,
                    effn,
                    h,
                    bk,
                )?;
                cpu_silu_mul_f32(&gate_batch, &up_batch, &mut swiglu_batch)?;
                gemm_ggml_bytes(
                    down_spec.ggml_type,
                    down_bytes,
                    &swiglu_batch,
                    &mut down_batch,
                    h,
                    effn,
                    bk,
                )?;

                for (k_i, assign) in batch.assignments.iter().enumerate() {
                    let down_slice = &down_batch[k_i * h..(k_i + 1) * h];
                    for (acc, &val) in moe_accs[assign.token_idx].iter_mut().zip(down_slice) {
                        *acc += assign.norm_weight * val;
                    }
                }
            }

            for t_idx in 0..k_batch {
                for (dst, &src) in hiddens[t_idx].iter_mut().zip(&moe_accs[t_idx]) {
                    *dst += src;
                }
            }
        }

        // 3. Final RMSNorm + LM Head for all K tokens from Global Dense tile.
        let out_norm_spec = self.find_tensor(global_tid, "output_norm.weight")?.clone();
        let lm_head_spec = self
            .find_tensor(global_tid, "output.weight")
            .or_else(|_| self.find_tensor(global_tid, "token_embd.weight"))?
            .clone();
        let mut all_logits = vec![vec![0.0f32; vocab]; k_batch];
        {
            let tile_bytes = self.vtm.load_to_ram(global_tid)?;
            let norm_w = bytes_to_f32_vec(sub_slice(tile_bytes, &out_norm_spec)?)?;
            let lm_w = sub_slice(tile_bytes, &lm_head_spec)?;
            for t_idx in 0..k_batch {
                cpu_rms_norm_f32(&hiddens[t_idx], &norm_w, eps, &mut self.scratch.normed)?;
                gemv_ggml_bytes(
                    lm_head_spec.ggml_type,
                    lm_w,
                    &self.scratch.normed,
                    &mut all_logits[t_idx],
                    vocab,
                    h,
                )?;
            }
        }

        Ok(BatchForwardOutput {
            logits: all_logits,
            total_naive_expert_evals,
            total_unique_experts,
            total_unique_cold_experts,
        })
    }

    fn run_layer(&mut self, layer_id: u16, pos: usize, cache_bias_eps: f32) -> Result<()> {
        self.run_layer_inner(layer_id, pos, cache_bias_eps, false)
    }

    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn run_layer_inner(
        &mut self,
        layer_id: u16,
        pos: usize,
        cache_bias_eps: f32,
        kv_only: bool,
    ) -> Result<()> {
        let dense_tid = TileId::new(layer_id, TileId::DENSE_EXPERT, SliceKind::Dense);
        let h = self.manifest.hidden_size as usize;
        let q_heads = self.manifest.head_count as usize;
        let kv_heads = self.manifest.head_count_kv as usize;
        let head_dim = self.manifest.head_dim as usize;
        let q_dim = q_heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let eps = self.manifest.rms_norm_eps;

        let attn_norm_spec = self
            .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_norm.weight"))?
            .clone();
        let wq_spec = self
            .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_q.weight"))?
            .clone();
        let wk_spec = self
            .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_k.weight"))?
            .clone();
        let wv_spec = self
            .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_v.weight"))?
            .clone();
        let wo_spec = self
            .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_output.weight"))?
            .clone();
        let q_norm_spec = self
            .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_q_norm.weight"))
            .ok()
            .cloned();
        let k_norm_spec = self
            .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_k_norm.weight"))
            .ok()
            .cloned();
        let ffn_norm_spec = self
            .find_tensor(dense_tid, &format!("blk.{layer_id}.ffn_norm.weight"))?
            .clone();
        let is_moe = self.manifest.expert_count > 0;
        let router_spec = if is_moe {
            Some(
                self.find_tensor(dense_tid, &format!("blk.{layer_id}.ffn_gate_inp.weight"))?
                    .clone(),
            )
        } else {
            None
        };
        let dense_ffn_specs = if is_moe {
            None
        } else {
            Some((
                self.find_tensor(dense_tid, &format!("blk.{layer_id}.ffn_gate.weight"))?
                    .clone(),
                self.find_tensor(dense_tid, &format!("blk.{layer_id}.ffn_up.weight"))?
                    .clone(),
                self.find_tensor(dense_tid, &format!("blk.{layer_id}.ffn_down.weight"))?
                    .clone(),
            ))
        };

        // Load & pin dense layer tile during attention + router evaluation.
        let _ = self.vtm.load_to_ram(dense_tid)?;
        self.vtm.pin(dense_tid)?;

        let layer_res = (|| -> Result<Vec<RoutedExpert>> {
            let tile_bytes = self.vtm.load_to_ram(dense_tid)?;

            let attn_norm_w = bytes_to_f32_vec(sub_slice(tile_bytes, &attn_norm_spec)?)?;
            cpu_rms_norm_f32(
                &self.scratch.hidden,
                &attn_norm_w,
                eps,
                &mut self.scratch.normed,
            )?;

            gemv_ggml_bytes(
                wq_spec.ggml_type,
                sub_slice(tile_bytes, &wq_spec)?,
                &self.scratch.normed,
                &mut self.scratch.q,
                q_dim,
                h,
            )?;
            gemv_ggml_bytes(
                wk_spec.ggml_type,
                sub_slice(tile_bytes, &wk_spec)?,
                &self.scratch.normed,
                &mut self.scratch.k,
                kv_dim,
                h,
            )?;
            gemv_ggml_bytes(
                wv_spec.ggml_type,
                sub_slice(tile_bytes, &wv_spec)?,
                &self.scratch.normed,
                &mut self.scratch.v,
                kv_dim,
                h,
            )?;

            if let Some(qn) = &q_norm_spec {
                let qn_w = bytes_to_f32_vec(sub_slice(tile_bytes, qn)?)?;
                apply_head_rms_norm(&mut self.scratch.q, q_heads, head_dim, &qn_w, eps)?;
            }
            if let Some(kn) = &k_norm_spec {
                let kn_w = bytes_to_f32_vec(sub_slice(tile_bytes, kn)?)?;
                apply_head_rms_norm(&mut self.scratch.k, kv_heads, head_dim, &kn_w, eps)?;
            }

            self.rope_table
                .apply_neox(&mut self.scratch.q, q_heads, head_dim, pos)?;
            self.rope_table
                .apply_neox(&mut self.scratch.k, kv_heads, head_dim, pos)?;

            let kv = &mut self.kv_caches[layer_id as usize];
            kv.write(pos, &self.scratch.k, &self.scratch.v)?;
            if kv_only {
                return Ok(Vec::new());
            }
            cpu_gqa_attention_f32(
                &self.scratch.q,
                kv.k_active(),
                kv.v_active(),
                &mut self.scratch.attn_out,
                q_heads,
                kv_heads,
                kv.seq_len(),
                head_dim,
            )?;

            gemv_ggml_bytes(
                wo_spec.ggml_type,
                sub_slice(tile_bytes, &wo_spec)?,
                &self.scratch.attn_out,
                &mut self.scratch.proj_out,
                h,
                q_dim,
            )?;
            for (dst, &src) in self.scratch.hidden.iter_mut().zip(&self.scratch.proj_out) {
                *dst += src;
            }

            // Pre-FFN RMSNorm + Dense FFN or MoE Router Gate logits.
            let ffn_norm_w = bytes_to_f32_vec(sub_slice(tile_bytes, &ffn_norm_spec)?)?;
            cpu_rms_norm_f32(
                &self.scratch.hidden,
                &ffn_norm_w,
                eps,
                &mut self.scratch.normed,
            )?;

            if let Some((gate_spec, up_spec, down_spec)) = &dense_ffn_specs {
                let effn = self.manifest.expert_ffn_dim as usize;
                gemv_ggml_bytes(
                    gate_spec.ggml_type,
                    sub_slice(tile_bytes, gate_spec)?,
                    &self.scratch.normed,
                    &mut self.scratch.gate_buf,
                    effn,
                    h,
                )?;
                gemv_ggml_bytes(
                    up_spec.ggml_type,
                    sub_slice(tile_bytes, up_spec)?,
                    &self.scratch.normed,
                    &mut self.scratch.up_buf,
                    effn,
                    h,
                )?;
                cpu_silu_mul_f32(
                    &self.scratch.gate_buf,
                    &self.scratch.up_buf,
                    &mut self.scratch.swiglu_buf,
                )?;
                gemv_ggml_bytes(
                    down_spec.ggml_type,
                    sub_slice(tile_bytes, down_spec)?,
                    &self.scratch.swiglu_buf,
                    &mut self.scratch.down_buf,
                    h,
                    effn,
                )?;
                for (dst, &src) in self.scratch.hidden.iter_mut().zip(&self.scratch.down_buf) {
                    *dst += src;
                }
                return Ok(Vec::new());
            }

            let router_spec = router_spec
                .as_ref()
                .ok_or_else(|| MoelithError::InvalidFormat("missing router gate".into()))?;
            let n_exp = self.manifest.expert_count as usize;
            gemv_ggml_bytes(
                router_spec.ggml_type,
                sub_slice(tile_bytes, router_spec)?,
                &self.scratch.normed,
                &mut self.scratch.router_logits[..n_exp],
                n_exp,
                h,
            )?;
            softmax_inplace_f32(&mut self.scratch.router_logits[..n_exp]);

            let candidates: Vec<RoutedExpert> = (0..n_exp)
                .map(|e| {
                    let etid = TileId::new(layer_id, e as u16, SliceKind::Base);
                    let tier = match self.vtm.residency(etid) {
                        ResidencyState::ResidentVram | ResidencyState::LoadingToVram => {
                            MemoryTier::Vram
                        }
                        ResidencyState::ResidentRam | ResidencyState::LoadingToRam => {
                            MemoryTier::Ram
                        }
                        ResidencyState::ColdOnDisk => MemoryTier::Nvme,
                    };
                    RoutedExpert {
                        expert_id: e as u16,
                        prob: self.scratch.router_logits[e],
                        tier,
                    }
                })
                .collect();

            let top_k = (self.manifest.expert_used_count as usize).clamp(1, n_exp);
            Ok(select_experts_with_cache_bias(
                &candidates,
                top_k,
                cache_bias_eps,
            ))
        })();

        // Always unpin dense tile before loading routed expert tiles (keeps capped RAM/VRAM free!).
        let _ = self.vtm.unpin(dense_tid);
        let chosen = layer_res?;
        if chosen.is_empty() {
            return Ok(());
        }

        self.run_routed_experts(layer_id, &chosen)
    }

    fn run_routed_experts(&mut self, layer_id: u16, chosen: &[RoutedExpert]) -> Result<()> {
        let h = self.manifest.hidden_size as usize;
        let effn = self.manifest.expert_ffn_dim as usize;
        let weight_sum: f32 = chosen.iter().map(|c| c.prob).sum::<f32>().max(1e-9);

        let expert_tids: Vec<TileId> = chosen
            .iter()
            .map(|c| TileId::new(layer_id, c.expert_id, SliceKind::Base))
            .collect();
        let _ = self.vtm.prefetch_batch_to_ram(&expert_tids)?;

        self.scratch.moe_acc.fill(0.0);
        for (&expert, &etid) in chosen.iter().zip(&expert_tids) {
            let gate_spec = self.find_expert_tensor(etid, "ffn_gate")?.clone();
            let up_spec = self.find_expert_tensor(etid, "ffn_up")?.clone();
            let down_spec = self.find_expert_tensor(etid, "ffn_down")?.clone();

            if self.promote_hot_to_vram {
                // Exercise Tier-0 CUDA VRAM promotion path (best-effort if VRAM slots are tiny).
                let _ = self.vtm.promote_to_vram(etid);
            }
            let tile_bytes = self.vtm.load_to_ram(etid)?;
            gemv_ggml_bytes(
                gate_spec.ggml_type,
                sub_slice(tile_bytes, &gate_spec)?,
                &self.scratch.normed,
                &mut self.scratch.gate_buf,
                effn,
                h,
            )?;
            gemv_ggml_bytes(
                up_spec.ggml_type,
                sub_slice(tile_bytes, &up_spec)?,
                &self.scratch.normed,
                &mut self.scratch.up_buf,
                effn,
                h,
            )?;
            cpu_silu_mul_f32(
                &self.scratch.gate_buf,
                &self.scratch.up_buf,
                &mut self.scratch.swiglu_buf,
            )?;
            gemv_ggml_bytes(
                down_spec.ggml_type,
                sub_slice(tile_bytes, &down_spec)?,
                &self.scratch.swiglu_buf,
                &mut self.scratch.down_buf,
                h,
                effn,
            )?;

            let w = expert.prob / weight_sum;
            for (acc, &val) in self.scratch.moe_acc.iter_mut().zip(&self.scratch.down_buf) {
                *acc += w * val;
            }
        }

        for (dst, &src) in self.scratch.hidden.iter_mut().zip(&self.scratch.moe_acc) {
            *dst += src;
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn forward_token_cuda(
        &mut self,
        token_id: u32,
        pos: usize,
        cache_bias_eps: f32,
        copy_logits_to_host: bool,
        compute_lm_head: bool,
    ) -> Result<u32> {
        let vocab = self.manifest.vocab_size as usize;
        let h = self.manifest.hidden_size as usize;
        if (token_id as usize) >= vocab {
            return Err(MoelithError::InvalidArg(format!(
                "token_id {token_id} out of range for vocab_size {vocab}"
            )));
        }

        // 1. Embedding lookup on Tier-1 RAM (1 row = h * 4 B, ~10 KB) + single H2D into d_hidden.
        let global_tid = TileId::new(TileId::GLOBAL_LAYER, TileId::DENSE_EXPERT, SliceKind::Dense);
        let emb_spec = self.find_tensor(global_tid, "token_embd.weight")?.clone();
        {
            let tile_bytes = self.vtm.load_to_ram(global_tid)?;
            let slice = sub_slice(tile_bytes, &emb_spec)?;
            dequant_ggml_row(
                emb_spec.ggml_type,
                slice,
                token_id as usize,
                h,
                &mut self.scratch.hidden,
            )?;
        }
        {
            // Use VtmEngine's single CUDA stream so H2D embedding upload is strictly ordered
            // before Layer 0 kernels on the same `CUDA_STREAM_NON_BLOCKING` stream.
            // SAFETY: `self.vtm.cuda_stream()` is a valid live CUDA stream (or null).
            let stream = unsafe { CudaStreamHandle::from_raw(self.vtm.cuda_stream()) };
            let gpu = self.cuda_state.as_mut().ok_or_else(|| {
                MoelithError::Unsupported("CUDA forward state not initialized".into())
            })?;
            gpu.d_hidden.copy_from_host(&self.scratch.hidden, stream)?;
        }

        // 2. Transformer layers (GPU-resident via VramTileLease, seamless Tier-1 CPU fallback).
        let n_layers = self.manifest.layer_count;
        for layer_id in 0..n_layers {
            let kv_only = !compute_lm_head && layer_id + 1 == n_layers;
            self.run_layer_cuda(layer_id, pos, cache_bias_eps, kv_only)?;
        }

        if !compute_lm_head {
            return Ok(0);
        }

        // 3. Final RMSNorm + LM Head projection on GPU (if global_tid fits in VRAM & quant supported).
        let out_norm_spec = self.find_tensor(global_tid, "output_norm.weight")?.clone();
        let lm_head_spec = self
            .find_tensor(global_tid, "output.weight")
            .or_else(|_| self.find_tensor(global_tid, "token_embd.weight"))?
            .clone();

        let gpu_lm_supported = out_norm_spec.ggml_type == 0
            && SUPPORTED_CUDA_DEV_GEMV_TYPES.contains(&lm_head_spec.ggml_type);

        if gpu_lm_supported && let Ok(Some(lease)) = self.vtm.lease_vram_tile(global_tid) {
            let gpu = self
                .cuda_state
                .as_mut()
                .ok_or_else(|| MoelithError::Unsupported("CUDA state missing".into()))?;
            // SAFETY: `lease.stream()` is a valid live CUDA stream owned by VtmEngine.
            let stream = unsafe { CudaStreamHandle::from_raw(lease.stream()) };
            let norm_ptr = lease
                .sub_device_ptr(
                    out_norm_spec.offset_in_tile as usize,
                    out_norm_spec.byte_len as usize,
                )?
                .cast::<f32>();
            let lm_ptr = lease.sub_device_ptr(
                lm_head_spec.offset_in_tile as usize,
                lm_head_spec.byte_len as usize,
            )?;
            // SAFETY: Device pointers are bounds-checked sub-slices of pinned `lease`.
            unsafe {
                cuda_rms_norm_f32_dev(
                    &gpu.d_hidden,
                    norm_ptr,
                    self.manifest.rms_norm_eps,
                    &mut gpu.d_normed,
                    h,
                    stream,
                )?;
                cuda_gemv_ggml_dev(
                    lm_head_spec.ggml_type,
                    lm_ptr,
                    &gpu.d_normed,
                    &mut gpu.d_logits,
                    vocab,
                    h,
                    stream,
                )?;
            }
            if copy_logits_to_host {
                gpu.d_logits
                    .copy_to_host(&mut self.scratch.logits, stream)?;
                return Ok(argmax_token(&self.scratch.logits).unwrap_or(0));
            }
            return cuda_argmax_f32_dev(&gpu.d_logits, &mut gpu.d_argmax_idx, vocab, stream);
        }

        // Hybrid fallback: global_tid didn't fit in VRAM or uses non-CUDA-dev quant -> CPU LM head.
        self.cuda_cpu_fallback_ops = self.cuda_cpu_fallback_ops.saturating_add(1);
        {
            // SAFETY: `self.vtm.cuda_stream()` is a valid live CUDA stream (or null).
            let stream = unsafe { CudaStreamHandle::from_raw(self.vtm.cuda_stream()) };
            let gpu = self
                .cuda_state
                .as_ref()
                .ok_or_else(|| MoelithError::Unsupported("CUDA state missing".into()))?;
            gpu.d_hidden
                .copy_to_host(&mut self.scratch.hidden, stream)?;
        }
        let tile_bytes = self.vtm.load_to_ram(global_tid)?;
        let norm_w = bytes_to_f32_vec(sub_slice(tile_bytes, &out_norm_spec)?)?;
        cpu_rms_norm_f32(
            &self.scratch.hidden,
            &norm_w,
            self.manifest.rms_norm_eps,
            &mut self.scratch.normed,
        )?;
        let lm_w = sub_slice(tile_bytes, &lm_head_spec)?;
        gemv_ggml_bytes(
            lm_head_spec.ggml_type,
            lm_w,
            &self.scratch.normed,
            &mut self.scratch.logits,
            vocab,
            h,
        )?;
        Ok(argmax_token(&self.scratch.logits).unwrap_or(0))
    }

    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn run_layer_cuda(
        &mut self,
        layer_id: u16,
        pos: usize,
        cache_bias_eps: f32,
        kv_only: bool,
    ) -> Result<()> {
        let h = self.manifest.hidden_size as usize;
        let q_heads = self.manifest.head_count as usize;
        let kv_heads = self.manifest.head_count_kv as usize;
        let head_dim = self.manifest.head_dim as usize;
        let q_dim = q_heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let eps = self.manifest.rms_norm_eps;

        let dense_tid = TileId::new(layer_id, TileId::DENSE_EXPERT, SliceKind::Dense);
        let attn_norm_spec = self
            .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_norm.weight"))?
            .clone();
        let wq_spec = self
            .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_q.weight"))?
            .clone();
        let wk_spec = self
            .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_k.weight"))?
            .clone();
        let wv_spec = self
            .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_v.weight"))?
            .clone();
        let wo_spec = self
            .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_output.weight"))?
            .clone();
        let ffn_norm_spec = self
            .find_tensor(dense_tid, &format!("blk.{layer_id}.ffn_norm.weight"))?
            .clone();
        let q_norm_spec = self
            .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_q_norm.weight"))
            .ok()
            .cloned();
        let k_norm_spec = self
            .find_tensor(dense_tid, &format!("blk.{layer_id}.attn_k_norm.weight"))
            .ok()
            .cloned();

        let dense_ffn_specs = if self.manifest.expert_count == 0 {
            Some((
                self.find_tensor(dense_tid, &format!("blk.{layer_id}.ffn_gate.weight"))?
                    .clone(),
                self.find_tensor(dense_tid, &format!("blk.{layer_id}.ffn_up.weight"))?
                    .clone(),
                self.find_tensor(dense_tid, &format!("blk.{layer_id}.ffn_down.weight"))?
                    .clone(),
            ))
        } else {
            None
        };
        let router_spec = if self.manifest.expert_count > 0 {
            Some(
                self.find_tensor(dense_tid, &format!("blk.{layer_id}.ffn_gate_inp.weight"))?
                    .clone(),
            )
        } else {
            None
        };

        let all_gpu_supported = attn_norm_spec.ggml_type == 0
            && ffn_norm_spec.ggml_type == 0
            && q_norm_spec.as_ref().is_none_or(|s| s.ggml_type == 0)
            && k_norm_spec.as_ref().is_none_or(|s| s.ggml_type == 0)
            && SUPPORTED_CUDA_DEV_GEMV_TYPES.contains(&wq_spec.ggml_type)
            && SUPPORTED_CUDA_DEV_GEMV_TYPES.contains(&wk_spec.ggml_type)
            && SUPPORTED_CUDA_DEV_GEMV_TYPES.contains(&wv_spec.ggml_type)
            && SUPPORTED_CUDA_DEV_GEMV_TYPES.contains(&wo_spec.ggml_type)
            && dense_ffn_specs.as_ref().is_none_or(|(g, u, d)| {
                SUPPORTED_CUDA_DEV_GEMV_TYPES.contains(&g.ggml_type)
                    && SUPPORTED_CUDA_DEV_GEMV_TYPES.contains(&u.ggml_type)
                    && SUPPORTED_CUDA_DEV_GEMV_TYPES.contains(&d.ggml_type)
            })
            && router_spec
                .as_ref()
                .is_none_or(|r| SUPPORTED_CUDA_DEV_GEMV_TYPES.contains(&r.ggml_type));

        if !all_gpu_supported {
            // Hybrid fallback for unsupported quant types: sync hidden to host, run CPU layer, sync back.
            self.cuda_cpu_fallback_ops = self.cuda_cpu_fallback_ops.saturating_add(1);
            // SAFETY: `self.vtm.cuda_stream()` is a valid live CUDA stream (or null).
            let st = unsafe { CudaStreamHandle::from_raw(self.vtm.cuda_stream()) };
            {
                let gpu = self
                    .cuda_state
                    .as_ref()
                    .ok_or_else(|| MoelithError::Unsupported("CUDA state missing".into()))?;
                gpu.d_hidden.copy_to_host(&mut self.scratch.hidden, st)?;
            }
            self.run_layer_inner(layer_id, pos, cache_bias_eps, kv_only)?;
            if !kv_only {
                let gpu = self
                    .cuda_state
                    .as_mut()
                    .ok_or_else(|| MoelithError::Unsupported("CUDA state missing".into()))?;
                gpu.d_hidden.copy_from_host(&self.scratch.hidden, st)?;
            }
            return Ok(());
        }

        let chosen: Vec<RoutedExpert> = {
            let Some(lease) = self.vtm.lease_vram_tile(dense_tid)? else {
                return Err(MoelithError::Unsupported("VRAM pool unavailable".into()));
            };
            let gpu = self
                .cuda_state
                .as_mut()
                .ok_or_else(|| MoelithError::Unsupported("CUDA state missing".into()))?;
            // SAFETY: `lease.stream()` is a valid live CUDA stream owned by VtmEngine.
            let stream = unsafe { CudaStreamHandle::from_raw(lease.stream()) };

            let attn_norm_ptr = lease
                .sub_device_ptr(
                    attn_norm_spec.offset_in_tile as usize,
                    attn_norm_spec.byte_len as usize,
                )?
                .cast::<f32>();
            let wq_ptr =
                lease.sub_device_ptr(wq_spec.offset_in_tile as usize, wq_spec.byte_len as usize)?;
            let wk_ptr =
                lease.sub_device_ptr(wk_spec.offset_in_tile as usize, wk_spec.byte_len as usize)?;
            let wv_ptr =
                lease.sub_device_ptr(wv_spec.offset_in_tile as usize, wv_spec.byte_len as usize)?;
            let wo_ptr =
                lease.sub_device_ptr(wo_spec.offset_in_tile as usize, wo_spec.byte_len as usize)?;
            let ffn_norm_ptr = lease
                .sub_device_ptr(
                    ffn_norm_spec.offset_in_tile as usize,
                    ffn_norm_spec.byte_len as usize,
                )?
                .cast::<f32>();

            // SAFETY: All sub-device pointers are bounds-checked within pinned `lease`.
            unsafe {
                cuda_rms_norm_f32_dev(
                    &gpu.d_hidden,
                    attn_norm_ptr,
                    eps,
                    &mut gpu.d_normed,
                    h,
                    stream,
                )?;
                cuda_gemv_ggml_dev(
                    wq_spec.ggml_type,
                    wq_ptr,
                    &gpu.d_normed,
                    &mut gpu.d_q,
                    q_dim,
                    h,
                    stream,
                )?;
                cuda_gemv_ggml_dev(
                    wk_spec.ggml_type,
                    wk_ptr,
                    &gpu.d_normed,
                    &mut gpu.d_k,
                    kv_dim,
                    h,
                    stream,
                )?;
                cuda_gemv_ggml_dev(
                    wv_spec.ggml_type,
                    wv_ptr,
                    &gpu.d_normed,
                    &mut gpu.d_v,
                    kv_dim,
                    h,
                    stream,
                )?;
                if let Some(qn) = &q_norm_spec {
                    let qn_ptr = lease
                        .sub_device_ptr(qn.offset_in_tile as usize, qn.byte_len as usize)?
                        .cast::<f32>();
                    cuda_head_rms_norm_f32_dev(
                        &mut gpu.d_q,
                        qn_ptr,
                        eps,
                        q_heads,
                        head_dim,
                        stream,
                    )?;
                }
                if let Some(kn) = &k_norm_spec {
                    let kn_ptr = lease
                        .sub_device_ptr(kn.offset_in_tile as usize, kn.byte_len as usize)?
                        .cast::<f32>();
                    cuda_head_rms_norm_f32_dev(
                        &mut gpu.d_k,
                        kn_ptr,
                        eps,
                        kv_heads,
                        head_dim,
                        stream,
                    )?;
                }
            }

            cuda_rope_neox_f32_dev(
                &mut gpu.d_q,
                &gpu.d_rope_cos,
                &gpu.d_rope_sin,
                pos,
                q_heads,
                head_dim,
                stream,
            )?;
            cuda_rope_neox_f32_dev(
                &mut gpu.d_k,
                &gpu.d_rope_cos,
                &gpu.d_rope_sin,
                pos,
                kv_heads,
                head_dim,
                stream,
            )?;

            let seq_len = gpu.write_kv_from_scratch(layer_id as usize, pos, stream)?;
            if kv_only {
                return Ok(());
            }
            cuda_gqa_attention_f32_dev(
                &gpu.d_q,
                &gpu.d_k_caches[layer_id as usize],
                &gpu.d_v_caches[layer_id as usize],
                &mut gpu.d_attn_out,
                q_heads,
                kv_heads,
                seq_len,
                head_dim,
                stream,
            )?;

            // SAFETY: `wo_ptr` and `ffn_norm_ptr` are bounds-checked within pinned `lease`.
            unsafe {
                cuda_gemv_ggml_dev(
                    wo_spec.ggml_type,
                    wo_ptr,
                    &gpu.d_attn_out,
                    &mut gpu.d_proj_out,
                    h,
                    q_dim,
                    stream,
                )?;
            }
            cuda_axpy_f32_dev(&mut gpu.d_hidden, &gpu.d_proj_out, 1.0, h, stream)?;

            // SAFETY: `ffn_norm_ptr` is bounds-checked within pinned `lease`.
            unsafe {
                cuda_rms_norm_f32_dev(
                    &gpu.d_hidden,
                    ffn_norm_ptr,
                    eps,
                    &mut gpu.d_normed,
                    h,
                    stream,
                )?;
            }

            if let Some((gate_spec, up_spec, down_spec)) = &dense_ffn_specs {
                let effn = self.manifest.expert_ffn_dim as usize;
                let g_ptr = lease.sub_device_ptr(
                    gate_spec.offset_in_tile as usize,
                    gate_spec.byte_len as usize,
                )?;
                let u_ptr = lease
                    .sub_device_ptr(up_spec.offset_in_tile as usize, up_spec.byte_len as usize)?;
                let d_ptr = lease.sub_device_ptr(
                    down_spec.offset_in_tile as usize,
                    down_spec.byte_len as usize,
                )?;
                // SAFETY: Bounds-checked within pinned `lease`.
                unsafe {
                    cuda_gemv_ggml_dev(
                        gate_spec.ggml_type,
                        g_ptr,
                        &gpu.d_normed,
                        &mut gpu.d_gate,
                        effn,
                        h,
                        stream,
                    )?;
                    cuda_gemv_ggml_dev(
                        up_spec.ggml_type,
                        u_ptr,
                        &gpu.d_normed,
                        &mut gpu.d_up,
                        effn,
                        h,
                        stream,
                    )?;
                }
                cuda_silu_mul_f32_dev(&gpu.d_gate, &gpu.d_up, &mut gpu.d_swiglu, effn, stream)?;
                // SAFETY: Bounds-checked within pinned `lease`.
                unsafe {
                    cuda_gemv_ggml_dev(
                        down_spec.ggml_type,
                        d_ptr,
                        &gpu.d_swiglu,
                        &mut gpu.d_down,
                        h,
                        effn,
                        stream,
                    )?;
                }
                cuda_axpy_f32_dev(&mut gpu.d_hidden, &gpu.d_down, 1.0, h, stream)?;
                Vec::new()
            } else {
                let router_spec = router_spec
                    .as_ref()
                    .ok_or_else(|| MoelithError::InvalidFormat("missing router gate".into()))?;
                let n_exp = self.manifest.expert_count as usize;
                let r_ptr = lease.sub_device_ptr(
                    router_spec.offset_in_tile as usize,
                    router_spec.byte_len as usize,
                )?;
                // SAFETY: Bounds-checked within pinned `lease`.
                unsafe {
                    cuda_gemv_ggml_dev(
                        router_spec.ggml_type,
                        r_ptr,
                        &gpu.d_normed,
                        &mut gpu.d_router_logits,
                        n_exp,
                        h,
                        stream,
                    )?;
                }
                gpu.d_router_logits
                    .copy_to_host(&mut self.scratch.router_logits[..n_exp], stream)?;
                softmax_inplace_f32(&mut self.scratch.router_logits[..n_exp]);
                // Drop `lease` before querying `self.vtm.residency` for experts.
                drop(lease);

                let candidates: Vec<RoutedExpert> = (0..n_exp)
                    .map(|e| {
                        let etid = TileId::new(layer_id, e as u16, SliceKind::Base);
                        let tier = match self.vtm.residency(etid) {
                            ResidencyState::ResidentVram | ResidencyState::LoadingToVram => {
                                MemoryTier::Vram
                            }
                            ResidencyState::ResidentRam | ResidencyState::LoadingToRam => {
                                MemoryTier::Ram
                            }
                            ResidencyState::ColdOnDisk => MemoryTier::Nvme,
                        };
                        RoutedExpert {
                            expert_id: e as u16,
                            prob: self.scratch.router_logits[e],
                            tier,
                        }
                    })
                    .collect();

                let top_k = (self.manifest.expert_used_count as usize).clamp(1, n_exp);
                select_experts_with_cache_bias(&candidates, top_k, cache_bias_eps)
            }
        };

        if chosen.is_empty() {
            return Ok(());
        }
        self.run_routed_experts_cuda(layer_id, &chosen)
    }

    #[allow(clippy::too_many_lines)]
    fn run_routed_experts_cuda(&mut self, layer_id: u16, chosen: &[RoutedExpert]) -> Result<()> {
        let h = self.manifest.hidden_size as usize;
        let effn = self.manifest.expert_ffn_dim as usize;
        let weight_sum: f32 = chosen.iter().map(|c| c.prob).sum::<f32>().max(1e-9);

        let expert_tids: Vec<TileId> = chosen
            .iter()
            .map(|c| TileId::new(layer_id, c.expert_id, SliceKind::Base))
            .collect();
        let _ = self.vtm.prefetch_batch_to_ram(&expert_tids)?;

        let mut synced_normed_to_host = false;
        for (&expert, &etid) in chosen.iter().zip(&expert_tids) {
            let gate_spec = self.find_expert_tensor(etid, "ffn_gate")?.clone();
            let up_spec = self.find_expert_tensor(etid, "ffn_up")?.clone();
            let down_spec = self.find_expert_tensor(etid, "ffn_down")?.clone();
            let w = expert.prob / weight_sum;

            let exp_gpu_supported = SUPPORTED_CUDA_DEV_GEMV_TYPES.contains(&gate_spec.ggml_type)
                && SUPPORTED_CUDA_DEV_GEMV_TYPES.contains(&up_spec.ggml_type)
                && SUPPORTED_CUDA_DEV_GEMV_TYPES.contains(&down_spec.ggml_type);

            if exp_gpu_supported && let Ok(Some(lease)) = self.vtm.lease_vram_tile(etid) {
                let gpu = self
                    .cuda_state
                    .as_mut()
                    .ok_or_else(|| MoelithError::Unsupported("CUDA state missing".into()))?;
                // SAFETY: `lease.stream()` is a valid live CUDA stream owned by VtmEngine.
                let stream = unsafe { CudaStreamHandle::from_raw(lease.stream()) };
                let g_ptr = lease.sub_device_ptr(
                    gate_spec.offset_in_tile as usize,
                    gate_spec.byte_len as usize,
                )?;
                let u_ptr = lease
                    .sub_device_ptr(up_spec.offset_in_tile as usize, up_spec.byte_len as usize)?;
                let d_ptr = lease.sub_device_ptr(
                    down_spec.offset_in_tile as usize,
                    down_spec.byte_len as usize,
                )?;
                // SAFETY: Sub-device pointers are bounds-checked within pinned `lease`.
                unsafe {
                    cuda_gemv_ggml_dev(
                        gate_spec.ggml_type,
                        g_ptr,
                        &gpu.d_normed,
                        &mut gpu.d_gate,
                        effn,
                        h,
                        stream,
                    )?;
                    cuda_gemv_ggml_dev(
                        up_spec.ggml_type,
                        u_ptr,
                        &gpu.d_normed,
                        &mut gpu.d_up,
                        effn,
                        h,
                        stream,
                    )?;
                }
                cuda_silu_mul_f32_dev(&gpu.d_gate, &gpu.d_up, &mut gpu.d_swiglu, effn, stream)?;
                // SAFETY: Sub-device pointers are bounds-checked within pinned `lease`.
                unsafe {
                    cuda_gemv_ggml_dev(
                        down_spec.ggml_type,
                        d_ptr,
                        &gpu.d_swiglu,
                        &mut gpu.d_down,
                        h,
                        effn,
                        stream,
                    )?;
                }
                cuda_axpy_f32_dev(&mut gpu.d_hidden, &gpu.d_down, w, h, stream)?;
                continue;
            }

            // Hybrid Tier-1 CPU fallback when VRAM is full/pinned or quant unsupported on GPU.
            self.cuda_cpu_fallback_ops = self.cuda_cpu_fallback_ops.saturating_add(1);
            // SAFETY: `self.vtm.cuda_stream()` is a valid live CUDA stream (or null).
            let st = unsafe { CudaStreamHandle::from_raw(self.vtm.cuda_stream()) };
            if !synced_normed_to_host {
                let gpu = self
                    .cuda_state
                    .as_ref()
                    .ok_or_else(|| MoelithError::Unsupported("CUDA state missing".into()))?;
                gpu.d_normed.copy_to_host(&mut self.scratch.normed, st)?;
                synced_normed_to_host = true;
            }
            let tile_bytes = self.vtm.load_to_ram(etid)?;
            gemv_ggml_bytes(
                gate_spec.ggml_type,
                sub_slice(tile_bytes, &gate_spec)?,
                &self.scratch.normed,
                &mut self.scratch.gate_buf,
                effn,
                h,
            )?;
            gemv_ggml_bytes(
                up_spec.ggml_type,
                sub_slice(tile_bytes, &up_spec)?,
                &self.scratch.normed,
                &mut self.scratch.up_buf,
                effn,
                h,
            )?;
            cpu_silu_mul_f32(
                &self.scratch.gate_buf,
                &self.scratch.up_buf,
                &mut self.scratch.swiglu_buf,
            )?;
            gemv_ggml_bytes(
                down_spec.ggml_type,
                sub_slice(tile_bytes, &down_spec)?,
                &self.scratch.swiglu_buf,
                &mut self.scratch.down_buf,
                h,
                effn,
            )?;
            let gpu = self
                .cuda_state
                .as_mut()
                .ok_or_else(|| MoelithError::Unsupported("CUDA state missing".into()))?;
            gpu.d_down.copy_from_host(&self.scratch.down_buf, st)?;
            cuda_axpy_f32_dev(&mut gpu.d_hidden, &gpu.d_down, w, h, st)?;
        }
        Ok(())
    }

    fn find_tensor(&self, tile: TileId, exact_name: &str) -> Result<&ManifestSubTensor> {
        let list = self.tile_tensors.get(&tile).ok_or_else(|| {
            MoelithError::InvalidFormat(format!("missing tile {tile:?} in manifest"))
        })?;
        list.iter()
            .find(|t| t.name == exact_name)
            .ok_or_else(|| MoelithError::InvalidFormat(format!("missing tensor '{exact_name}'")))
    }

    fn find_expert_tensor(&self, tile: TileId, substr: &str) -> Result<&ManifestSubTensor> {
        let list = self
            .tile_tensors
            .get(&tile)
            .ok_or_else(|| MoelithError::InvalidFormat(format!("missing expert tile {tile:?}")))?;
        list.iter()
            .find(|t| t.name.contains(substr))
            .ok_or_else(|| {
                MoelithError::InvalidFormat(format!(
                    "missing expert tensor matching '{substr}' in tile {tile:?}"
                ))
            })
    }
}

/// Greedy argmax token selection over a logits slice.
pub fn argmax_token(logits: &[f32]) -> Option<u32> {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(idx, _)| idx as u32)
}

fn sub_slice<'a>(tile_bytes: &'a [u8], spec: &ManifestSubTensor) -> Result<&'a [u8]> {
    let start = usize::try_from(spec.offset_in_tile)
        .map_err(|_| MoelithError::InvalidFormat("sub-tensor offset overflow".into()))?;
    let len = usize::try_from(spec.byte_len)
        .map_err(|_| MoelithError::InvalidFormat("sub-tensor byte_len overflow".into()))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| MoelithError::InvalidFormat("sub-tensor end overflow".into()))?;
    if end > tile_bytes.len() {
        return Err(MoelithError::InvalidFormat(format!(
            "sub-tensor '{}' range {}..{} exceeds tile length {}",
            spec.name,
            start,
            end,
            tile_bytes.len()
        )));
    }
    Ok(&tile_bytes[start..end])
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Result<std::borrow::Cow<'_, [f32]>> {
    bytes_as_f32_cow(bytes)
}

fn apply_head_rms_norm(
    buf: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) -> Result<()> {
    let mut tmp = vec![0.0f32; head_dim];
    for h in 0..n_heads {
        let slice = &mut buf[h * head_dim..(h + 1) * head_dim];
        cpu_rms_norm_f32(slice, weight, eps, &mut tmp)?;
        slice.copy_from_slice(&tmp);
    }
    Ok(())
}
