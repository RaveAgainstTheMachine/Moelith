//! Phase 1 Single-Token `MoE` Forward Pass orchestrating `moelith-vtm`, `moelith-router`,
//! `moelith-kv`, and `moelith-kernels` over RFC-0001 `.mlt` containers.

use std::collections::HashMap;
use std::path::Path;

use moelith_core::{MemoryTier, MoelithError, Result, SliceKind, TileId};
use moelith_format::{ManifestSubTensor, MltManifest};
use moelith_kernels::{
    cpu_gqa_attention_f32, cpu_rms_norm_f32, cpu_rope_f32, cpu_silu_mul_f32, dequant_ggml_row,
    gemv_ggml_bytes, softmax_inplace_f32,
};
use moelith_kv::LayerKvCache;
use moelith_router::{RoutedExpert, select_experts_with_cache_bias};
use moelith_vtm::{ResidencyState, VirtualTensorPager, VtmConfig, VtmEngine, VtmStats};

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

/// Full single-token `MoE` transformer forward engine backed by 3-tier `VtmEngine`.
#[derive(Debug)]
pub struct MoeForwardEngine {
    vtm: VtmEngine,
    manifest: MltManifest,
    tile_tensors: HashMap<TileId, Vec<ManifestSubTensor>>,
    kv_caches: Vec<LayerKvCache>,
    scratch: ScratchBuffers,
    promote_hot_to_vram: bool,
}

impl MoeForwardEngine {
    /// Opens a `.mlt` model and initializes `VtmEngine`, KV caches, and scratch buffers.
    pub fn open(path: impl AsRef<Path>, vtm_cfg: VtmConfig, max_seq_len: usize) -> Result<Self> {
        let vtm = VtmEngine::open(path, vtm_cfg)?;
        let manifest: MltManifest = serde_json::from_str(&vtm.index().manifest_json)
            .map_err(|e| MoelithError::InvalidFormat(format!("invalid .mlt manifest json: {e}")))?;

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

        let kv_caches = (0..manifest.layer_count)
            .map(|_| {
                LayerKvCache::new(
                    manifest.head_count_kv as usize,
                    manifest.head_dim as usize,
                    max_seq_len.max(1),
                )
            })
            .collect();

        let scratch = ScratchBuffers::new(&manifest);
        let promote_hot_to_vram = vtm.stats().cuda_active;

        Ok(Self {
            vtm,
            manifest,
            tile_tensors,
            kv_caches,
            scratch,
            promote_hot_to_vram,
        })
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
    }

    /// Executes one full autoregressive `MoE` forward pass for `token_id` at sequence `pos`
    /// and returns a slice of `[vocab_size]` output logits.
    pub fn forward_token(
        &mut self,
        token_id: u32,
        pos: usize,
        cache_bias_eps: f32,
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
            self.run_layer(layer_id, pos, cache_bias_eps)?;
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

    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn run_layer(&mut self, layer_id: u16, pos: usize, cache_bias_eps: f32) -> Result<()> {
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

            cpu_rope_f32(
                &mut self.scratch.q,
                q_heads,
                head_dim,
                pos as u32,
                self.manifest.rope_freq_base,
            )?;
            cpu_rope_f32(
                &mut self.scratch.k,
                kv_heads,
                head_dim,
                pos as u32,
                self.manifest.rope_freq_base,
            )?;

            let kv = &mut self.kv_caches[layer_id as usize];
            kv.write(pos, &self.scratch.k, &self.scratch.v);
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

fn bytes_to_f32_vec(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(MoelithError::InvalidFormat(
            "F32 tensor byte len not multiple of 4".into(),
        ));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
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
