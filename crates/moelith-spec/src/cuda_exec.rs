//! Persistent GPU-resident activation scratch and per-layer CUDA KV cache (`v0.6.0`).
//!
//! Allocated once in `MoeForwardEngine::open_with_backend` so token-level decode performs
//! zero per-token `cudaMalloc`/`cudaFree` and zero host-bounce weight copies.

use moelith_core::{MoelithError, Result};
use moelith_format::MltManifest;
use moelith_kernels::cuda_dev::{CudaDeviceBuf, CudaStreamHandle, cuda_stream_sync};

/// Persistent GPU scratch buffers + GPU KV caches + precomputed GPU `RoPE` tables.
#[derive(Debug)]
pub struct CudaForwardState {
    pub d_hidden: CudaDeviceBuf<f32>,
    pub d_normed: CudaDeviceBuf<f32>,
    pub d_q: CudaDeviceBuf<f32>,
    pub d_k: CudaDeviceBuf<f32>,
    pub d_v: CudaDeviceBuf<f32>,
    pub d_attn_out: CudaDeviceBuf<f32>,
    pub d_proj_out: CudaDeviceBuf<f32>,
    pub d_gate: CudaDeviceBuf<f32>,
    pub d_up: CudaDeviceBuf<f32>,
    pub d_swiglu: CudaDeviceBuf<f32>,
    pub d_down: CudaDeviceBuf<f32>,
    pub d_router_logits: CudaDeviceBuf<f32>,
    pub d_logits: CudaDeviceBuf<f32>,
    pub d_argmax_idx: CudaDeviceBuf<u32>,
    pub d_rope_cos: CudaDeviceBuf<f32>,
    pub d_rope_sin: CudaDeviceBuf<f32>,
    pub d_k_caches: Vec<CudaDeviceBuf<f32>>,
    pub d_v_caches: Vec<CudaDeviceBuf<f32>>,
    pub kv_seq_lens: Vec<usize>,
    pub max_seq_len: usize,
    pub kv_stride: usize,
}

impl CudaForwardState {
    /// Preallocates all persistent GPU scratch and KV buffers for `manifest` and uploads
    /// `rope_cos` / `rope_sin` once.
    #[allow(clippy::similar_names)]
    pub fn new(
        manifest: &MltManifest,
        max_seq_len: usize,
        rope_cos: &[f32],
        rope_sin: &[f32],
    ) -> Result<Self> {
        let h = manifest.hidden_size as usize;
        let q_dim = (manifest.head_count as usize) * (manifest.head_dim as usize);
        let kv_dim = (manifest.head_count_kv as usize) * (manifest.head_dim as usize);
        let effn = (manifest.expert_ffn_dim as usize).max(1);
        let n_exp = (manifest.expert_count as usize).max(1);
        let vocab = manifest.vocab_size as usize;
        let n_layers = manifest.layer_count as usize;
        let capped_seq = max_seq_len.max(1);

        let stream = CudaStreamHandle::default_stream();
        let mut d_rope_cos = CudaDeviceBuf::alloc(rope_cos.len().max(1))?;
        let mut d_rope_sin = CudaDeviceBuf::alloc(rope_sin.len().max(1))?;
        d_rope_cos.copy_from_host(rope_cos, stream)?;
        d_rope_sin.copy_from_host(rope_sin, stream)?;
        cuda_stream_sync(stream)?;

        let mut d_k_caches = Vec::with_capacity(n_layers);
        let mut d_v_caches = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            d_k_caches.push(CudaDeviceBuf::alloc(capped_seq * kv_dim)?);
            d_v_caches.push(CudaDeviceBuf::alloc(capped_seq * kv_dim)?);
        }

        Ok(Self {
            d_hidden: CudaDeviceBuf::alloc(h)?,
            d_normed: CudaDeviceBuf::alloc(h)?,
            d_q: CudaDeviceBuf::alloc(q_dim)?,
            d_k: CudaDeviceBuf::alloc(kv_dim)?,
            d_v: CudaDeviceBuf::alloc(kv_dim)?,
            d_attn_out: CudaDeviceBuf::alloc(q_dim)?,
            d_proj_out: CudaDeviceBuf::alloc(h)?,
            d_gate: CudaDeviceBuf::alloc(effn)?,
            d_up: CudaDeviceBuf::alloc(effn)?,
            d_swiglu: CudaDeviceBuf::alloc(effn)?,
            d_down: CudaDeviceBuf::alloc(h)?,
            d_router_logits: CudaDeviceBuf::alloc(n_exp)?,
            d_logits: CudaDeviceBuf::alloc(vocab)?,
            d_argmax_idx: CudaDeviceBuf::alloc(1)?,
            d_rope_cos,
            d_rope_sin,
            d_k_caches,
            d_v_caches,
            kv_seq_lens: vec![0; n_layers],
            max_seq_len: capped_seq,
            kv_stride: kv_dim,
        })
    }

    pub fn reset_kv(&mut self) {
        self.kv_seq_lens.fill(0);
    }

    pub fn truncate_kv(&mut self, new_seq_len: usize) {
        for s in &mut self.kv_seq_lens {
            if new_seq_len < *s {
                *s = new_seq_len;
            }
        }
    }

    /// Writes `d_k` and `d_v` into `layer_id`'s GPU KV cache at `pos` via D2D copy,
    /// enforcing the same hard context limit as CPU `LayerKvCache`.
    pub fn write_kv_from_scratch(
        &mut self,
        layer_id: usize,
        pos: usize,
        stream: CudaStreamHandle,
    ) -> Result<usize> {
        if pos >= self.max_seq_len {
            return Err(MoelithError::InvalidArg(format!(
                "CUDA KV cache context length exceeded: pos={pos} >= max_seq_len={}",
                self.max_seq_len
            )));
        }
        let off = pos * self.kv_stride;
        self.d_k_caches[layer_id].copy_from_device_at(off, &self.d_k, self.kv_stride, stream)?;
        self.d_v_caches[layer_id].copy_from_device_at(off, &self.d_v, self.kv_stride, stream)?;
        if pos + 1 > self.kv_seq_lens[layer_id] {
            self.kv_seq_lens[layer_id] = pos + 1;
        }
        Ok(self.kv_seq_lens[layer_id])
    }
}
