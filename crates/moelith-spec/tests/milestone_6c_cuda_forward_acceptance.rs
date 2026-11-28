//! Independent zero-mock acceptance tests for Phase 6 (`v0.6.0`) GPU-resident CUDA forward
//! pass, `ComputeBackend`, and hybrid VRAM-capped execution (`AGENTS.md` §3 & §4).

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use moelith_core::{MoelithError, align_up};
use moelith_format::{PackOptions, pack_gguf_to_mlt, verify_mlt_file};
use moelith_kernels::{has_cuda_kernels, max_abs_err};
use moelith_router::CalibrationConfig;
use moelith_spec::{
    ComputeBackend, MoeForwardEngine, QuantPlacementSummary, argmax_token, kl_divergence_logits,
};
use moelith_vtm::{TierBudgets, VtmConfig};

struct GgufTensorSpec {
    name: String,
    dims: Vec<u64>,
    ggml_type: u32,
    data: Vec<u8>,
}

fn write_gguf_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
    write_gguf_string(buf, key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_string(buf, val);
}

fn write_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
    write_gguf_string(buf, key);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn write_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
    write_gguf_string(buf, key);
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn f32_vec_bytes(len: usize, seed: usize, scale: f32, bias: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for i in 0..len {
        let angle = ((i.wrapping_mul(17).wrapping_add(seed.wrapping_mul(31))) as f32) * 0.13;
        let val = bias + scale * angle.sin();
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

fn q4_k_bytes(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
    assert!(cols.is_multiple_of(256));
    let bpr = cols / 256;
    let mut buf = vec![0u8; rows * bpr * 144];
    let d_choices: [u16; 4] = [0x3000, 0x2C00, 0x2E00, 0xAC00];
    let dmin_choices: [u16; 4] = [0x2C00, 0x2800, 0x2A00, 0x3000];
    for r in 0..rows {
        for b in 0..bpr {
            let off = (r * bpr + b) * 144;
            let d_bits = d_choices[(r + b + seed) % d_choices.len()];
            let dmin_bits = dmin_choices[(r * 3 + b + seed) % dmin_choices.len()];
            buf[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
            buf[off + 2..off + 4].copy_from_slice(&dmin_bits.to_le_bytes());
            for s in 0..12 {
                buf[off + 4 + s] = ((r * 11 + b * 5 + seed * 7 + s * 3) & 0xFF) as u8;
            }
            for q in 0..128 {
                buf[off + 16 + q] = ((r * 17 + b * 13 + seed * 19 + q) & 0xFF) as u8;
            }
        }
    }
    buf
}

fn q6_k_bytes(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
    assert!(cols.is_multiple_of(256));
    let bpr = cols / 256;
    let mut buf = vec![0u8; rows * bpr * 210];
    let d_choices: [u16; 4] = [0x2800, 0x2400, 0xA800, 0x2A00];
    for r in 0..rows {
        for b in 0..bpr {
            let off = (r * bpr + b) * 210;
            for i in 0..128 {
                buf[off + i] = ((r * 23 + b * 19 + seed * 11 + i * 5) & 0xFF) as u8;
            }
            for i in 0..64 {
                buf[off + 128 + i] = ((r * 13 + b * 7 + seed * 17 + i * 9) & 0xFF) as u8;
            }
            for i in 0..16 {
                let raw = ((r * 5 + b * 3 + seed * 7 + i * 11) % 33) as i8 - 16;
                buf[off + 192 + i] = raw.to_ne_bytes()[0];
            }
            let d_bits = d_choices[(r + b + seed) % d_choices.len()];
            buf[off + 208..off + 210].copy_from_slice(&d_bits.to_le_bytes());
        }
    }
    buf
}

const HIDDEN: usize = 256;
const HEAD_COUNT: usize = 8;
const HEAD_COUNT_KV: usize = 4;
const HEAD_DIM: usize = 64;
const Q_DIM: usize = HEAD_COUNT * HEAD_DIM;
const KV_DIM: usize = HEAD_COUNT_KV * HEAD_DIM;
const EXPERT_COUNT: usize = 4;
const EXPERT_USED: usize = 2;
const EXPERT_FFN: usize = 256;
const VOCAB: usize = 64;
const LAYERS: usize = 2;

fn push_layer_tensors(tensors: &mut Vec<GgufTensorSpec>, layer: usize) {
    let base_seed = (layer + 1) * 100;
    let specs = [
        (
            "attn_norm.weight",
            vec![HIDDEN as u64],
            0,
            f32_vec_bytes(HIDDEN, base_seed + 1, 0.12, 0.98),
        ),
        (
            "attn_q.weight",
            vec![HIDDEN as u64, Q_DIM as u64],
            12,
            q4_k_bytes(Q_DIM, HIDDEN, base_seed + 2),
        ),
        (
            "attn_k.weight",
            vec![HIDDEN as u64, KV_DIM as u64],
            12,
            q4_k_bytes(KV_DIM, HIDDEN, base_seed + 3),
        ),
        (
            "attn_v.weight",
            vec![HIDDEN as u64, KV_DIM as u64],
            14,
            q6_k_bytes(KV_DIM, HIDDEN, base_seed + 4),
        ),
        (
            "attn_output.weight",
            vec![Q_DIM as u64, HIDDEN as u64],
            12,
            q4_k_bytes(HIDDEN, Q_DIM, base_seed + 5),
        ),
        (
            "attn_q_norm.weight",
            vec![HEAD_DIM as u64],
            0,
            f32_vec_bytes(HEAD_DIM, base_seed + 6, 0.10, 1.0),
        ),
        (
            "attn_k_norm.weight",
            vec![HEAD_DIM as u64],
            0,
            f32_vec_bytes(HEAD_DIM, base_seed + 7, 0.10, 1.0),
        ),
        (
            "ffn_norm.weight",
            vec![HIDDEN as u64],
            0,
            f32_vec_bytes(HIDDEN, base_seed + 8, 0.12, 0.96),
        ),
        (
            "ffn_gate_inp.weight",
            vec![HIDDEN as u64, EXPERT_COUNT as u64],
            0,
            f32_vec_bytes(HIDDEN * EXPERT_COUNT, base_seed + 9, 0.25, 0.03),
        ),
        (
            "ffn_gate_exps.weight",
            vec![HIDDEN as u64, EXPERT_FFN as u64, EXPERT_COUNT as u64],
            12,
            q4_k_bytes(EXPERT_FFN * EXPERT_COUNT, HIDDEN, base_seed + 10),
        ),
        (
            "ffn_up_exps.weight",
            vec![HIDDEN as u64, EXPERT_FFN as u64, EXPERT_COUNT as u64],
            12,
            q4_k_bytes(EXPERT_FFN * EXPERT_COUNT, HIDDEN, base_seed + 11),
        ),
        (
            "ffn_down_exps.weight",
            vec![EXPERT_FFN as u64, HIDDEN as u64, EXPERT_COUNT as u64],
            14,
            q6_k_bytes(HIDDEN * EXPERT_COUNT, EXPERT_FFN, base_seed + 12),
        ),
    ];
    for (suffix, dims, ggml_type, data) in specs {
        tensors.push(GgufTensorSpec {
            name: format!("blk.{layer}.{suffix}"),
            dims,
            ggml_type,
            data,
        });
    }
}

fn build_mixed_quant_qwen3_moe_tensors() -> Vec<GgufTensorSpec> {
    let mut tensors = vec![
        GgufTensorSpec {
            name: "token_embd.weight".to_owned(),
            dims: vec![HIDDEN as u64, VOCAB as u64],
            ggml_type: 0,
            data: f32_vec_bytes(HIDDEN * VOCAB, 1, 0.25, 0.02),
        },
        GgufTensorSpec {
            name: "output_norm.weight".to_owned(),
            dims: vec![HIDDEN as u64],
            ggml_type: 0,
            data: f32_vec_bytes(HIDDEN, 2, 0.15, 0.95),
        },
        GgufTensorSpec {
            name: "output.weight".to_owned(),
            dims: vec![HIDDEN as u64, VOCAB as u64],
            ggml_type: 14,
            data: q6_k_bytes(VOCAB, HIDDEN, 3),
        },
    ];
    for layer in 0..LAYERS {
        push_layer_tensors(&mut tensors, layer);
    }
    tensors
}

fn build_mixed_quant_qwen3_moe_gguf(path: &Path) {
    let tensors = build_mixed_quant_qwen3_moe_tensors();
    let alignment: u32 = 32;
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&10u64.to_le_bytes());

    write_kv_str(&mut header, "general.architecture", "qwen3moe");
    write_kv_u32(&mut header, "general.alignment", alignment);
    write_kv_u32(&mut header, "qwen3moe.embedding_length", HIDDEN as u32);
    write_kv_u32(
        &mut header,
        "qwen3moe.attention.head_count",
        HEAD_COUNT as u32,
    );
    write_kv_u32(
        &mut header,
        "qwen3moe.attention.head_count_kv",
        HEAD_COUNT_KV as u32,
    );
    write_kv_u32(
        &mut header,
        "qwen3moe.attention.key_length",
        HEAD_DIM as u32,
    );
    write_kv_u32(
        &mut header,
        "qwen3moe.expert_used_count",
        EXPERT_USED as u32,
    );
    write_kv_u32(
        &mut header,
        "qwen3moe.expert_feed_forward_length",
        EXPERT_FFN as u32,
    );
    write_kv_f32(&mut header, "qwen3moe.rope.freq_base", 10_000.0);
    write_kv_f32(
        &mut header,
        "qwen3moe.attention.layer_norm_rms_epsilon",
        1e-6,
    );

    let align = u64::from(alignment);
    let mut rel_offset = 0u64;
    let mut rel_offsets = Vec::with_capacity(tensors.len());
    for t in &tensors {
        write_gguf_string(&mut header, &t.name);
        header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            header.extend_from_slice(&d.to_le_bytes());
        }
        header.extend_from_slice(&t.ggml_type.to_le_bytes());
        header.extend_from_slice(&rel_offset.to_le_bytes());
        rel_offsets.push(rel_offset);
        rel_offset = align_up(rel_offset + t.data.len() as u64, align).expect("offset align");
    }

    let data_offset = align_up(header.len() as u64, align).expect("data_offset align");
    header.resize(data_offset as usize, 0);

    let mut file = File::create(path).expect("create temp qwen3moe gguf");
    file.write_all(&header).expect("write gguf header");

    let mut cursor = 0u64;
    for (t, &off) in tensors.iter().zip(&rel_offsets) {
        if off > cursor {
            let pad = vec![0u8; (off - cursor) as usize];
            file.write_all(&pad).expect("write gguf pad");
            cursor = off;
        }
        file.write_all(&t.data).expect("write gguf tensor data");
        cursor += t.data.len() as u64;
    }
    file.flush().expect("flush gguf");
}

#[test]
fn compute_backend_parse_and_resolve_contract() {
    assert_eq!(ComputeBackend::parse("auto").unwrap(), ComputeBackend::Auto);
    assert_eq!(ComputeBackend::parse("AUTO").unwrap(), ComputeBackend::Auto);
    assert_eq!(ComputeBackend::parse(" cpu ").unwrap(), ComputeBackend::Cpu);
    assert_eq!(ComputeBackend::parse("cuda").unwrap(), ComputeBackend::Cuda);
    assert_eq!(ComputeBackend::parse("gpu").unwrap(), ComputeBackend::Cuda);

    assert_eq!(ComputeBackend::Auto.as_str(), "auto");
    assert_eq!(ComputeBackend::Cpu.as_str(), "cpu");
    assert_eq!(ComputeBackend::Cuda.as_str(), "cuda");

    for bad in ["", "metal", "tpu", "rocm"] {
        let err = ComputeBackend::parse(bad).expect_err("invalid backend string must fail");
        assert!(matches!(err, MoelithError::InvalidArg(_)));
    }

    assert_eq!(
        ComputeBackend::Cpu.resolve(false, false).unwrap(),
        ComputeBackend::Cpu
    );
    assert_eq!(
        ComputeBackend::Cpu.resolve(true, true).unwrap(),
        ComputeBackend::Cpu
    );
    assert_eq!(
        ComputeBackend::Auto.resolve(false, true).unwrap(),
        ComputeBackend::Cpu
    );
    assert_eq!(
        ComputeBackend::Auto.resolve(true, false).unwrap(),
        ComputeBackend::Cpu
    );
    assert_eq!(
        ComputeBackend::Auto.resolve(true, true).unwrap(),
        ComputeBackend::Cuda
    );
    assert_eq!(
        ComputeBackend::Cuda.resolve(true, true).unwrap(),
        ComputeBackend::Cuda
    );

    assert!(matches!(
        ComputeBackend::Cuda.resolve(false, true),
        Err(MoelithError::Unsupported(_))
    ));
    assert!(matches!(
        ComputeBackend::Cuda.resolve(true, false),
        Err(MoelithError::Unsupported(_))
    ));
}

fn assert_engine_matches_cpu_reference(
    engine: &mut MoeForwardEngine,
    label: &str,
    prompt_tokens: &[u32],
    cpu_logits_seq: &[Vec<f32>],
    cpu_argmax_seq: &[u32],
) {
    assert_eq!(engine.active_backend(), ComputeBackend::Cuda);
    for (pos, &tok) in prompt_tokens.iter().enumerate() {
        let logits = engine
            .forward_token(tok, pos, 0.0)
            .expect("CUDA forward_token");
        let kl = kl_divergence_logits(&cpu_logits_seq[pos], logits);
        let err = max_abs_err(&cpu_logits_seq[pos], logits).expect("max_abs_err");
        assert!(kl < 1e-4, "{label} KL={kl:.6e} >= 1e-4 at pos={pos}");
        assert!(
            err < 1e-3,
            "{label} max_abs_err={err:.6e} >= 1e-3 at pos={pos}"
        );
        assert_eq!(
            argmax_token(logits).expect("argmax"),
            cpu_argmax_seq[pos],
            "{label} argmax mismatch at pos={pos}"
        );
    }
    engine.reset_kv();
    for (pos, &tok) in prompt_tokens.iter().enumerate() {
        let next = engine
            .forward_token_argmax(tok, pos, 0.0)
            .expect("CUDA forward_token_argmax");
        assert_eq!(
            next, cpu_argmax_seq[pos],
            "{label} forward_token_argmax mismatch at pos={pos}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn qwen3_moe_cuda_full_and_capped_hybrid_match_cpu_logits() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("milestone_6c_cuda_forward");
    std::fs::create_dir_all(&dir).expect("create tmpdir");

    let gguf_path = dir.join("qwen3moe_mixed_f32_q4k_q6k.gguf");
    let mlt_path = dir.join("qwen3moe_mixed_f32_q4k_q6k.mlt");
    build_mixed_quant_qwen3_moe_gguf(&gguf_path);

    let summary = pack_gguf_to_mlt(
        &gguf_path,
        &mlt_path,
        PackOptions {
            max_layers: None,
            verify_after_write: true,
        },
    )
    .expect("pack_gguf_to_mlt must succeed");
    assert_eq!(summary.dense_tiles, 3);
    assert_eq!(summary.expert_tiles, LAYERS * EXPERT_COUNT);

    let index = verify_mlt_file(&mlt_path, true).expect("verify packed mixed-quant mlt");
    let max_padded = index
        .tiles
        .iter()
        .map(|t| t.padded_len as usize)
        .max()
        .expect("at least one tile");
    let total_padded: usize = index.tiles.iter().map(|t| t.padded_len as usize).sum();

    let no_vram_err = MoeForwardEngine::open_with_backend(
        &mlt_path,
        VtmConfig {
            budgets: TierBudgets {
                vram_bytes: 0,
                ram_bytes: total_padded * 2,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: false,
            try_mlock: false,
        },
        32,
        ComputeBackend::Cuda,
    )
    .expect_err("ComputeBackend::Cuda with vram_bytes=0 must return Unsupported");
    assert!(matches!(no_vram_err, MoelithError::Unsupported(_)));

    // 1. CPU mode
    let mut cpu_engine = MoeForwardEngine::open_with_backend(
        &mlt_path,
        VtmConfig {
            budgets: TierBudgets {
                vram_bytes: 0,
                ram_bytes: total_padded * 2,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: false,
            try_mlock: false,
        },
        32,
        ComputeBackend::Cpu,
    )
    .expect("open CPU MoeForwardEngine");
    assert_eq!(cpu_engine.active_backend(), ComputeBackend::Cpu);

    let prompt_tokens = [1u32, 7, 19, 31, 45, 12];
    let mut cpu_logits_seq = Vec::with_capacity(prompt_tokens.len());
    let mut cpu_argmax_seq = Vec::with_capacity(prompt_tokens.len());
    for (pos, &tok) in prompt_tokens.iter().enumerate() {
        let logits = cpu_engine
            .forward_token(tok, pos, 0.0)
            .expect("CPU forward_token");
        cpu_logits_seq.push(logits.to_vec());
        cpu_argmax_seq.push(argmax_token(logits).expect("CPU argmax"));
    }
    cpu_engine.reset_kv();
    for (pos, &tok) in prompt_tokens.iter().enumerate() {
        assert_eq!(
            cpu_engine
                .forward_token_argmax(tok, pos, 0.0)
                .expect("CPU argmax"),
            cpu_argmax_seq[pos]
        );
    }

    if !has_cuda_kernels() {
        return;
    }

    // 2. Full-VRAM CUDA mode
    let mut full_cuda = MoeForwardEngine::open_with_backend(
        &mlt_path,
        VtmConfig {
            budgets: TierBudgets {
                vram_bytes: (total_padded * 2).max(16 * 1024 * 1024),
                ram_bytes: total_padded * 2,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: true,
            try_mlock: false,
        },
        32,
        ComputeBackend::Cuda,
    )
    .expect("open full-VRAM CUDA MoeForwardEngine");
    assert!(full_cuda.vtm_stats().cuda_active);
    assert_engine_matches_cpu_reference(
        &mut full_cuda,
        "full CUDA",
        &prompt_tokens,
        &cpu_logits_seq,
        &cpu_argmax_seq,
    );
    assert_eq!(full_cuda.vtm_stats().vram_evictions, 0);

    // 3. Capped-VRAM Hybrid CUDA mode
    let capped_vram = max_padded + 4096;
    assert!(capped_vram < total_padded / 2);
    let mut hybrid_cuda = MoeForwardEngine::open_with_backend(
        &mlt_path,
        VtmConfig {
            budgets: TierBudgets {
                vram_bytes: capped_vram,
                ram_bytes: 3 * max_padded,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: true,
            try_mlock: false,
        },
        32,
        ComputeBackend::Cuda,
    )
    .expect("open capped-VRAM Hybrid CUDA MoeForwardEngine");
    assert_engine_matches_cpu_reference(
        &mut hybrid_cuda,
        "hybrid CUDA",
        &prompt_tokens,
        &cpu_logits_seq,
        &cpu_argmax_seq,
    );
    assert!(hybrid_cuda.vtm_stats().vram_evictions > 0);
    assert!(hybrid_cuda.vtm_stats().ram_evictions > 0);
}

fn require_cuda_if_enforced() -> bool {
    let enforced = std::env::var("MOELITH_REQUIRE_CUDA")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if enforced {
        assert!(
            has_cuda_kernels(),
            "MOELITH_REQUIRE_CUDA=1 set, but CUDA kernels were not compiled"
        );
    }
    has_cuda_kernels()
}

#[allow(clippy::too_many_lines)]
fn verify_prefill_parity_and_edges(
    engine: &mut MoeForwardEngine,
    label: &str,
    prompt_tokens: &[u32],
) {
    assert!(prompt_tokens.len() >= 4);

    // 1. Sequential reference: forward_token_argmax across prompt + 3 decode steps.
    engine.reset_kv();
    let mut seq_next_tok = 0u32;
    for (pos, &tok) in prompt_tokens.iter().enumerate() {
        seq_next_tok = engine
            .forward_token_argmax(tok, pos, 0.0)
            .expect("sequential forward_token_argmax");
    }

    let mut cur_tok = seq_next_tok;
    let mut seq_decode_logits = Vec::with_capacity(3);
    let mut seq_decode_tokens = Vec::with_capacity(3);
    for step in 0..3 {
        let pos = prompt_tokens.len() + step;
        let logits = engine
            .forward_token(cur_tok, pos, 0.0)
            .expect("sequential decode forward_token")
            .to_vec();
        let next = argmax_token(&logits).expect("argmax");
        seq_decode_logits.push(logits);
        seq_decode_tokens.push(next);
        cur_tok = next;
    }

    // 2. prefill_tokens full prompt + 3 decode steps -> must be bit-identical.
    engine.reset_kv();
    let mut visited = Vec::with_capacity(prompt_tokens.len());
    let prefill_next_tok = engine
        .prefill_tokens(prompt_tokens, 0, 0.0, |pos| {
            visited.push(pos);
            true
        })
        .expect("prefill_tokens must succeed")
        .expect("prefill_tokens must not cancel");
    assert_eq!(
        visited,
        (0..prompt_tokens.len()).collect::<Vec<_>>(),
        "{label} on_token positions mismatch"
    );
    assert_eq!(
        prefill_next_tok, seq_next_tok,
        "{label} prefill_tokens argmax mismatch vs sequential"
    );

    cur_tok = prefill_next_tok;
    for step in 0..3 {
        let pos = prompt_tokens.len() + step;
        let logits = engine
            .forward_token(cur_tok, pos, 0.0)
            .expect("post-prefill decode forward_token");
        let got_bits: Vec<u32> = logits.iter().map(|v| v.to_bits()).collect();
        let exp_bits: Vec<u32> = seq_decode_logits[step]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(
            got_bits, exp_bits,
            "{label} post-prefill decode logits not bit-identical at step={step}"
        );
        let next = argmax_token(logits).expect("argmax");
        assert_eq!(
            next, seq_decode_tokens[step],
            "{label} post-prefill decode argmax mismatch at step={step}"
        );
        cur_tok = next;
    }

    // 3. Non-zero start_pos split prefill parity.
    let split = prompt_tokens.len() / 2;
    engine.reset_kv();
    let p1 = engine
        .prefill_tokens(&prompt_tokens[..split], 0, 0.0, |_| true)
        .expect("split prefill part 1");
    assert!(p1.is_some());
    let p2 = engine
        .prefill_tokens(&prompt_tokens[split..], split, 0.0, |_| true)
        .expect("split prefill part 2")
        .expect("split prefill part 2 must return Some");
    assert_eq!(p2, seq_next_tok, "{label} split prefill argmax mismatch");
    let split_logits = engine
        .forward_token(p2, prompt_tokens.len(), 0.0)
        .expect("post-split-prefill decode");
    let split_bits: Vec<u32> = split_logits.iter().map(|v| v.to_bits()).collect();
    let exp0_bits: Vec<u32> = seq_decode_logits[0].iter().map(|v| v.to_bits()).collect();
    assert_eq!(
        split_bits, exp0_bits,
        "{label} post-split-prefill decode logits not bit-identical"
    );

    // 4. Mid-prompt cancellation returns Ok(None) and stops immediately.
    engine.reset_kv();
    let cancel_at = 3usize;
    let mut seen = Vec::new();
    let cancelled = engine
        .prefill_tokens(prompt_tokens, 0, 0.0, |pos| {
            seen.push(pos);
            pos < cancel_at
        })
        .expect("cancelled prefill must return Ok(None)");
    assert!(
        cancelled.is_none(),
        "{label} cancelled prefill must be None"
    );
    assert_eq!(
        seen,
        vec![0, 1, 2, 3],
        "{label} cancel callback must halt before pos=4"
    );

    // 5. Empty tokens and out-of-bounds start_pos + tokens.len() return Err(InvalidArg).
    let empty_err = engine
        .prefill_tokens(&[], 0, 0.0, |_| true)
        .expect_err("empty tokens must fail");
    assert!(matches!(empty_err, MoelithError::InvalidArg(_)));

    let max_seq = engine.max_seq_len();
    let oob_err = engine
        .prefill_tokens(&[1, 2, 3], max_seq - 2, 0.0, |_| true)
        .expect_err("start_pos + len > max_seq_len must fail");
    assert!(matches!(oob_err, MoelithError::InvalidArg(_)));

    let overflow_err = engine
        .prefill_tokens(&[1, 2], usize::MAX, 0.0, |_| true)
        .expect_err("start_pos overflow must fail");
    assert!(matches!(overflow_err, MoelithError::InvalidArg(_)));
}

fn write_gguf_from_tensors(path: &Path, tensors: &[GgufTensorSpec]) {
    let alignment: u32 = 32;
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&10u64.to_le_bytes());

    write_kv_str(&mut header, "general.architecture", "qwen3moe");
    write_kv_u32(&mut header, "general.alignment", alignment);
    write_kv_u32(&mut header, "qwen3moe.embedding_length", HIDDEN as u32);
    write_kv_u32(
        &mut header,
        "qwen3moe.attention.head_count",
        HEAD_COUNT as u32,
    );
    write_kv_u32(
        &mut header,
        "qwen3moe.attention.head_count_kv",
        HEAD_COUNT_KV as u32,
    );
    write_kv_u32(
        &mut header,
        "qwen3moe.attention.key_length",
        HEAD_DIM as u32,
    );
    write_kv_u32(
        &mut header,
        "qwen3moe.expert_used_count",
        EXPERT_USED as u32,
    );
    write_kv_u32(
        &mut header,
        "qwen3moe.expert_feed_forward_length",
        EXPERT_FFN as u32,
    );
    write_kv_f32(&mut header, "qwen3moe.rope.freq_base", 10_000.0);
    write_kv_f32(
        &mut header,
        "qwen3moe.attention.layer_norm_rms_epsilon",
        1e-6,
    );

    let align = u64::from(alignment);
    let mut rel_offset = 0u64;
    let mut rel_offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        write_gguf_string(&mut header, &t.name);
        header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            header.extend_from_slice(&d.to_le_bytes());
        }
        header.extend_from_slice(&t.ggml_type.to_le_bytes());
        header.extend_from_slice(&rel_offset.to_le_bytes());
        rel_offsets.push(rel_offset);
        rel_offset = align_up(rel_offset + t.data.len() as u64, align).expect("offset align");
    }

    let data_offset = align_up(header.len() as u64, align).expect("data_offset align");
    header.resize(data_offset as usize, 0);

    let mut file = File::create(path).expect("create temp gguf");
    file.write_all(&header).expect("write gguf header");

    let mut cursor = 0u64;
    for (t, &off) in tensors.iter().zip(&rel_offsets) {
        if off > cursor {
            let pad = vec![0u8; (off - cursor) as usize];
            file.write_all(&pad).expect("write gguf pad");
            cursor = off;
        }
        file.write_all(&t.data).expect("write gguf tensor data");
        cursor += t.data.len() as u64;
    }
    file.flush().expect("flush gguf");
}

#[test]
#[allow(clippy::too_many_lines)]
fn prefill_tokens_parity_cancellation_and_quant_placement_cpu_and_cuda() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("milestone_6_1_prefill");
    std::fs::create_dir_all(&dir).expect("create tmpdir");

    let gguf_path = dir.join("qwen3moe_prefill.gguf");
    let mlt_path = dir.join("qwen3moe_prefill.mlt");
    build_mixed_quant_qwen3_moe_gguf(&gguf_path);
    pack_gguf_to_mlt(
        &gguf_path,
        &mlt_path,
        PackOptions {
            max_layers: None,
            verify_after_write: true,
        },
    )
    .expect("pack_gguf_to_mlt must succeed");

    let index = verify_mlt_file(&mlt_path, true).expect("verify mlt");
    let total_padded: usize = index.tiles.iter().map(|t| t.padded_len as usize).sum();
    let prompt_tokens = [1u32, 7, 19, 31, 45, 12];

    // 1. CPU backend: QuantPlacementSummary, lookahead_stats preservation, prefill_tokens parity.
    let mut cpu_engine = MoeForwardEngine::open_with_options(
        &mlt_path,
        VtmConfig {
            budgets: TierBudgets {
                vram_bytes: 0,
                ram_bytes: total_padded * 2,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: false,
            try_mlock: false,
        },
        32,
        ComputeBackend::Cpu,
        false,
    )
    .expect("open CPU MoeForwardEngine");
    let cpu_summary = cpu_engine.quant_placement_summary().clone();
    assert!(!cpu_summary.has_cpu_fallback);
    assert_ne!(cpu_summary.entries.len(), 0);
    assert!(cpu_summary.entries.iter().all(|e| e.placement == "cpu"));
    assert_eq!(
        cpu_summary,
        QuantPlacementSummary::from_manifest(cpu_engine.manifest(), ComputeBackend::Cpu)
    );

    let bank = cpu_engine
        .calibrate_probes(&[1, 7, 19, 31], &[1], CalibrationConfig::default())
        .expect("calibrate_probes");
    cpu_engine.set_probe_bank(bank.clone());
    let _ = cpu_engine
        .forward_batch_coalesced(&[1, 7, 19], 0, 0.0, 2)
        .expect("forward_batch_coalesced");
    let cpu_lookahead_before = cpu_engine.lookahead_stats();
    assert!(cpu_lookahead_before.total_actual_experts > 0);

    verify_prefill_parity_and_edges(&mut cpu_engine, "CPU", &prompt_tokens);
    assert_eq!(
        cpu_engine.lookahead_stats(),
        cpu_lookahead_before,
        "prefill_tokens must preserve lookahead_stats on CPU"
    );

    if !require_cuda_if_enforced() {
        return;
    }

    // 2. Full-VRAM CUDA backend with strict_cuda = true:
    //    QuantPlacementSummary reports "cuda", prefill_tokens matches sequential bit-identically,
    //    cuda_cpu_fallback_ops == 0, and lookahead_stats is preserved.
    let mut full_cuda = MoeForwardEngine::open_with_options(
        &mlt_path,
        VtmConfig {
            budgets: TierBudgets {
                vram_bytes: (total_padded * 2).max(16 * 1024 * 1024),
                ram_bytes: total_padded * 2,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: true,
            try_mlock: false,
        },
        32,
        ComputeBackend::Cuda,
        true,
    )
    .expect("open strict full-VRAM CUDA MoeForwardEngine");

    let cuda_summary = full_cuda.quant_placement_summary().clone();
    assert!(!cuda_summary.has_cpu_fallback);
    assert_ne!(cuda_summary.entries.len(), 0);
    assert!(
        cuda_summary.entries.iter().all(|e| e.placement == "cuda"),
        "expected all entries placed on cuda, got {cuda_summary:?}"
    );
    assert_eq!(
        cuda_summary,
        QuantPlacementSummary::from_manifest(full_cuda.manifest(), ComputeBackend::Cuda)
    );

    full_cuda.set_probe_bank(bank);
    let _ = full_cuda
        .forward_batch_coalesced(&[1, 7, 19], 0, 0.0, 2)
        .expect("CUDA engine forward_batch_coalesced");
    let cuda_lookahead_before = full_cuda.lookahead_stats();
    assert!(cuda_lookahead_before.total_actual_experts > 0);

    verify_prefill_parity_and_edges(&mut full_cuda, "full CUDA", &prompt_tokens);
    assert_eq!(
        full_cuda.lookahead_stats(),
        cuda_lookahead_before,
        "prefill_tokens must preserve lookahead_stats on CUDA"
    );
    assert_eq!(
        full_cuda.cuda_cpu_fallback_ops(),
        0,
        "full-VRAM CUDA prefill + decode must incur 0 CPU fallback ops"
    );

    // 3. strict_cuda = true must reject a model containing a cpu_fallback tensor (e.g. F16 norm),
    //    whereas strict_cuda = false loads it and marks the type as "cpu_fallback".
    let mut fallback_tensors = build_mixed_quant_qwen3_moe_tensors();
    for t in &mut fallback_tensors {
        if t.name == "blk.0.attn_norm.weight" {
            t.ggml_type = 1; // F16 norm weight -> cpu_fallback under CUDA
            t.data = vec![0u8; HIDDEN * 2];
        }
    }
    let fb_gguf = dir.join("qwen3moe_f16_norm_fallback.gguf");
    let fb_mlt = dir.join("qwen3moe_f16_norm_fallback.mlt");
    write_gguf_from_tensors(&fb_gguf, &fallback_tensors);
    pack_gguf_to_mlt(
        &fb_gguf,
        &fb_mlt,
        PackOptions {
            max_layers: None,
            verify_after_write: true,
        },
    )
    .expect("pack fallback gguf");

    let fb_vtm_cfg = || VtmConfig {
        budgets: TierBudgets {
            vram_bytes: (total_padded * 2).max(16 * 1024 * 1024),
            ram_bytes: total_padded * 2,
        },
        slot_bytes: None,
        verify_checksums: true,
        enable_cuda: true,
        try_mlock: false,
    };

    let strict_err =
        MoeForwardEngine::open_with_options(&fb_mlt, fb_vtm_cfg(), 32, ComputeBackend::Cuda, true)
            .expect_err("strict_cuda=true must refuse cpu_fallback tensor types");
    assert!(
        matches!(strict_err, MoelithError::Unsupported(ref msg) if msg.contains("strict_cuda")),
        "expected Unsupported(strict_cuda...), got {strict_err:?}"
    );

    let non_strict =
        MoeForwardEngine::open_with_options(&fb_mlt, fb_vtm_cfg(), 32, ComputeBackend::Cuda, false)
            .expect("strict_cuda=false must allow cpu_fallback tensor types");
    let fb_summary = non_strict.quant_placement_summary();
    assert!(fb_summary.has_cpu_fallback);
    assert!(
        fb_summary
            .entries
            .iter()
            .any(|e| e.ggml_type == 1 && e.placement == "cpu_fallback"),
        "expected F16 (type=1) cpu_fallback entry in {fb_summary:?}"
    );
}
