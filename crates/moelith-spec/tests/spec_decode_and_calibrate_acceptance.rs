//! Independent zero-mock acceptance tests for RFC-0003 `.mlt` probe calibration/embedding
//! and RFC-0004 lossless speculative decoding with exact KV rewind (`AGENTS.md` §3 & §4).

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use moelith_core::align_up;
use moelith_format::{
    MLT_FLAG_HAS_PROBES, PackOptions, embed_probes_into_mlt, pack_gguf_to_mlt, verify_mlt_file,
};
use moelith_router::CalibrationConfig;
use moelith_spec::{
    DraftModel, MoeForwardEngine, NgramDraftModel, SpecDecodeConfig, SpeculativeDecoder,
    argmax_token,
};
use moelith_vtm::{TierBudgets, VtmConfig};

struct GgufTensorSpec {
    name: String,
    dims: Vec<u64>,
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

const HIDDEN: usize = 32;
const HEAD_COUNT: usize = 4;
const HEAD_COUNT_KV: usize = 2;
const HEAD_DIM: usize = 8;
const Q_DIM: usize = HEAD_COUNT * HEAD_DIM;
const KV_DIM: usize = HEAD_COUNT_KV * HEAD_DIM;
const EXPERT_COUNT: usize = 6;
const EXPERT_USED: usize = 2;
const EXPERT_FFN: usize = 32;
const VOCAB: usize = 64;
const LAYERS: usize = 2;

fn build_qwen3_moe_tensors() -> Vec<GgufTensorSpec> {
    let mut tensors = vec![
        GgufTensorSpec {
            name: "token_embd.weight".to_owned(),
            dims: vec![HIDDEN as u64, VOCAB as u64],
            data: f32_vec_bytes(HIDDEN * VOCAB, 1, 0.25, 0.02),
        },
        GgufTensorSpec {
            name: "output_norm.weight".to_owned(),
            dims: vec![HIDDEN as u64],
            data: f32_vec_bytes(HIDDEN, 2, 0.15, 0.95),
        },
        GgufTensorSpec {
            name: "output.weight".to_owned(),
            dims: vec![HIDDEN as u64, VOCAB as u64],
            data: f32_vec_bytes(HIDDEN * VOCAB, 3, 0.18, 0.01),
        },
    ];

    for layer in 0..LAYERS {
        let base_seed = (layer + 1) * 100;
        tensors.push(GgufTensorSpec {
            name: format!("blk.{layer}.attn_norm.weight"),
            dims: vec![HIDDEN as u64],
            data: f32_vec_bytes(HIDDEN, base_seed + 1, 0.12, 0.98),
        });
        tensors.push(GgufTensorSpec {
            name: format!("blk.{layer}.attn_q.weight"),
            dims: vec![HIDDEN as u64, Q_DIM as u64],
            data: f32_vec_bytes(HIDDEN * Q_DIM, base_seed + 2, 0.12, 0.0),
        });
        tensors.push(GgufTensorSpec {
            name: format!("blk.{layer}.attn_k.weight"),
            dims: vec![HIDDEN as u64, KV_DIM as u64],
            data: f32_vec_bytes(HIDDEN * KV_DIM, base_seed + 3, 0.12, 0.0),
        });
        tensors.push(GgufTensorSpec {
            name: format!("blk.{layer}.attn_v.weight"),
            dims: vec![HIDDEN as u64, KV_DIM as u64],
            data: f32_vec_bytes(HIDDEN * KV_DIM, base_seed + 4, 0.12, 0.0),
        });
        tensors.push(GgufTensorSpec {
            name: format!("blk.{layer}.attn_output.weight"),
            dims: vec![Q_DIM as u64, HIDDEN as u64],
            data: f32_vec_bytes(Q_DIM * HIDDEN, base_seed + 5, 0.12, 0.0),
        });
        tensors.push(GgufTensorSpec {
            name: format!("blk.{layer}.attn_q_norm.weight"),
            dims: vec![HEAD_DIM as u64],
            data: f32_vec_bytes(HEAD_DIM, base_seed + 6, 0.10, 1.0),
        });
        tensors.push(GgufTensorSpec {
            name: format!("blk.{layer}.attn_k_norm.weight"),
            dims: vec![HEAD_DIM as u64],
            data: f32_vec_bytes(HEAD_DIM, base_seed + 7, 0.10, 1.0),
        });
        tensors.push(GgufTensorSpec {
            name: format!("blk.{layer}.ffn_norm.weight"),
            dims: vec![HIDDEN as u64],
            data: f32_vec_bytes(HIDDEN, base_seed + 8, 0.12, 0.96),
        });
        tensors.push(GgufTensorSpec {
            name: format!("blk.{layer}.ffn_gate_inp.weight"),
            dims: vec![HIDDEN as u64, EXPERT_COUNT as u64],
            data: f32_vec_bytes(HIDDEN * EXPERT_COUNT, base_seed + 9, 0.25, 0.03),
        });
        tensors.push(GgufTensorSpec {
            name: format!("blk.{layer}.ffn_gate_exps.weight"),
            dims: vec![HIDDEN as u64, EXPERT_FFN as u64, EXPERT_COUNT as u64],
            data: f32_vec_bytes(
                HIDDEN * EXPERT_FFN * EXPERT_COUNT,
                base_seed + 10,
                0.14,
                0.01,
            ),
        });
        tensors.push(GgufTensorSpec {
            name: format!("blk.{layer}.ffn_up_exps.weight"),
            dims: vec![HIDDEN as u64, EXPERT_FFN as u64, EXPERT_COUNT as u64],
            data: f32_vec_bytes(
                HIDDEN * EXPERT_FFN * EXPERT_COUNT,
                base_seed + 11,
                0.14,
                -0.01,
            ),
        });
        tensors.push(GgufTensorSpec {
            name: format!("blk.{layer}.ffn_down_exps.weight"),
            dims: vec![EXPERT_FFN as u64, HIDDEN as u64, EXPERT_COUNT as u64],
            data: f32_vec_bytes(
                EXPERT_FFN * HIDDEN * EXPERT_COUNT,
                base_seed + 12,
                0.14,
                0.0,
            ),
        });
    }
    tensors
}

fn build_qwen3_moe_gguf(path: &Path) {
    let tensors = build_qwen3_moe_tensors();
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
        header.extend_from_slice(&0u32.to_le_bytes()); // F32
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

struct AlwaysWrongDraftModel {
    vocab_size: u32,
}

impl DraftModel for AlwaysWrongDraftModel {
    fn draft(&mut self, history: &[u32], k: usize) -> Vec<u32> {
        let last = *history.last().unwrap_or(&0);
        (0..k)
            .map(|i| (last + 1 + (i as u32)) % self.vocab_size)
            .collect()
    }
}

fn prepare_test_mlt(test_name: &str) -> (PathBuf, PathBuf) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("spec_decode_and_calibrate_acceptance")
        .join(test_name);
    std::fs::create_dir_all(&dir).expect("create tmpdir");
    let gguf_path = dir.join("qwen3moe_2l_6e.gguf");
    let mlt_path = dir.join("qwen3moe_2l_6e.mlt");
    build_qwen3_moe_gguf(&gguf_path);
    pack_gguf_to_mlt(
        &gguf_path,
        &mlt_path,
        PackOptions {
            max_layers: None,
            verify_after_write: true,
        },
    )
    .expect("pack_gguf_to_mlt must succeed");
    (dir, mlt_path)
}

fn test_vtm_cfg(mlt_path: &Path) -> VtmConfig {
    let index = verify_mlt_file(mlt_path, true).expect("verify packed .mlt");
    let max_padded = index
        .tiles
        .iter()
        .map(|t| t.padded_len as usize)
        .max()
        .expect("at least one tile");
    VtmConfig {
        budgets: TierBudgets {
            vram_bytes: 4 * max_padded,
            ram_bytes: 8 * max_padded,
        },
        slot_bytes: None,
        verify_checksums: true,
        enable_cuda: true,
        try_mlock: false,
    }
}

#[test]
fn calibrate_embed_probes_into_mlt_and_autoloads() {
    let (dir, raw_mlt) = prepare_test_mlt("calibrate_embed");
    let cal_mlt = dir.join("qwen3moe_2l_6e_calibrated.mlt");

    let mut engine =
        MoeForwardEngine::open(&raw_mlt, test_vtm_cfg(&raw_mlt), 128).expect("open raw .mlt");
    assert!(!engine.has_probe_bank(), "raw .mlt must not have probes");

    let cal_tokens: Vec<u32> = (0..16).collect();
    let bank = engine
        .calibrate_probes(
            &cal_tokens,
            &[1],
            CalibrationConfig {
                rank: 4,
                epochs: 30,
                ..Default::default()
            },
        )
        .expect("calibrate_probes must succeed");
    assert_eq!(bank.probes.len(), 1, "2-layer model delta=1 yields 1 probe");

    let blob = bank.to_bytes();
    embed_probes_into_mlt(&raw_mlt, &cal_mlt, &blob).expect("embed_probes_into_mlt must succeed");
    let index = verify_mlt_file(&cal_mlt, true).expect("verify calibrated .mlt with SHA-256");

    assert_ne!(
        index.header.flags & MLT_FLAG_HAS_PROBES,
        0,
        "expected MLT_FLAG_HAS_PROBES set in flags=0x{:x}",
        index.header.flags
    );
    assert_eq!(
        index.header.probes_offset % 4096,
        0,
        "probes_offset={} must be 4096B aligned",
        index.header.probes_offset
    );
    assert!(
        index.header.probes_len > 0,
        "probes_len must be > 0, got {}",
        index.header.probes_len
    );

    let reloaded = MoeForwardEngine::open(&cal_mlt, test_vtm_cfg(&cal_mlt), 128)
        .expect("re-open calibrated .mlt");
    assert!(
        reloaded.has_probe_bank(),
        "reopened calibrated .mlt must auto-load probe bank"
    );
}

#[test]
fn lossless_speculative_decoding_and_exact_kv_rewind_match_sequential_greedy() {
    let (_dir, mlt_path) = prepare_test_mlt("spec_decode");
    let mut engine =
        MoeForwardEngine::open(&mlt_path, test_vtm_cfg(&mlt_path), 128).expect("open .mlt");

    let prompt = [1u32, 2, 3, 4];
    let max_new_tokens = 24usize;

    // a. Ground-truth sequential greedy forward_token
    engine.reset_kv();
    let mut next_tok = 0u32;
    for (pos, &tok) in prompt.iter().enumerate() {
        let logits = engine
            .forward_token(tok, pos, 0.0)
            .expect("prefill forward_token");
        next_tok = argmax_token(logits).expect("argmax_token");
    }
    let mut ground_truth = Vec::with_capacity(max_new_tokens);
    ground_truth.push(next_tok);
    for step in 1..max_new_tokens {
        let pos = prompt.len() - 1 + step;
        let logits = engine
            .forward_token(next_tok, pos, 0.0)
            .expect("decode forward_token");
        next_tok = argmax_token(logits).expect("argmax_token");
        ground_truth.push(next_tok);
    }
    assert_eq!(ground_truth.len(), max_new_tokens);

    // b. SpeculativeDecoder with NgramDraftModel(64)
    let mut ngram_draft = NgramDraftModel::new(VOCAB as u32);
    let res_ngram = SpeculativeDecoder::generate(
        &mut engine,
        &mut ngram_draft,
        &prompt,
        max_new_tokens,
        SpecDecodeConfig::default(),
    )
    .expect("SpeculativeDecoder::generate (ngram) must succeed");

    println!(
        "spec_decode_ngram: passes={} accepted_drafts={} mean_tok_per_pass={:.3} io_reduction={:.3} naive_evals={} unique_experts={} final_depth={}",
        res_ngram.verify_passes,
        res_ngram.accepted_draft_tokens,
        res_ngram.mean_tokens_per_pass(),
        res_ngram.io_reduction_factor(),
        res_ngram.total_naive_expert_evals,
        res_ngram.total_unique_experts,
        res_ngram.final_depth
    );
    assert_eq!(
        res_ngram.generated_tokens, ground_truth,
        "NgramDraftModel output must be bit-identical to sequential greedy"
    );
    assert!(
        res_ngram.io_reduction_factor() > 1.0,
        "expected ngram io_reduction_factor > 1.0, got {}",
        res_ngram.io_reduction_factor()
    );

    // c. SpeculativeDecoder with adversarial AlwaysWrongDraftModel (forces rejections & KV rewinds)
    let mut wrong_draft = AlwaysWrongDraftModel {
        vocab_size: VOCAB as u32,
    };
    let res_wrong = SpeculativeDecoder::generate(
        &mut engine,
        &mut wrong_draft,
        &prompt,
        max_new_tokens,
        SpecDecodeConfig::default(),
    )
    .expect("SpeculativeDecoder::generate (adversarial) must succeed");

    println!(
        "spec_decode_adversarial: passes={} accepted_drafts={} mean_tok_per_pass={:.3} io_reduction={:.3} naive_evals={} unique_experts={} final_depth={}",
        res_wrong.verify_passes,
        res_wrong.accepted_draft_tokens,
        res_wrong.mean_tokens_per_pass(),
        res_wrong.io_reduction_factor(),
        res_wrong.total_naive_expert_evals,
        res_wrong.total_unique_experts,
        res_wrong.final_depth
    );
    assert_eq!(
        res_wrong.generated_tokens, ground_truth,
        "AlwaysWrongDraftModel output must be bit-identical to sequential greedy"
    );
    assert!(
        res_wrong.accepted_draft_tokens < max_new_tokens - 1,
        "adversarial draft should force rejections & KV rewinds (accepted={})",
        res_wrong.accepted_draft_tokens
    );
    assert!(
        res_wrong.io_reduction_factor() > 1.0,
        "expected adversarial io_reduction_factor > 1.0, got {}",
        res_wrong.io_reduction_factor()
    );
}
