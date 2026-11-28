//! Independent zero-mock acceptance tests for RFC-0006 Grammar-Constrained Speculative
//! Tree Pruning & Logit Masking (`AGENTS.md` §3 & §4).

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use moelith_core::align_up;
use moelith_format::{PackOptions, pack_gguf_to_mlt, verify_mlt_file};
use moelith_spec::{
    AllowedTokenSet, DraftModel, MoeForwardEngine, NgramDraftModel, SpecDecodeConfig,
    SpeculativeDecoder, TokenConstraint, apply_logit_mask, argmax_token, prune_draft_tokens,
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
        header.extend_from_slice(&0u32.to_le_bytes());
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

fn prepare_test_mlt(test_name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("rfc0006_grammar_acceptance")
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
    mlt_path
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

struct NoRepeatConstraint {
    base: AllowedTokenSet,
}

impl TokenConstraint for NoRepeatConstraint {
    fn is_allowed(&self, history: &[u32], token_id: u32) -> bool {
        self.base.is_allowed(history, token_id) && history.last().copied() != Some(token_id)
    }
}

struct MixedAllowedAndDisallowedDraftModel;

impl DraftModel for MixedAllowedAndDisallowedDraftModel {
    fn draft(&mut self, _history: &[u32], k: usize) -> Vec<u32> {
        // Propose `[2, 5, 4 (disallowed), 11, 17]` truncated to `k`.
        let pattern = [2u32, 5, 4, 11, 17, 23, 31, 0];
        pattern.into_iter().take(k).collect()
    }
}

#[test]
fn prune_draft_tokens_truncates_at_first_disallowed_and_preserves_valid_prefix() {
    let allowed = [2u32, 5, 11, 17, 23, 31];
    let set = AllowedTokenSet::new(allowed);

    // Valid prefix `[2, 5]`, disallowed `9`, valid suffix `[11, 17]` -> must truncate to `[2, 5]`.
    assert_eq!(
        prune_draft_tokens(&[2, 5, 9, 11, 17], &[1], &set),
        vec![2, 5]
    );
    // Disallowed right at index 0 -> empty.
    assert_eq!(
        prune_draft_tokens(&[4, 2, 5], &[1], &set),
        Vec::<u32>::new()
    );
    // All allowed -> full sequence preserved.
    assert_eq!(
        prune_draft_tokens(&[2, 11, 31], &[1], &set),
        vec![2, 11, 31]
    );
    // Empty draft -> empty.
    assert_eq!(prune_draft_tokens(&[], &[1], &set), Vec::<u32>::new());

    // Stateful constraint verifying `history` is updated across valid draft tokens.
    let stateful = NoRepeatConstraint { base: set };
    assert_eq!(
        prune_draft_tokens(&[2, 5, 5, 11], &[1], &stateful),
        vec![2, 5]
    );
    assert_eq!(
        prune_draft_tokens(&[2, 5, 11], &[2], &stateful),
        Vec::<u32>::new()
    );
}

#[test]
fn apply_logit_mask_sets_disallowed_to_neg_infinity_and_preserves_allowed() {
    let allowed = [2u32, 5, 11, 17, 23, 31];
    let set = AllowedTokenSet::new(allowed);

    let original: Vec<f32> = (0..VOCAB).map(|i| (i as f32) * 0.37 - 8.5).collect();
    let mut masked = original.clone();
    let masked_count = apply_logit_mask(&mut masked, &[0, 1], &set);

    assert_eq!(masked_count, VOCAB - allowed.len());
    for (idx, (&orig, &after)) in original.iter().zip(&masked).enumerate() {
        if allowed.contains(&(idx as u32)) {
            assert_eq!(
                after.to_bits(),
                orig.to_bits(),
                "allowed token {idx} must remain untouched"
            );
        } else {
            assert_eq!(
                after,
                f32::NEG_INFINITY,
                "disallowed token {idx} must be masked to -inf"
            );
        }
    }
}

#[test]
fn generate_constrained_enforces_100pct_allowlist_and_matches_sequential_greedy() {
    let mlt_path = prepare_test_mlt("constrained_e2e");
    let mut engine =
        MoeForwardEngine::open(&mlt_path, test_vtm_cfg(&mlt_path), 128).expect("open .mlt");

    let allowed = [2u32, 5, 11, 17, 23, 31];
    let constraint = AllowedTokenSet::new(allowed);
    let prompt = [1u32, 2, 3, 4];
    let max_new_tokens = 16usize;

    // 1. Sequential ground-truth `forward_token` with `apply_logit_mask`.
    engine.reset_kv();
    let mut history = prompt.to_vec();
    let mut next_tok = 0u32;
    for (pos, &tok) in prompt.iter().enumerate() {
        let logits = engine
            .forward_token(tok, pos, 0.0)
            .expect("prefill forward_token");
        if pos + 1 == prompt.len() {
            let mut masked = logits.to_vec();
            let _ = apply_logit_mask(&mut masked, &history, &constraint);
            next_tok = argmax_token(&masked).expect("argmax_token");
        }
    }
    let mut sequential_constrained = Vec::with_capacity(max_new_tokens);
    sequential_constrained.push(next_tok);
    history.push(next_tok);

    for step in 1..max_new_tokens {
        let pos = prompt.len() - 1 + step;
        let logits = engine
            .forward_token(next_tok, pos, 0.0)
            .expect("decode forward_token");
        let mut masked = logits.to_vec();
        let _ = apply_logit_mask(&mut masked, &history, &constraint);
        next_tok = argmax_token(&masked).expect("argmax_token");
        sequential_constrained.push(next_tok);
        history.push(next_tok);
    }
    assert_eq!(sequential_constrained.len(), max_new_tokens);
    assert!(
        sequential_constrained.iter().all(|t| allowed.contains(t)),
        "sequential constrained baseline must only emit allowed tokens: {sequential_constrained:?}"
    );

    // 2. SpeculativeDecoder::generate_constrained with NgramDraftModel(64).
    let mut ngram_draft = NgramDraftModel::new(VOCAB as u32);
    let res_ngram = SpeculativeDecoder::generate_constrained(
        &mut engine,
        &mut ngram_draft,
        &constraint,
        &prompt,
        max_new_tokens,
        SpecDecodeConfig::default(),
    )
    .expect("SpeculativeDecoder::generate_constrained (ngram) must succeed");

    assert_eq!(res_ngram.generated_tokens.len(), max_new_tokens);
    for (step, &tok) in res_ngram.generated_tokens.iter().enumerate() {
        assert!(
            allowed.contains(&tok),
            "step {step}: emitted disallowed token {tok} (generated={:?})",
            res_ngram.generated_tokens
        );
    }
    assert_eq!(
        res_ngram.generated_tokens, sequential_constrained,
        "generate_constrained(ngram) must be bit-identical to sequential constrained forward_token"
    );

    // 3. Also verify with a draft model that explicitly proposes disallowed tokens mid-draft.
    let mut mixed_draft = MixedAllowedAndDisallowedDraftModel;
    let res_mixed = SpeculativeDecoder::generate_constrained(
        &mut engine,
        &mut mixed_draft,
        &constraint,
        &prompt,
        max_new_tokens,
        SpecDecodeConfig::default(),
    )
    .expect("SpeculativeDecoder::generate_constrained (mixed draft) must succeed");

    assert_eq!(res_mixed.generated_tokens.len(), max_new_tokens);
    assert!(
        res_mixed
            .generated_tokens
            .iter()
            .all(|t| allowed.contains(t)),
        "mixed draft constrained decode must only emit allowed tokens: {:?}",
        res_mixed.generated_tokens
    );
    assert_eq!(
        res_mixed.generated_tokens, sequential_constrained,
        "generate_constrained(mixed) must also be bit-identical to sequential constrained forward_token"
    );
}
