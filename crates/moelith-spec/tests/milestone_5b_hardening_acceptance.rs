//! Independent Milestone 5B hardening acceptance tests:
//! - Architecture gate rejection (`MoeForwardEngine::open`)
//! - Hard KV/RoPE sequence bound enforcement (`pos >= max_seq_len`)
//! - Bounded `VtmEngine::trace_ring` (`MAX_TRACE_RING_EVENTS`)

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use moelith_core::{MoelithError, SliceKind, TileId, align_up};
use moelith_format::{PackOptions, pack_gguf_to_mlt, verify_mlt_file};
use moelith_spec::MoeForwardEngine;
use moelith_vtm::engine::MAX_TRACE_RING_EVENTS;
use moelith_vtm::{TierBudgets, VtmConfig, VtmEngine};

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

fn f32_vec_bytes(len: usize, val: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for _ in 0..len {
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

const HIDDEN: usize = 16;
const HEAD_COUNT: usize = 2;
const HEAD_COUNT_KV: usize = 1;
const HEAD_DIM: usize = 8;
const Q_DIM: usize = HEAD_COUNT * HEAD_DIM;
const KV_DIM: usize = HEAD_COUNT_KV * HEAD_DIM;
const EXPERT_COUNT: usize = 2;
const EXPERT_USED: usize = 1;
const EXPERT_FFN: usize = 16;
const VOCAB: usize = 16;

fn minimal_moe_tensors() -> Vec<GgufTensorSpec> {
    vec![
        GgufTensorSpec {
            name: "token_embd.weight".to_owned(),
            dims: vec![HIDDEN as u64, VOCAB as u64],
            data: f32_vec_bytes(HIDDEN * VOCAB, 0.05),
        },
        GgufTensorSpec {
            name: "output_norm.weight".to_owned(),
            dims: vec![HIDDEN as u64],
            data: f32_vec_bytes(HIDDEN, 1.0),
        },
        GgufTensorSpec {
            name: "output.weight".to_owned(),
            dims: vec![HIDDEN as u64, VOCAB as u64],
            data: f32_vec_bytes(HIDDEN * VOCAB, 0.02),
        },
        GgufTensorSpec {
            name: "blk.0.attn_norm.weight".to_owned(),
            dims: vec![HIDDEN as u64],
            data: f32_vec_bytes(HIDDEN, 1.0),
        },
        GgufTensorSpec {
            name: "blk.0.attn_q.weight".to_owned(),
            dims: vec![HIDDEN as u64, Q_DIM as u64],
            data: f32_vec_bytes(HIDDEN * Q_DIM, 0.01),
        },
        GgufTensorSpec {
            name: "blk.0.attn_k.weight".to_owned(),
            dims: vec![HIDDEN as u64, KV_DIM as u64],
            data: f32_vec_bytes(HIDDEN * KV_DIM, 0.01),
        },
        GgufTensorSpec {
            name: "blk.0.attn_v.weight".to_owned(),
            dims: vec![HIDDEN as u64, KV_DIM as u64],
            data: f32_vec_bytes(HIDDEN * KV_DIM, 0.01),
        },
        GgufTensorSpec {
            name: "blk.0.attn_output.weight".to_owned(),
            dims: vec![Q_DIM as u64, HIDDEN as u64],
            data: f32_vec_bytes(Q_DIM * HIDDEN, 0.01),
        },
        GgufTensorSpec {
            name: "blk.0.ffn_norm.weight".to_owned(),
            dims: vec![HIDDEN as u64],
            data: f32_vec_bytes(HIDDEN, 1.0),
        },
        GgufTensorSpec {
            name: "blk.0.ffn_gate_inp.weight".to_owned(),
            dims: vec![HIDDEN as u64, EXPERT_COUNT as u64],
            data: f32_vec_bytes(HIDDEN * EXPERT_COUNT, 0.1),
        },
        GgufTensorSpec {
            name: "blk.0.ffn_gate_exps.weight".to_owned(),
            dims: vec![HIDDEN as u64, EXPERT_FFN as u64, EXPERT_COUNT as u64],
            data: f32_vec_bytes(HIDDEN * EXPERT_FFN * EXPERT_COUNT, 0.03),
        },
        GgufTensorSpec {
            name: "blk.0.ffn_up_exps.weight".to_owned(),
            dims: vec![HIDDEN as u64, EXPERT_FFN as u64, EXPERT_COUNT as u64],
            data: f32_vec_bytes(HIDDEN * EXPERT_FFN * EXPERT_COUNT, 0.03),
        },
        GgufTensorSpec {
            name: "blk.0.ffn_down_exps.weight".to_owned(),
            dims: vec![EXPERT_FFN as u64, HIDDEN as u64, EXPERT_COUNT as u64],
            data: f32_vec_bytes(EXPERT_FFN * HIDDEN * EXPERT_COUNT, 0.03),
        },
    ]
}

fn build_minimal_moe_gguf(path: &Path, arch: &str) {
    let tensors = minimal_moe_tensors();

    let alignment: u32 = 32;
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&10u64.to_le_bytes());

    write_kv_str(&mut header, "general.architecture", arch);
    write_kv_u32(&mut header, "general.alignment", alignment);
    write_kv_u32(
        &mut header,
        &format!("{arch}.embedding_length"),
        HIDDEN as u32,
    );
    write_kv_u32(
        &mut header,
        &format!("{arch}.attention.head_count"),
        HEAD_COUNT as u32,
    );
    write_kv_u32(
        &mut header,
        &format!("{arch}.attention.head_count_kv"),
        HEAD_COUNT_KV as u32,
    );
    write_kv_u32(
        &mut header,
        &format!("{arch}.attention.key_length"),
        HEAD_DIM as u32,
    );
    write_kv_u32(
        &mut header,
        &format!("{arch}.expert_used_count"),
        EXPERT_USED as u32,
    );
    write_kv_u32(
        &mut header,
        &format!("{arch}.expert_feed_forward_length"),
        EXPERT_FFN as u32,
    );
    write_kv_f32(&mut header, &format!("{arch}.rope.freq_base"), 10_000.0);
    write_kv_f32(
        &mut header,
        &format!("{arch}.attention.layer_norm_rms_epsilon"),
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

fn pack_for_arch(dir: &Path, arch: &str) -> PathBuf {
    let gguf = dir.join(format!("{arch}.gguf"));
    let mlt = dir.join(format!("{arch}.mlt"));
    build_minimal_moe_gguf(&gguf, arch);
    pack_gguf_to_mlt(
        &gguf,
        &mlt,
        PackOptions {
            max_layers: None,
            verify_after_write: true,
        },
    )
    .expect("pack_gguf_to_mlt must succeed");
    mlt
}

#[test]
fn rejects_unsupported_arch_and_enforces_hard_context_limit_and_trace_cap() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("milestone_5b_hardening");
    std::fs::create_dir_all(&dir).expect("create tmpdir");

    // 1. Architecture gate: unsupported arch (e.g., "deepseek2") must return MoelithError::Unsupported.
    let bad_mlt = pack_for_arch(&dir, "deepseek2");
    let cfg = VtmConfig {
        budgets: TierBudgets {
            vram_bytes: 0,
            ram_bytes: 1024 * 1024,
        },
        slot_bytes: None,
        verify_checksums: true,
        enable_cuda: false,
        try_mlock: false,
    };
    let open_err = MoeForwardEngine::open(&bad_mlt, cfg, 16)
        .expect_err("unsupported architecture must be rejected");
    assert!(
        matches!(open_err, MoelithError::Unsupported(_)),
        "expected MoelithError::Unsupported for deepseek2, got {open_err:?}"
    );

    // 2. Hard context limit: pos >= max_seq_len must return Err (no silent wrap-around).
    let qwen_mlt = pack_for_arch(&dir, "qwen3moe");
    let mut engine = MoeForwardEngine::open(&qwen_mlt, cfg, 4).expect("open qwen3moe");
    for pos in 0..4 {
        engine
            .forward_token(1, pos, 0.0)
            .expect("in-bounds forward_token must succeed");
    }
    let ctx_err = engine
        .forward_token(1, 4, 0.0)
        .expect_err("pos == max_seq_len must fail rather than wrap around");
    assert!(
        matches!(ctx_err, MoelithError::InvalidArg(_)),
        "expected InvalidArg when pos >= max_seq_len, got {ctx_err:?}"
    );

    // 3. Bounded VtmEngine::trace_ring: > MAX_TRACE_RING_EVENTS + 1000 accesses must stay <= MAX_TRACE_RING_EVENTS.
    let index = verify_mlt_file(&qwen_mlt, false).expect("read index");
    let max_padded = index
        .tiles
        .iter()
        .map(|t| t.padded_len as usize)
        .max()
        .expect("tile exists");
    let vtm_cfg = VtmConfig {
        budgets: TierBudgets {
            vram_bytes: 0,
            ram_bytes: 4 * max_padded,
        },
        slot_bytes: None,
        verify_checksums: false,
        enable_cuda: false,
        try_mlock: false,
    };
    let mut vtm = VtmEngine::open(&qwen_mlt, vtm_cfg).expect("open VtmEngine");
    let tid = TileId::new(TileId::GLOBAL_LAYER, TileId::DENSE_EXPERT, SliceKind::Dense);
    let accesses = MAX_TRACE_RING_EVENTS + 1000;
    for _ in 0..accesses {
        let _ = vtm.load_to_ram(tid).expect("load_to_ram");
    }
    let ev_len = vtm.trace_events().len();
    assert!(
        ev_len <= MAX_TRACE_RING_EVENTS,
        "trace_events len {ev_len} exceeded MAX_TRACE_RING_EVENTS ({MAX_TRACE_RING_EVENTS})"
    );
    assert_eq!(ev_len, MAX_TRACE_RING_EVENTS);
}
