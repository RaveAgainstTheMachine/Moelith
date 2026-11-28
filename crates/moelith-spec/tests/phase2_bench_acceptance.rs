//! Independent zero-mock acceptance tests for Moelith Phase 2 Part 3 (`moelith-spec::bench`)
//! verifying KL-divergence metric invariants, real `.mlt` Pareto sweep parity at `eps = 0.0`,
//! `NVMe` read reduction under capped VTM budgets, and CSV schema consistency (`AGENTS.md` §3 & §4).

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use moelith_core::align_up;
use moelith_format::{PackOptions, pack_gguf_to_mlt, verify_mlt_file};
use moelith_spec::{BenchPoint, kl_divergence_logits, run_phase2_pareto_bench};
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

#[test]
fn kl_divergence_logits_obeys_identity_divergence_and_mismatch_invariants() {
    let p = [1.5f32, -0.5, 2.25, 0.0, -1.75, 0.8];
    let kl_same = kl_divergence_logits(&p, &p);
    assert!(
        kl_same < 1e-9,
        "identical distributions must have KL < 1e-9, got {kl_same}"
    );

    let q = [-1.0f32, 2.5, -0.25, 1.5, 0.75, -2.0];
    let kl_diff = kl_divergence_logits(&p, &q);
    assert!(
        kl_diff > 0.0 && kl_diff.is_finite(),
        "distinct distributions must have finite KL > 0.0, got {kl_diff}"
    );

    let kl_mismatch = kl_divergence_logits(&p, &q[..3]);
    assert!(
        kl_mismatch.is_infinite() && kl_mismatch.is_sign_positive(),
        "length mismatch must return f64::INFINITY, got {kl_mismatch}"
    );

    let kl_empty = kl_divergence_logits(&[], &[]);
    assert!(
        kl_empty.is_infinite() && kl_empty.is_sign_positive(),
        "empty slices must return f64::INFINITY, got {kl_empty}"
    );
}

#[test]
fn run_phase2_pareto_bench_on_real_mlt_verifies_parity_io_reduction_and_csv() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("phase2_bench_acceptance");
    std::fs::create_dir_all(&dir).expect("create tmpdir");

    let gguf_path = dir.join("qwen3moe_2l_6e_bench.gguf");
    let mlt_path = dir.join("qwen3moe_2l_6e_bench.mlt");
    build_qwen3_moe_gguf(&gguf_path);

    let summary = pack_gguf_to_mlt(
        &gguf_path,
        &mlt_path,
        PackOptions {
            max_layers: None,
            verify_after_write: true,
        },
    )
    .expect("pack_gguf_to_mlt must succeed");
    assert_eq!(summary.expert_tiles, 12);
    assert_eq!(summary.dense_tiles, 3);

    let index = verify_mlt_file(&mlt_path, true).expect("verify_mlt_file with SHA-256");
    let max_padded = index
        .tiles
        .iter()
        .map(|t| t.padded_len as usize)
        .max()
        .expect("at least one tile");

    let cfg = VtmConfig {
        budgets: TierBudgets {
            vram_bytes: 2 * max_padded,
            ram_bytes: 6 * max_padded,
        },
        slot_bytes: None,
        verify_checksums: true,
        enable_cuda: true,
        try_mlock: false,
    };

    let tokens: Vec<u32> = (0..16).collect();
    let eps_sweep = [0.0f32, 0.05];
    let points = run_phase2_pareto_bench(&mlt_path, cfg, &tokens, 4, &eps_sweep, 4)
        .expect("run_phase2_pareto_bench must succeed");

    assert_eq!(points.len(), 3, "expected 3 BenchPoint rows");

    assert_eq!(points[0].mode, "sequential_k1");
    assert_eq!(points[0].batch_k, 1);
    assert!((points[0].cache_bias_eps - 0.0).abs() < 1e-6);

    assert_eq!(points[1].mode, "coalesced_k4");
    assert_eq!(points[1].batch_k, 4);
    assert!((points[1].cache_bias_eps - 0.0).abs() < 1e-6);

    assert_eq!(points[2].mode, "coalesced_k4");
    assert_eq!(points[2].batch_k, 4);
    assert!((points[2].cache_bias_eps - 0.05).abs() < 1e-6);

    assert!(
        points[1].mean_kl_div < 1e-9,
        "exact parity violated at eps=0.0: mean_kl_div={}",
        points[1].mean_kl_div
    );
    assert!(
        points[1].max_abs_logit_err < 1e-5,
        "exact parity violated at eps=0.0: max_abs_logit_err={}",
        points[1].max_abs_logit_err
    );

    assert!(
        points[1].io_reduction_factor > 1.0,
        "expected io_reduction_factor > 1.0, got {}",
        points[1].io_reduction_factor
    );
    assert!(
        points[1].nvme_reads < points[0].nvme_reads,
        "expected coalesced nvme_reads ({}) < sequential nvme_reads ({})",
        points[1].nvme_reads,
        points[0].nvme_reads
    );

    assert!(
        points[2].mean_kl_div.is_finite(),
        "expected finite mean_kl_div at eps=0.05, got {}",
        points[2].mean_kl_div
    );

    let header_cols = BenchPoint::CSV_HEADER.split(',').count();
    for (idx, point) in points.iter().enumerate() {
        let row = point.to_csv_row();
        let row_cols = row.split(',').count();
        assert_eq!(
            row_cols, header_cols,
            "CSV column count mismatch at row {idx}: header={header_cols} row={row_cols} ({row})"
        );
    }
}
