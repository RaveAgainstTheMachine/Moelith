//! Independent zero-mock acceptance tests for Moelith Milestone 5A (`AGENTS.md` §4).

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use moelith_core::align_up;
use moelith_format::gguf::ggml_tensor_byte_len;
use moelith_format::{PackOptions, pack_gguf_to_mlt};
use moelith_spec::kl_divergence_logits;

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

fn zero_tensor_bytes(dims: &[u64], ggml_type: u32) -> Vec<u8> {
    let nbytes = ggml_tensor_byte_len(dims, ggml_type).expect("valid ggml tensor layout");
    vec![0u8; usize::try_from(nbytes).expect("fits usize")]
}

fn write_synthetic_gguf(path: &Path, kvs: &[(&str, u32)], tensors: &[GgufTensorSpec]) {
    let alignment: u32 = 32;
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&((2 + kvs.len()) as u64).to_le_bytes());

    write_kv_str(&mut header, "general.architecture", "qwen3moe");
    write_kv_u32(&mut header, "general.alignment", alignment);
    for &(k, v) in kvs {
        write_kv_u32(&mut header, k, v);
    }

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
            ggml_type: 0,
            data: f32_vec_bytes(HIDDEN * VOCAB, 3, 0.18, 0.01),
        },
    ];

    for layer in 0..LAYERS {
        let base_seed = (layer + 1) * 100;
        let specs: &[(&str, Vec<u64>, usize, f32, f32)] = &[
            ("attn_norm.weight", vec![HIDDEN as u64], 1, 0.12, 0.98),
            (
                "attn_q.weight",
                vec![HIDDEN as u64, Q_DIM as u64],
                2,
                0.12,
                0.0,
            ),
            (
                "attn_k.weight",
                vec![HIDDEN as u64, KV_DIM as u64],
                3,
                0.12,
                0.0,
            ),
            (
                "attn_v.weight",
                vec![HIDDEN as u64, KV_DIM as u64],
                4,
                0.12,
                0.0,
            ),
            (
                "attn_output.weight",
                vec![Q_DIM as u64, HIDDEN as u64],
                5,
                0.12,
                0.0,
            ),
            ("attn_q_norm.weight", vec![HEAD_DIM as u64], 6, 0.10, 1.0),
            ("attn_k_norm.weight", vec![HEAD_DIM as u64], 7, 0.10, 1.0),
            ("ffn_norm.weight", vec![HIDDEN as u64], 8, 0.12, 0.96),
            (
                "ffn_gate_inp.weight",
                vec![HIDDEN as u64, EXPERT_COUNT as u64],
                9,
                0.25,
                0.03,
            ),
            (
                "ffn_gate_exps.weight",
                vec![HIDDEN as u64, EXPERT_FFN as u64, EXPERT_COUNT as u64],
                10,
                0.14,
                0.01,
            ),
            (
                "ffn_up_exps.weight",
                vec![HIDDEN as u64, EXPERT_FFN as u64, EXPERT_COUNT as u64],
                11,
                0.14,
                -0.01,
            ),
            (
                "ffn_down_exps.weight",
                vec![EXPERT_FFN as u64, HIDDEN as u64, EXPERT_COUNT as u64],
                12,
                0.14,
                0.0,
            ),
        ];
        for (suffix, dims, seed_off, scale, bias) in specs {
            let elems: usize = dims.iter().map(|&d| d as usize).product();
            tensors.push(GgufTensorSpec {
                name: format!("blk.{layer}.{suffix}"),
                dims: dims.clone(),
                ggml_type: 0,
                data: f32_vec_bytes(elems, base_seed + seed_off, *scale, *bias),
            });
        }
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
fn kl_divergence_logits_fp64_precision_and_zero_identity() {
    let p = [2.0f32, 1.0, 0.0, -1.0];
    let kl_same = kl_divergence_logits(&p, &p);
    assert!(
        kl_same == 0.0,
        "identical logits must produce exact 0.0 KL, got {kl_same:e}"
    );

    // Tiny 1e-4 perturbation must produce strictly positive, finite FP64 KL (no f32 underflow to 0).
    let q_tiny = [2.0f32, 1.0 + 1e-4, 0.0, -1.0];
    let kl_tiny = kl_divergence_logits(&p, &q_tiny);
    assert!(
        kl_tiny > 0.0 && kl_tiny < 1e-6 && kl_tiny.is_finite(),
        "tiny 1e-4 logit perturbation must yield positive finite FP64 KL, got {kl_tiny:e}"
    );

    // Dynamic-range logits (delta=16, exp(-16) ~ 1.13e-7 < f32_eps) where FP32
    // normalization underflows the perturbation on the dominant probability, while FP64 preserves positive KL.
    let p_tail = [8.0f32, -8.0];
    let q_tail = [8.0f32, -8.0 + 1e-4];
    let kl_tail = kl_divergence_logits(&p_tail, &q_tail);
    assert!(
        kl_tail > 0.0 && kl_tail.is_finite(),
        "dynamic-range tail perturbation must remain positive in FP64, got {kl_tail:e}"
    );
}

fn run_info_gguf(gguf: &Path, strict: bool) -> (bool, String) {
    let mut args = vec!["info", "--gguf", gguf.to_str().unwrap()];
    if strict {
        args.push("--strict");
    }
    let out = Command::new(env!("CARGO_BIN_EXE_moelith"))
        .args(&args)
        .output()
        .expect("run moelith info --gguf");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

#[test]
fn moelith_info_gguf_audits_supported_and_blocked_types() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("m5a_info_gguf_{}", std::process::id()));
    fs::create_dir_all(&dir).expect("create tmpdir");

    let kvs = [
        ("qwen3moe.context_length", 4096u32),
        ("qwen3moe.block_count", 1u32),
        ("qwen3moe.attention.head_count_kv", 2u32),
        ("qwen3moe.attention.key_length", 8u32),
    ];

    // 1. Supported GGUF (F32 token_embd + Q4_K 2D weight) -> AUDIT_STATUS=READY
    let ready_gguf = dir.join("ready.gguf");
    write_synthetic_gguf(
        &ready_gguf,
        &kvs,
        &[
            GgufTensorSpec {
                name: "token_embd.weight".to_owned(),
                dims: vec![32, 4],
                ggml_type: 0,
                data: zero_tensor_bytes(&[32, 4], 0),
            },
            GgufTensorSpec {
                name: "blk.0.attn_q.weight".to_owned(),
                dims: vec![256, 4],
                ggml_type: 12,
                data: zero_tensor_bytes(&[256, 4], 12),
            },
        ],
    );
    let (ok_ready, stdout_ready) = run_info_gguf(&ready_gguf, true);
    assert!(ok_ready, "expected exit 0 on READY gguf with --strict");
    assert!(
        stdout_ready.contains("AUDIT_STATUS=READY"),
        "expected AUDIT_STATUS=READY, got:\n{stdout_ready}"
    );

    // 2. Unsupported GEMV type (IQ3_S = 21) -> AUDIT_STATUS=BLOCKED, non-zero exit with --strict
    let blocked_gemv_gguf = dir.join("blocked_iq3s.gguf");
    write_synthetic_gguf(
        &blocked_gemv_gguf,
        &kvs,
        &[
            GgufTensorSpec {
                name: "token_embd.weight".to_owned(),
                dims: vec![32, 4],
                ggml_type: 0,
                data: zero_tensor_bytes(&[32, 4], 0),
            },
            GgufTensorSpec {
                name: "blk.0.ffn_gate.weight".to_owned(),
                dims: vec![256, 4],
                ggml_type: 21,
                data: zero_tensor_bytes(&[256, 4], 21),
            },
        ],
    );
    let (ok_soft, stdout_soft) = run_info_gguf(&blocked_gemv_gguf, false);
    assert!(ok_soft, "without --strict, info --gguf should exit 0");
    assert!(
        stdout_soft.contains("AUDIT_STATUS=BLOCKED")
            && stdout_soft.contains("BLOCKER_GEMV")
            && stdout_soft.contains("IQ3_S (21)"),
        "expected BLOCKER_GEMV for IQ3_S (21), got:\n{stdout_soft}"
    );
    let (ok_strict, stdout_strict) = run_info_gguf(&blocked_gemv_gguf, true);
    assert!(!ok_strict, "with --strict, IQ3_S GGUF must fail");
    assert!(stdout_strict.contains("AUDIT_STATUS=BLOCKED"));

    // 3. Row-type blocker: token_embd.weight using Q4_0 (2) (GEMV supported, ROW unsupported)
    let blocked_row_gguf = dir.join("blocked_row_q4_0.gguf");
    write_synthetic_gguf(
        &blocked_row_gguf,
        &kvs,
        &[GgufTensorSpec {
            name: "token_embd.weight".to_owned(),
            dims: vec![32, 4],
            ggml_type: 2,
            data: zero_tensor_bytes(&[32, 4], 2),
        }],
    );
    let (ok_row, stdout_row) = run_info_gguf(&blocked_row_gguf, true);
    assert!(
        !ok_row,
        "with --strict, unsupported token_embd row type must fail"
    );
    assert!(
        stdout_row.contains("AUDIT_STATUS=BLOCKED")
            && stdout_row.contains("BLOCKER_ROW")
            && stdout_row.contains("Q4_0 (2)"),
        "expected BLOCKER_ROW for Q4_0 (2), got:\n{stdout_row}"
    );
}

fn run_compare_logits(mlt_path: &Path, ref_bin: &Path) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_moelith"))
        .args([
            "eval-tokens",
            mlt_path.to_str().unwrap(),
            "--compare-logits",
            ref_bin.to_str().unwrap(),
            "--ram-mb",
            "64",
        ])
        .output()
        .expect("run moelith eval-tokens --compare-logits")
}

#[test]
fn moelith_eval_tokens_dump_and_compare_logits_roundtrip_and_corrupt_header() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("m5a_eval_logits_{}", std::process::id()));
    fs::create_dir_all(&dir).expect("create tmpdir");

    let gguf_path = dir.join("qwen3moe_m5a.gguf");
    let mlt_path = dir.join("qwen3moe_m5a.mlt");
    let logits_bin = dir.join("logits.bin");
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

    // 1. Dump logits for 4 prompt tokens.
    let dump_out = Command::new(env!("CARGO_BIN_EXE_moelith"))
        .args([
            "eval-tokens",
            mlt_path.to_str().unwrap(),
            "1,2,3,4",
            "2",
            "--dump-logits",
            logits_bin.to_str().unwrap(),
            "--ram-mb",
            "64",
        ])
        .output()
        .expect("run moelith eval-tokens --dump-logits");
    assert!(
        dump_out.status.success(),
        "eval-tokens --dump-logits failed: {}",
        String::from_utf8_lossy(&dump_out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&dump_out.stdout).contains("GENERATED_TOKENS="),
        "expected GENERATED_TOKENS in stdout"
    );

    let dumped = fs::read(&logits_bin).expect("read dumped MLTLOG01 file");
    assert!(
        dumped.starts_with(b"MLTLOG01"),
        "dumped file must start with MLTLOG01 magic"
    );
    assert_eq!(dumped.len(), 16 + 4 * 4 + 4 * VOCAB * 4);

    // 2. Round-trip compare-logits against self-dumped MLTLOG01 file.
    let cmp_out = run_compare_logits(&mlt_path, &logits_bin);
    assert!(
        cmp_out.status.success(),
        "eval-tokens --compare-logits failed: {}",
        String::from_utf8_lossy(&cmp_out.stderr)
    );
    let cmp_stdout = String::from_utf8_lossy(&cmp_out.stdout);
    for expected in [
        "POSITIONS=4",
        "MEAN_KL=0.000000e0",
        "MAX_KL=0.000000e0",
        "MAX_ABS_ERR=0.000000e0",
        "TOP1_MATCH=4/4",
    ] {
        assert!(
            cmp_stdout.contains(expected),
            "expected {expected}, got:\n{cmp_stdout}"
        );
    }

    // 3. Negative test: corrupted MLTLOG01 magic header must fail with non-zero exit.
    let bad_magic_bin = dir.join("bad_magic.bin");
    let mut corrupted = dumped.clone();
    corrupted[..8].copy_from_slice(b"BADMAG01");
    fs::write(&bad_magic_bin, &corrupted).expect("write corrupted magic file");
    let bad_out = run_compare_logits(&mlt_path, &bad_magic_bin);
    assert!(
        !bad_out.status.success(),
        "corrupted MLTLOG01 magic must return non-zero exit"
    );
    assert!(
        String::from_utf8_lossy(&bad_out.stderr).contains("MLTLOG01"),
        "expected MLTLOG01 diagnostic in stderr"
    );

    // 4. Negative test: truncated MLTLOG01 payload must fail with non-zero exit.
    let trunc_bin = dir.join("truncated.bin");
    fs::write(&trunc_bin, &dumped[..dumped.len() - 16]).expect("write truncated file");
    let trunc_out = run_compare_logits(&mlt_path, &trunc_bin);
    assert!(
        !trunc_out.status.success(),
        "truncated MLTLOG01 file must return non-zero exit"
    );
}
