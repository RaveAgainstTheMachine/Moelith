//! Independent zero-mock acceptance tests for RFC-0004 Expert-Coalesced Speculative Verification
//! and end-to-end real `.mlt` parity + `NVMe` I/O reduction (`AGENTS.md` §3 & §4).

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use moelith_core::{MemoryTier, SliceKind, TileId, align_up};
use moelith_format::{PackOptions, pack_gguf_to_mlt, verify_mlt_file};
use moelith_kernels::max_abs_err;
use moelith_router::{
    CalibrationConfig, CalibrationSample, ProbeBank, RoutedExpert, train_rank_r_probe,
};
use moelith_spec::{
    ComputePlacement, MoeForwardEngine, SpecDepthController, argmax_token,
    choose_compute_placement, coalesce_expert_assignments, verify_greedy_draft_sequence,
};
use moelith_vtm::{ResidencyState, TierBudgets, VtmConfig};

#[test]
fn compute_placement_covers_all_residency_and_pcie_transitions() {
    let b_pcie = 4;

    // 1. ResidentVram (and LoadingToVram) -> always CudaDirect
    assert_eq!(
        choose_compute_placement(ResidencyState::ResidentVram, 1, b_pcie),
        ComputePlacement::CudaDirect
    );
    assert_eq!(
        choose_compute_placement(ResidencyState::ResidentVram, 8, b_pcie),
        ComputePlacement::CudaDirect
    );
    assert_eq!(
        choose_compute_placement(ResidencyState::LoadingToVram, 2, b_pcie),
        ComputePlacement::CudaDirect
    );

    // 2. ResidentRam & batch_k < b_pcie -> CpuInPlace
    assert_eq!(
        choose_compute_placement(ResidencyState::ResidentRam, 3, b_pcie),
        ComputePlacement::CpuInPlace
    );
    assert_eq!(
        choose_compute_placement(ResidencyState::LoadingToRam, 1, b_pcie),
        ComputePlacement::CpuInPlace
    );

    // 3. ResidentRam & batch_k >= b_pcie -> PromoteToCuda
    assert_eq!(
        choose_compute_placement(ResidencyState::ResidentRam, 4, b_pcie),
        ComputePlacement::PromoteToCuda
    );
    assert_eq!(
        choose_compute_placement(ResidencyState::LoadingToRam, 6, b_pcie),
        ComputePlacement::PromoteToCuda
    );

    // 4. ColdOnDisk & batch_k < b_pcie -> FetchRamThenCpu
    assert_eq!(
        choose_compute_placement(ResidencyState::ColdOnDisk, 3, b_pcie),
        ComputePlacement::FetchRamThenCpu
    );

    // 5. ColdOnDisk & batch_k >= b_pcie -> FetchRamThenPromoteCuda
    assert_eq!(
        choose_compute_placement(ResidencyState::ColdOnDisk, 4, b_pcie),
        ComputePlacement::FetchRamThenPromoteCuda
    );
    assert_eq!(
        choose_compute_placement(ResidencyState::ColdOnDisk, 8, b_pcie),
        ComputePlacement::FetchRamThenPromoteCuda
    );

    // Boundary: b_pcie == 0 clamps threshold to 1
    assert_eq!(
        choose_compute_placement(ResidencyState::ResidentRam, 1, 0),
        ComputePlacement::PromoteToCuda
    );
}

#[test]
fn coalesce_expert_assignments_deduplicates_and_orders_vram_then_highest_k() {
    // 8 tokens, top-2 each => 16 naive expert evals.
    // Unique experts activated: {0, 1, 2, 3} => io_reduction_factor = 16 / 4 = 4.0 (> 1.5).
    // Counts:
    //   expert 2 (ColdOnDisk): 6 tokens
    //   expert 0 (ResidentRam): 5 tokens
    //   expert 3 (ResidentVram): 2 tokens
    //   expert 1 (ColdOnDisk): 3 tokens
    let pairs = [
        ((2, 0.70, MemoryTier::Nvme), (0, 0.30, MemoryTier::Ram)),
        ((2, 0.60, MemoryTier::Nvme), (0, 0.40, MemoryTier::Ram)),
        ((2, 0.80, MemoryTier::Nvme), (0, 0.20, MemoryTier::Ram)),
        ((2, 0.50, MemoryTier::Nvme), (1, 0.50, MemoryTier::Nvme)),
        ((2, 0.90, MemoryTier::Nvme), (1, 0.10, MemoryTier::Nvme)),
        ((2, 0.55, MemoryTier::Nvme), (1, 0.45, MemoryTier::Nvme)),
        ((0, 0.65, MemoryTier::Ram), (3, 0.35, MemoryTier::Vram)),
        ((0, 0.75, MemoryTier::Ram), (3, 0.25, MemoryTier::Vram)),
    ];
    let token_experts: Vec<Vec<RoutedExpert>> = pairs
        .into_iter()
        .map(|(a, b)| {
            vec![
                RoutedExpert {
                    expert_id: a.0,
                    prob: a.1,
                    tier: a.2,
                },
                RoutedExpert {
                    expert_id: b.0,
                    prob: b.1,
                    tier: b.2,
                },
            ]
        })
        .collect();

    let mut residency_map = HashMap::new();
    residency_map.insert(
        TileId::new(1, 0, SliceKind::Base),
        ResidencyState::ResidentRam,
    );
    residency_map.insert(
        TileId::new(1, 1, SliceKind::Base),
        ResidencyState::ColdOnDisk,
    );
    residency_map.insert(
        TileId::new(1, 2, SliceKind::Base),
        ResidencyState::ColdOnDisk,
    );
    residency_map.insert(
        TileId::new(1, 3, SliceKind::Base),
        ResidencyState::ResidentVram,
    );

    let plan = coalesce_expert_assignments(1, &token_experts, 4, |tid| {
        residency_map
            .get(&tid)
            .copied()
            .unwrap_or(ResidencyState::ColdOnDisk)
    });

    assert_eq!(plan.naive_expert_evals, 16);
    assert_eq!(plan.unique_experts, 4);
    assert_eq!(plan.unique_cold_experts, 2);
    assert!(
        plan.io_reduction_factor() > 1.5,
        "expected io_reduction_factor > 1.5, got {}",
        plan.io_reduction_factor()
    );

    // Ordering: VRAM-first (expert 3, K=2), then highest K: expert 2 (K=6), expert 0 (K=5), expert 1 (K=3).
    let order: Vec<u16> = plan.batches.iter().map(|b| b.expert_id).collect();
    assert_eq!(order, vec![3, 2, 0, 1]);

    assert_eq!(plan.batches[0].placement, ComputePlacement::CudaDirect);
    assert_eq!(
        plan.batches[1].placement,
        ComputePlacement::FetchRamThenPromoteCuda
    );
    assert_eq!(plan.batches[2].placement, ComputePlacement::PromoteToCuda);
    assert_eq!(plan.batches[3].placement, ComputePlacement::FetchRamThenCpu);
}

fn one_hot_logits(vocab: usize, winner: u32) -> Vec<f32> {
    let mut logits = vec![-1.0f32; vocab];
    logits[winner as usize] = 10.0;
    logits
}

#[test]
fn greedy_speculative_verification_matches_sequential_argmax_and_adapts_depth() {
    let vocab = 16;

    // 1. 0% draft accuracy: draft = [1, 2, 3, 4], target = [9, 2, 3, 4, 15]
    // Mismatches immediately at index 0 -> accepted = 0, emits [9] (correction token).
    let zero_draft = [1u32, 2, 3, 4];
    let zero_logits = vec![
        one_hot_logits(vocab, 9),
        one_hot_logits(vocab, 2),
        one_hot_logits(vocab, 3),
        one_hot_logits(vocab, 4),
        one_hot_logits(vocab, 15),
    ];
    let mut ctrl = SpecDepthController::new(2, 8, 5);
    let zero_out = verify_greedy_draft_sequence(&zero_draft, &zero_logits, 3, &mut ctrl);
    assert_eq!(zero_out.accepted_draft_count, 0);
    assert_eq!(zero_out.emitted_tokens, vec![9]);
    let zero_seq: Vec<u32> = zero_logits
        .iter()
        .take(zero_out.emitted_tokens.len())
        .map(|l| argmax_token(l).unwrap())
        .collect();
    assert_eq!(zero_out.emitted_tokens, zero_seq);

    // 2. 50% draft accuracy: draft = [5, 6, 7, 8], target = [5, 6, 12, 8, 15]
    // Accepts prefix [5, 6] and emits correction 12 => [5, 6, 12].
    let half_draft = [5u32, 6, 7, 8];
    let half_logits = vec![
        one_hot_logits(vocab, 5),
        one_hot_logits(vocab, 6),
        one_hot_logits(vocab, 12),
        one_hot_logits(vocab, 8),
        one_hot_logits(vocab, 15),
    ];
    let half_out = verify_greedy_draft_sequence(&half_draft, &half_logits, 3, &mut ctrl);
    assert_eq!(half_out.accepted_draft_count, 2);
    assert_eq!(half_out.emitted_tokens, vec![5, 6, 12]);
    let half_seq: Vec<u32> = half_logits
        .iter()
        .take(half_out.emitted_tokens.len())
        .map(|l| argmax_token(l).unwrap())
        .collect();
    assert_eq!(half_out.emitted_tokens, half_seq);

    // 3. 100% draft accuracy + bonus token: draft = [2, 4, 6, 8], target = [2, 4, 6, 8, 11]
    // Accepts all 4 and emits bonus 11 => [2, 4, 6, 8, 11].
    let draft_100 = [2u32, 4, 6, 8];
    let logits_100 = vec![
        one_hot_logits(vocab, 2),
        one_hot_logits(vocab, 4),
        one_hot_logits(vocab, 6),
        one_hot_logits(vocab, 8),
        one_hot_logits(vocab, 11),
    ];
    let mut ctrl_high = SpecDepthController::new(2, 8, 5);
    ctrl_high.current_depth = 4;
    let out_100 = verify_greedy_draft_sequence(&draft_100, &logits_100, 4, &mut ctrl_high);
    assert_eq!(out_100.accepted_draft_count, 4);
    assert_eq!(out_100.emitted_tokens, vec![2, 4, 6, 8, 11]);
    assert_eq!(out_100.next_depth, 5);
    let seq_100: Vec<u32> = logits_100
        .iter()
        .map(|l| argmax_token(l).unwrap())
        .collect();
    assert_eq!(out_100.emitted_tokens, seq_100);

    // 4. Cold-expert explosion (> target_max_cold_experts = 5) triggers immediate backoff.
    let out_cold = verify_greedy_draft_sequence(&draft_100, &logits_100, 12, &mut ctrl_high);
    assert_eq!(out_cold.accepted_draft_count, 4);
    assert_eq!(out_cold.next_depth, 4);
}

// --- Real 2-layer, 6-expert (top-2) qwen3moe GGUF -> .mlt fixture ---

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

fn train_layer0_to_layer1_probe() -> ProbeBank {
    let mut cal_samples = Vec::with_capacity(32);
    for s in 0..32 {
        let h: Vec<f32> = (0..HIDDEN)
            .map(|i| (((s * 13 + i * 7) as f32) * 0.15).sin())
            .collect();
        let z: Vec<f32> = (0..EXPERT_COUNT)
            .map(|e| h[e] + 0.5 * h[e + EXPERT_COUNT])
            .collect();
        cal_samples.push(CalibrationSample {
            hidden: h,
            target_logits: z,
        });
    }
    let probe = train_rank_r_probe(
        0,
        1,
        &cal_samples,
        CalibrationConfig {
            rank: 6,
            epochs: 120,
            learning_rate: 0.15,
            l2_reg: 1e-4,
        },
    )
    .expect("train_rank_r_probe 0->1");
    ProbeBank::new(vec![probe])
}

#[test]
fn end_to_end_real_mlt_coalesced_parity_io_reduction_and_lookahead_probe() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("rfc0004_acceptance");
    std::fs::create_dir_all(&dir).expect("create tmpdir");

    let gguf_path = dir.join("qwen3moe_2l_6e_coalesce.gguf");
    let mlt_path = dir.join("qwen3moe_2l_6e_coalesce.mlt");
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
            ram_bytes: 4 * max_padded,
        },
        slot_bytes: None,
        verify_checksums: true,
        enable_cuda: true,
        try_mlock: false,
    };

    let tokens: [u32; 8] = [1, 5, 11, 17, 23, 29, 37, 43];

    // (a) Sequential forward_token (8 calls)
    let mut seq_engine =
        MoeForwardEngine::open(&mlt_path, cfg, 64).expect("open sequential MoeForwardEngine");
    assert_eq!(seq_engine.vtm_stats().ram_slots, 4);

    let mut seq_logits = Vec::with_capacity(tokens.len());
    for (pos, &tok) in tokens.iter().enumerate() {
        let logits = seq_engine
            .forward_token(tok, pos, 0.0)
            .expect("forward_token");
        seq_logits.push(logits.to_vec());
    }
    let nvme_reads_seq = seq_engine.vtm_stats().nvme_reads;

    // (b) Coalesced forward_batch_coalesced(&tokens, 0, 0.0, 4)
    let mut batch_engine =
        MoeForwardEngine::open(&mlt_path, cfg, 64).expect("open coalesced MoeForwardEngine");
    assert_eq!(batch_engine.vtm_stats().ram_slots, 4);

    let batch_out = batch_engine
        .forward_batch_coalesced(&tokens, 0, 0.0, 4)
        .expect("forward_batch_coalesced");
    let nvme_reads_batch = batch_engine.vtm_stats().nvme_reads;

    assert_eq!(batch_out.logits.len(), tokens.len());
    let mut worst_err = 0.0f32;
    for (idx, (seq_l, batch_l)) in seq_logits.iter().zip(&batch_out.logits).enumerate() {
        let err = max_abs_err(seq_l, batch_l).expect("max_abs_err");
        worst_err = worst_err.max(err);
        assert!(
            err < 1e-5,
            "logit parity violation at token_idx={idx}: max_abs_err={err}"
        );
    }

    let io_factor = batch_out.io_reduction_factor();
    println!(
        "rfc0004_e2e_metrics: io_reduction_factor={io_factor:.4} naive_evals={} unique_experts={} nvme_reads_seq={nvme_reads_seq} nvme_reads_batch={nvme_reads_batch} worst_max_abs_err={worst_err:.3e}",
        batch_out.total_naive_expert_evals, batch_out.total_unique_experts
    );
    assert!(
        io_factor > 1.0,
        "expected io_reduction_factor() > 1.0, got {io_factor}"
    );
    assert!(
        nvme_reads_batch < nvme_reads_seq,
        "expected nvme_reads_batch ({nvme_reads_batch}) < nvme_reads_seq ({nvme_reads_seq})"
    );

    // (c) Attach a trained ProbeBank (0 -> 1) and verify lookahead stats + bit-identical logits.
    let mut probe_engine =
        MoeForwardEngine::open(&mlt_path, cfg, 64).expect("open probe MoeForwardEngine");
    probe_engine.set_probe_bank(train_layer0_to_layer1_probe());

    let probe_out = probe_engine
        .forward_batch_coalesced(&tokens, 0, 0.0, 4)
        .expect("forward_batch_coalesced with probe bank");

    let lookahead = probe_engine.lookahead_stats();
    println!(
        "rfc0004_probe_stats: total_actual_experts={} prefetched_hits={} recall={:.2}%",
        lookahead.total_actual_experts,
        lookahead.prefetched_hits,
        lookahead.recall() * 100.0
    );
    assert!(
        lookahead.total_actual_experts > 0,
        "expected lookahead_stats().total_actual_experts > 0"
    );

    for (idx, (base_l, probe_l)) in batch_out.logits.iter().zip(&probe_out.logits).enumerate() {
        let err = max_abs_err(base_l, probe_l).expect("probe bit-identical check");
        assert!(
            err == 0.0,
            "lookahead prefetch altered logits at token_idx={idx}: max_abs_err={err}"
        );
    }
}
