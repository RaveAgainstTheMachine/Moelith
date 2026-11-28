//! Independent zero-mock acceptance tests for RFC-0003 Lookahead Routing Probes (`AGENTS.md` §3 & §4).

use moelith_core::MoelithError;
use moelith_router::{
    CalibrationConfig, CalibrationSample, LookaheadPredictor, LookaheadRecallStats, ProbeBank,
    Rank16Probe, train_rank_r_probe,
};

#[test]
fn probe_bank_round_trip_and_adversarial_rejection() {
    let mut p0 = Rank16Probe::new(0, 2, 16, 6, 4).expect("create probe 0->2");
    for (idx, w) in p0.v_weights.iter_mut().enumerate() {
        *w = ((idx as f32) * 0.17).sin() * 0.5;
    }
    for (idx, w) in p0.u_weights.iter_mut().enumerate() {
        *w = ((idx as f32) * 0.29).cos() * 0.4;
    }
    for (idx, b) in p0.bias.iter_mut().enumerate() {
        *b = (idx as f32) * 0.05 - 0.1;
    }

    let mut p1 = Rank16Probe::new(2, 4, 16, 6, 8).expect("create probe 2->4");
    for (idx, w) in p1.v_weights.iter_mut().enumerate() {
        *w = ((idx as f32) * 0.11).cos() * 0.3;
    }
    for (idx, w) in p1.u_weights.iter_mut().enumerate() {
        *w = ((idx as f32) * 0.23).sin() * 0.6;
    }
    for (idx, b) in p1.bias.iter_mut().enumerate() {
        *b = -(idx as f32) * 0.03;
    }

    let bank = ProbeBank::new(vec![p0.clone(), p1.clone()]);
    let bytes = bank.to_bytes();
    let decoded = ProbeBank::from_bytes(&bytes).expect("round-trip decode must succeed");
    assert_eq!(decoded, bank);

    let probe_input: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.31).sin()).collect();
    assert_eq!(
        decoded.probes[0]
            .predict_logits(&probe_input)
            .expect("orig/decoded logits"),
        p0.predict_logits(&probe_input).expect("p0 logits")
    );
    assert_eq!(
        decoded.predict_topk(0, &probe_input, 2),
        bank.predict_topk(0, &probe_input, 2)
    );

    // 1. Bad magic
    let mut bad_magic = bytes.clone();
    bad_magic[0..8].copy_from_slice(b"BADMAGIC");
    assert!(matches!(
        ProbeBank::from_bytes(&bad_magic),
        Err(MoelithError::InvalidFormat(_))
    ));

    // 2. Bad version
    let mut bad_version = bytes.clone();
    bad_version[8..10].copy_from_slice(&99u16.to_le_bytes());
    assert!(matches!(
        ProbeBank::from_bytes(&bad_version),
        Err(MoelithError::InvalidFormat(_))
    ));

    // 3. Truncated file header (< 16 bytes)
    let trunc_header = &bytes[..12];
    assert!(matches!(
        ProbeBank::from_bytes(trunc_header),
        Err(MoelithError::InvalidFormat(_))
    ));

    // 4. Truncated record header
    let trunc_rec_header = &bytes[..22];
    assert!(matches!(
        ProbeBank::from_bytes(trunc_rec_header),
        Err(MoelithError::InvalidFormat(_))
    ));

    // 5. Truncated weights payload
    let trunc_weights = &bytes[..bytes.len() - 4];
    assert!(matches!(
        ProbeBank::from_bytes(trunc_weights),
        Err(MoelithError::InvalidFormat(_))
    ));

    // 6. rank == 0 in binary blob (first ProbeRecord rank field is at offset 16 + 10..12)
    let mut zero_rank = bytes.clone();
    zero_rank[26..28].copy_from_slice(&0u16.to_le_bytes());
    assert!(matches!(
        ProbeBank::from_bytes(&zero_rank),
        Err(MoelithError::InvalidFormat(_))
    ));

    // 7. rank > 16 in binary blob
    let mut over_rank = bytes;
    over_rank[26..28].copy_from_slice(&17u16.to_le_bytes());
    assert!(matches!(
        ProbeBank::from_bytes(&over_rank),
        Err(MoelithError::InvalidFormat(_))
    ));

    // Also verify Rank16Probe::new rejects rank == 0 and rank > 16.
    assert!(matches!(
        Rank16Probe::new(0, 1, 16, 6, 0),
        Err(MoelithError::InvalidArg(_))
    ));
    assert!(matches!(
        Rank16Probe::new(0, 1, 16, 6, 17),
        Err(MoelithError::InvalidArg(_))
    ));
}

#[test]
fn train_rank_r_probe_achieves_high_topk_recall_on_synthetic_low_rank_data() {
    const HIDDEN: usize = 32;
    const EXPERTS: usize = 8;
    const SAMPLES: usize = 64;
    const TRUE_RANK: usize = 4;
    const TOP_K: usize = 2;

    // Generate true low-rank mapping z = U_true * (V_true * h) + b_true.
    let mut v_true = [0.0f32; TRUE_RANK * HIDDEN];
    for r in 0..TRUE_RANK {
        for c in 0..HIDDEN {
            let phase = ((r * 37 + c * 13 + 7) as f32) * 0.21;
            v_true[r * HIDDEN + c] = phase.sin() * 0.6;
        }
    }
    let mut u_true = [0.0f32; EXPERTS * TRUE_RANK];
    for e in 0..EXPERTS {
        for r in 0..TRUE_RANK {
            let phase = ((e * 29 + r * 43 + 3) as f32) * 0.33;
            u_true[e * TRUE_RANK + r] = phase.cos() * 0.9;
        }
    }
    let b_true: Vec<f32> = (0..EXPERTS).map(|e| ((e as f32) - 3.5) * 0.08).collect();

    let mut samples = Vec::with_capacity(SAMPLES);
    for s in 0..SAMPLES {
        let mut h = vec![0.0f32; HIDDEN];
        for (i, val) in h.iter_mut().enumerate() {
            let a = ((s * 19 + i * 11 + 5) as f32) * 0.17;
            let b = ((s * 7 + i * 23 + 1) as f32) * 0.09;
            *val = a.sin() * 0.8 + b.cos() * 0.5;
        }

        let mut mid = [0.0f32; TRUE_RANK];
        for r in 0..TRUE_RANK {
            let row = &v_true[r * HIDDEN..(r + 1) * HIDDEN];
            mid[r] = row.iter().zip(&h).map(|(&w, &x)| w * x).sum();
        }

        let mut z = vec![0.0f32; EXPERTS];
        for e in 0..EXPERTS {
            let row = &u_true[e * TRUE_RANK..(e + 1) * TRUE_RANK];
            let dot: f32 = row.iter().zip(&mid).map(|(&w, &m)| w * m).sum();
            z[e] = dot + b_true[e];
        }

        samples.push(CalibrationSample {
            hidden: h,
            target_logits: z,
        });
    }

    let probe = train_rank_r_probe(
        0,
        2,
        &samples,
        CalibrationConfig {
            rank: 8,
            epochs: 400,
            learning_rate: 0.25,
            l2_reg: 1e-5,
        },
    )
    .expect("train_rank_r_probe must succeed");

    let mut stats = LookaheadRecallStats::default();
    for s in &samples {
        let mut actual_idx: Vec<(usize, f32)> =
            s.target_logits.iter().copied().enumerate().collect();
        actual_idx.sort_by(|a, b| b.1.total_cmp(&a.1));
        let actual_topk: Vec<u16> = actual_idx
            .into_iter()
            .take(TOP_K)
            .map(|(idx, _)| idx as u16)
            .collect();

        let pred_topk = probe
            .predict_topk_experts(&s.hidden, TOP_K)
            .expect("predict_topk_experts");
        stats.observe(&pred_topk, &actual_topk);
    }

    let recall = stats.recall();
    println!(
        "rfc0003_probe_recall: hits={}/{} ({:.2}%)",
        stats.prefetched_hits,
        stats.total_actual_experts,
        recall * 100.0
    );
    assert!(
        recall >= 0.90,
        "expected top-2 recall >= 0.90, got {recall:.4}"
    );
}
