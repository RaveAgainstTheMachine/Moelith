//! `moelith` CLI (`info`, `verify-mlt`, `eval-tokens`, `bench`).

use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::process::ExitCode;

use moelith_core::{TILE_ALIGNMENT, VERSION};
use moelith_format::gguf::{GgufFile, GgufValue};
use moelith_format::verify_mlt_file;
use moelith_kernels::{SUPPORTED_GEMV_TYPES, SUPPORTED_ROW_TYPES, ggml_type_name};
use moelith_spec::{
    BenchPoint, ComputeBackend, MoeForwardEngine, argmax_token, kl_divergence_logits,
    run_phase2_pareto_bench,
};
use moelith_vtm::{TierBudgets, VtmConfig};

const LOGIT_FILE_MAGIC: [u8; 8] = *b"MLTLOG01";
const CLEAR_MARGIN_LOGITS: f64 = 0.5;

#[allow(clippy::too_many_lines)]
fn run_info(args: &[String]) -> ExitCode {
    let mut gguf_path: Option<&str> = None;
    let mut strict = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--gguf" => {
                i += 1;
                gguf_path = args.get(i).map(String::as_str);
            }
            "--strict" => strict = true,
            _ => {}
        }
        i += 1;
    }

    let Some(path) = gguf_path else {
        println!("Moelith v{VERSION} — Tiered MoE Inference Engine");
        println!("  Container Alignment : {TILE_ALIGNMENT} bytes (RFC-0001 .mlt)");
        println!(
            "  Supported GEMV      : {:?}",
            SUPPORTED_GEMV_TYPES
                .iter()
                .map(|&t| format!("{}({t})", ggml_type_name(t)))
                .collect::<Vec<_>>()
        );
        println!(
            "  Supported Row       : {:?}",
            SUPPORTED_ROW_TYPES
                .iter()
                .map(|&t| format!("{}({t})", ggml_type_name(t)))
                .collect::<Vec<_>>()
        );
        println!(
            "  Commands            : moelith --version | info [--gguf <path.gguf> [--strict]] | verify-mlt <path.mlt> | eval-tokens | bench"
        );
        return ExitCode::SUCCESS;
    };

    let gguf = match GgufFile::open(path) {
        Ok(g) => g,
        Err(err) => {
            eprintln!("ERROR opening GGUF {path}: {err}");
            return ExitCode::FAILURE;
        }
    };

    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(GgufValue::as_str)
        .unwrap_or("unknown");
    let ctx_len = gguf
        .metadata
        .get(&format!("{arch}.context_length"))
        .and_then(GgufValue::as_u64)
        .unwrap_or(0);
    let n_layers = gguf
        .metadata
        .get(&format!("{arch}.block_count"))
        .and_then(GgufValue::as_u64)
        .unwrap_or(0);
    let n_kv_heads = gguf
        .metadata
        .get(&format!("{arch}.attention.head_count_kv"))
        .and_then(GgufValue::as_u64)
        .unwrap_or(0);
    let key_len = gguf
        .metadata
        .get(&format!("{arch}.attention.key_length"))
        .and_then(GgufValue::as_u64)
        .unwrap_or(0);
    let has_chat_template = gguf.metadata.contains_key("tokenizer.chat_template");
    let has_enable_thinking = gguf
        .metadata
        .get("tokenizer.chat_template")
        .and_then(GgufValue::as_str)
        .is_some_and(|tpl| tpl.contains("enable_thinking"));

    // Per-token F32 KV footprint: 2 (K+V) * n_layers * n_kv_heads * head_dim * 4 bytes.
    let kv_bytes_per_tok = 2u64
        .saturating_mul(n_layers)
        .saturating_mul(n_kv_heads)
        .saturating_mul(key_len)
        .saturating_mul(4);

    let mut type_counts: BTreeMap<u32, (usize, u64)> = BTreeMap::new();
    let mut missing_gemv: BTreeMap<u32, usize> = BTreeMap::new();
    let mut missing_row: BTreeMap<u32, usize> = BTreeMap::new();

    for t in &gguf.tensors {
        let entry = type_counts.entry(t.ggml_type).or_insert((0, 0));
        entry.0 += 1;
        entry.1 = entry.1.saturating_add(t.byte_len);

        if t.name == "token_embd.weight" {
            if !SUPPORTED_ROW_TYPES.contains(&t.ggml_type) {
                *missing_row.entry(t.ggml_type).or_insert(0) += 1;
            }
        } else if t.dims.len() >= 2 && !SUPPORTED_GEMV_TYPES.contains(&t.ggml_type) {
            *missing_gemv.entry(t.ggml_type).or_insert(0) += 1;
        }
    }

    println!("GGUF Audit Report (Moelith v{VERSION})");
    println!("  GGUF Version        : v{}", gguf.version);
    println!("  Architecture        : {arch}");
    println!("  Layers              : {n_layers}");
    println!("  Context Length      : {ctx_len}");
    println!("  KV Heads / Head Dim : {n_kv_heads} / {key_len}");
    println!(
        "  F32 KV Footprint    : {} KiB/tok ({:.2} GiB @ 4096 ctx, {:.2} GiB @ {ctx_len} ctx)",
        kv_bytes_per_tok / 1024,
        (kv_bytes_per_tok as f64 * 4096.0) / (1024.0 * 1024.0 * 1024.0),
        (kv_bytes_per_tok as f64 * ctx_len as f64) / (1024.0 * 1024.0 * 1024.0),
    );
    println!("  Chat Template       : {has_chat_template} (enable_thinking={has_enable_thinking})");
    println!("  Total Tensors       : {}", gguf.tensors.len());
    println!("  Tensor Quant Types  :");
    for (gid, (count, bytes)) in &type_counts {
        let gemv_ok = SUPPORTED_GEMV_TYPES.contains(gid);
        let row_ok = SUPPORTED_ROW_TYPES.contains(gid);
        println!(
            "    - {:>2} {:<8} : {:>4} tensors ({:>8.2} MiB) | gemv={} | row={}",
            gid,
            ggml_type_name(*gid),
            count,
            *bytes as f64 / (1024.0 * 1024.0),
            if gemv_ok { "OK" } else { "MISSING" },
            if row_ok { "OK" } else { "MISSING" },
        );
    }

    let blocked = !missing_gemv.is_empty() || !missing_row.is_empty();
    if blocked {
        println!("  AUDIT_STATUS=BLOCKED");
        for (gid, count) in &missing_gemv {
            println!(
                "  BLOCKER_GEMV        : {} ({gid}) x {count} tensors",
                ggml_type_name(*gid)
            );
        }
        for (gid, count) in &missing_row {
            println!(
                "  BLOCKER_ROW         : {} ({gid}) x {count} tensors",
                ggml_type_name(*gid)
            );
        }
        if strict {
            return ExitCode::FAILURE;
        }
    } else {
        println!("  AUDIT_STATUS=READY");
    }
    ExitCode::SUCCESS
}

fn top2_stats(logits: &[f32]) -> (u32, f64, f64) {
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    let mut second_val = f64::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        let fv = f64::from(v);
        if fv > best_val {
            second_val = best_val;
            best_val = fv;
            best_idx = idx;
        } else if fv > second_val {
            second_val = fv;
        }
    }
    (best_idx as u32, best_val, best_val - second_val)
}

#[allow(clippy::too_many_lines)]
fn run_compare_logits(
    mlt_path: &str,
    ref_path: &str,
    ram_mb: usize,
    vram_mb: usize,
    backend: ComputeBackend,
) -> ExitCode {
    let file = match File::open(ref_path) {
        Ok(f) => f,
        Err(err) => {
            eprintln!("ERROR opening reference logits {ref_path}: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut reader = BufReader::new(file);
    let mut hdr = [0u8; 16];
    if let Err(err) = reader.read_exact(&mut hdr) {
        eprintln!("ERROR reading MLTLOG01 header: {err}");
        return ExitCode::FAILURE;
    }
    if hdr[0..8] != LOGIT_FILE_MAGIC {
        eprintln!("ERROR: {ref_path} does not start with MLTLOG01 magic");
        return ExitCode::FAILURE;
    }
    let n_pos = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    let vocab_size = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
    if n_pos == 0 || vocab_size == 0 {
        eprintln!("ERROR: empty MLTLOG01 file (n_pos={n_pos}, vocab_size={vocab_size})");
        return ExitCode::FAILURE;
    }

    let mut tok_bytes = vec![0u8; n_pos * 4];
    if let Err(err) = reader.read_exact(&mut tok_bytes) {
        eprintln!("ERROR reading MLTLOG01 token IDs: {err}");
        return ExitCode::FAILURE;
    }
    let ref_tokens: Vec<u32> = tok_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect();

    let cfg = VtmConfig {
        budgets: TierBudgets {
            vram_bytes: vram_mb.saturating_mul(1024 * 1024),
            ram_bytes: ram_mb.saturating_mul(1024 * 1024),
        },
        slot_bytes: None,
        verify_checksums: false,
        enable_cuda: vram_mb > 0,
        try_mlock: false,
    };
    let mut engine = match MoeForwardEngine::open_with_backend(mlt_path, cfg, n_pos + 4, backend) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("ERROR opening {mlt_path}: {err}");
            return ExitCode::FAILURE;
        }
    };
    println!("COMPUTE_BACKEND={}", engine.active_backend().as_str());
    if engine.manifest().vocab_size as usize != vocab_size {
        eprintln!(
            "ERROR: vocab mismatch (mlt={}, ref={vocab_size})",
            engine.manifest().vocab_size
        );
        return ExitCode::FAILURE;
    }

    let mut ref_raw = vec![0u8; vocab_size * 4];
    let mut ref_logits = vec![0.0f32; vocab_size];
    let mut kl_sum = 0.0f64;
    let mut max_kl = 0.0f64;
    let mut global_max_abs = 0.0f64;
    let mut top1_matches = 0usize;
    let mut margin_qualifying = 0usize;
    let mut margin_matches = 0usize;

    println!("pos,token_id,ref_top1,moelith_top1,ref_margin_logits,kl_div,max_abs_err,top1_match");
    for (pos, &tok) in ref_tokens.iter().enumerate() {
        if let Err(err) = reader.read_exact(&mut ref_raw) {
            eprintln!("ERROR reading ref logits at pos {pos}: {err}");
            return ExitCode::FAILURE;
        }
        for (dst, &b) in ref_logits.iter_mut().zip(ref_raw.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(b);
        }
        let moelith_logits = match engine.forward_token(tok, pos, 0.0) {
            Ok(l) => l,
            Err(err) => {
                eprintln!("ERROR in forward_token at pos {pos}: {err}");
                return ExitCode::FAILURE;
            }
        };

        let kl = kl_divergence_logits(&ref_logits, moelith_logits);
        let mut pos_max_abs = 0.0f64;
        for (&r, &m) in ref_logits.iter().zip(moelith_logits) {
            let d = (f64::from(r) - f64::from(m)).abs();
            if d > pos_max_abs {
                pos_max_abs = d;
            }
        }
        let (ref_top1, _, ref_margin) = top2_stats(&ref_logits);
        let moelith_top1 = argmax_token(moelith_logits).unwrap_or(0);
        let matched = ref_top1 == moelith_top1;
        if matched {
            top1_matches += 1;
        }
        if ref_margin >= CLEAR_MARGIN_LOGITS {
            margin_qualifying += 1;
            if matched {
                margin_matches += 1;
            }
        }
        kl_sum += kl;
        if kl > max_kl {
            max_kl = kl;
        }
        if pos_max_abs > global_max_abs {
            global_max_abs = pos_max_abs;
        }
        println!(
            "{pos},{tok},{ref_top1},{moelith_top1},{ref_margin:.4},{kl:.6e},{pos_max_abs:.6e},{matched}"
        );
    }

    let mean_kl = kl_sum / (n_pos as f64);
    println!("POSITIONS={n_pos}");
    println!("MEAN_KL={mean_kl:.6e}");
    println!("MAX_KL={max_kl:.6e}");
    println!("MAX_ABS_ERR={global_max_abs:.6e}");
    println!("TOP1_MATCH={top1_matches}/{n_pos}");
    println!("MARGIN_0_5_QUALIFYING={margin_qualifying}/{n_pos}");
    println!("MARGIN_0_5_MATCH={margin_matches}/{margin_qualifying}");
    ExitCode::SUCCESS
}

#[allow(clippy::too_many_lines)]
fn run_eval_tokens(args: &[String]) -> ExitCode {
    let Some(path) = args.get(1) else {
        eprintln!(
            "usage: moelith eval-tokens <path.mlt> <tok1,tok2,...> [n_gen] [--dump-logits <out.bin>] [--ram-mb M]\n       moelith eval-tokens <path.mlt> --compare-logits <ref.bin> [--ram-mb M]"
        );
        return ExitCode::FAILURE;
    };

    let mut compare_path: Option<&str> = None;
    let mut dump_path: Option<&str> = None;
    let mut ram_mb = 8192usize;
    let mut vram_mb = 0usize;
    let mut backend = ComputeBackend::Auto;
    let mut positional: Vec<&str> = Vec::new();
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--compare-logits" => {
                i += 1;
                compare_path = args.get(i).map(String::as_str);
            }
            "--dump-logits" => {
                i += 1;
                dump_path = args.get(i).map(String::as_str);
            }
            "--ram-mb" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                    ram_mb = v;
                }
            }
            "--vram-mb" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                    vram_mb = v;
                }
            }
            "--backend" => {
                i += 1;
                if let Some(s) = args.get(i) {
                    match ComputeBackend::parse(s) {
                        Ok(b) => backend = b,
                        Err(err) => {
                            eprintln!("ERROR: {err}");
                            return ExitCode::FAILURE;
                        }
                    }
                }
            }
            other => positional.push(other),
        }
        i += 1;
    }

    if let Some(ref_path) = compare_path {
        return run_compare_logits(path, ref_path, ram_mb, vram_mb, backend);
    }

    let Some(tok_csv) = positional.first().copied() else {
        eprintln!("error: missing <tok1,tok2,...> or --compare-logits <ref.bin>");
        return ExitCode::FAILURE;
    };
    let n_gen = positional
        .get(1)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(4);
    let prompt_tokens: Vec<u32> = tok_csv
        .split(',')
        .filter_map(|s| s.trim().parse::<u32>().ok())
        .collect();
    if prompt_tokens.is_empty() {
        eprintln!("error: no valid token IDs in '{tok_csv}'");
        return ExitCode::FAILURE;
    }
    let cfg = VtmConfig {
        budgets: TierBudgets {
            vram_bytes: vram_mb.saturating_mul(1024 * 1024),
            ram_bytes: ram_mb.saturating_mul(1024 * 1024),
        },
        slot_bytes: None,
        verify_checksums: false,
        enable_cuda: vram_mb > 0,
        try_mlock: false,
    };
    let mut engine = match MoeForwardEngine::open_with_backend(
        path,
        cfg,
        prompt_tokens.len() + n_gen,
        backend,
    ) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("ERROR opening {path}: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut dump_writer = if let Some(out_path) = dump_path {
        let f = match File::create(out_path) {
            Ok(f) => f,
            Err(err) => {
                eprintln!("ERROR creating {out_path}: {err}");
                return ExitCode::FAILURE;
            }
        };
        let mut w = BufWriter::new(f);
        let vocab = engine.manifest().vocab_size;
        if let Err(err) = w
            .write_all(&LOGIT_FILE_MAGIC)
            .and_then(|()| w.write_all(&(prompt_tokens.len() as u32).to_le_bytes()))
            .and_then(|()| w.write_all(&vocab.to_le_bytes()))
            .and_then(|()| {
                for &t in &prompt_tokens {
                    w.write_all(&t.to_le_bytes())?;
                }
                Ok(())
            })
        {
            eprintln!("ERROR writing MLTLOG01 header: {err}");
            return ExitCode::FAILURE;
        }
        Some(w)
    } else {
        None
    };

    let mut last_tok = 0u32;
    for (pos, &tok) in prompt_tokens.iter().enumerate() {
        match engine.forward_token(tok, pos, 0.0) {
            Ok(logits) => {
                if let Some(w) = dump_writer.as_mut() {
                    for &v in logits {
                        if let Err(err) = w.write_all(&v.to_le_bytes()) {
                            eprintln!("ERROR writing logits at pos {pos}: {err}");
                            return ExitCode::FAILURE;
                        }
                    }
                }
                last_tok = argmax_token(logits).unwrap_or(0);
            }
            Err(err) => {
                eprintln!("ERROR at prompt pos {pos}: {err}");
                return ExitCode::FAILURE;
            }
        }
    }
    if let Some(mut w) = dump_writer
        && let Err(err) = w.flush()
    {
        eprintln!("ERROR flushing logit dump: {err}");
        return ExitCode::FAILURE;
    }
    let mut generated = vec![last_tok];
    for step in 1..n_gen {
        let pos = prompt_tokens.len() - 1 + step;
        match engine.forward_token(last_tok, pos, 0.0) {
            Ok(logits) => {
                last_tok = argmax_token(logits).unwrap_or(0);
                generated.push(last_tok);
            }
            Err(err) => {
                eprintln!("ERROR at gen step {step}: {err}");
                return ExitCode::FAILURE;
            }
        }
    }
    println!("GENERATED_TOKENS={generated:?}");
    ExitCode::SUCCESS
}

#[allow(clippy::too_many_lines)]
fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--version" | "-V" | "version") => {
            println!("moelith {VERSION}");
            ExitCode::SUCCESS
        }
        Some("info") | None => run_info(&args),
        Some("verify-mlt") => {
            let mut path: Option<&str> = None;
            let mut verify_checksums = false;
            for arg in args.iter().skip(1) {
                if arg == "--checksums" {
                    verify_checksums = true;
                } else if path.is_none() {
                    path = Some(arg.as_str());
                }
            }
            let Some(path) = path else {
                eprintln!("usage: moelith verify-mlt <path.mlt> [--checksums]");
                return ExitCode::FAILURE;
            };
            match verify_mlt_file(path, verify_checksums) {
                Ok(index) => {
                    println!(
                        "OK: {} (format v{}, alignment={}B, tiles={}, manifest={}B, checksums={})",
                        path,
                        index.header.format_version,
                        index.header.tile_alignment,
                        index.tiles.len(),
                        index.manifest_json.len(),
                        if verify_checksums {
                            "verified"
                        } else {
                            "skipped"
                        }
                    );
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("ERROR verifying {path}: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("eval-tokens") => run_eval_tokens(&args),
        Some("bench") => {
            let Some(path) = args.get(1) else {
                eprintln!(
                    "usage: moelith bench <path.mlt> [--tokens N|t1,t2,...] [--batch-k K] [--ram-mb M] [--vram-mb V] [--eps e1,e2,...] [--spec-decode --max-new N]"
                );
                return ExitCode::FAILURE;
            };
            let mut n_tokens = 32usize;
            let mut explicit_tokens: Option<Vec<u32>> = None;
            let mut batch_k = 8usize;
            let mut ram_mb = 64usize;
            let mut vram_mb = 32usize;
            let mut eps_sweep: Vec<f32> = vec![0.0, 0.01, 0.05, 0.10];
            let mut spec_decode = false;
            let mut max_new = 32usize;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--tokens" => {
                        i += 1;
                        if let Some(raw) = args.get(i) {
                            if raw.contains(',') {
                                let parsed: Vec<u32> = raw
                                    .split(',')
                                    .filter_map(|s| s.trim().parse::<u32>().ok())
                                    .collect();
                                if !parsed.is_empty() {
                                    explicit_tokens = Some(parsed);
                                }
                            } else if let Ok(v) = raw.parse::<usize>() {
                                n_tokens = v;
                            }
                        }
                    }
                    "--batch-k" => {
                        i += 1;
                        if let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                            batch_k = v;
                        }
                    }
                    "--ram-mb" => {
                        i += 1;
                        if let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                            ram_mb = v;
                        }
                    }
                    "--vram-mb" => {
                        i += 1;
                        if let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                            vram_mb = v;
                        }
                    }
                    "--eps" => {
                        i += 1;
                        if let Some(raw) = args.get(i) {
                            let parsed: Vec<f32> = raw
                                .split(',')
                                .filter_map(|s| s.trim().parse::<f32>().ok())
                                .collect();
                            if !parsed.is_empty() {
                                eps_sweep = parsed;
                            }
                        }
                    }
                    "--spec-decode" => {
                        spec_decode = true;
                    }
                    "--max-new" => {
                        i += 1;
                        if let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                            max_new = v;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            let cfg = VtmConfig {
                budgets: TierBudgets {
                    vram_bytes: vram_mb * 1024 * 1024,
                    ram_bytes: ram_mb * 1024 * 1024,
                },
                slot_bytes: None,
                verify_checksums: false,
                enable_cuda: vram_mb > 0,
                try_mlock: false,
            };
            let tokens: Vec<u32> =
                explicit_tokens.unwrap_or_else(|| (0..n_tokens).map(|t| (t % 32) as u32).collect());
            if spec_decode {
                let max_seq = tokens.len() + max_new + 32;
                let mut engine = match MoeForwardEngine::open(path, cfg, max_seq) {
                    Ok(e) => e,
                    Err(err) => {
                        eprintln!("ERROR opening {path}: {err}");
                        return ExitCode::FAILURE;
                    }
                };
                let mut draft = moelith_spec::NgramDraftModel::new(engine.manifest().vocab_size);
                let scfg = moelith_spec::SpecDecodeConfig {
                    min_depth: 2,
                    max_depth: batch_k.max(2),
                    cache_bias_eps: eps_sweep.first().copied().unwrap_or(0.0),
                    ..Default::default()
                };
                let t0 = std::time::Instant::now();
                match moelith_spec::SpeculativeDecoder::generate(
                    &mut engine,
                    &mut draft,
                    &tokens,
                    max_new,
                    scfg,
                ) {
                    Ok(res) => {
                        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let tok_s =
                            (res.generated_tokens.len() as f64) / (elapsed_ms / 1000.0).max(1e-9);
                        let st = engine.vtm_stats();
                        println!(
                            "SPEC_DECODE generated={} passes={} k_eff={:.3} io_reduction={:.3} elapsed_ms={:.2} tok_s={:.3} nvme_reads={} nvme_bytes={} ram_evictions={} io_backend={:?}",
                            res.generated_tokens.len(),
                            res.verify_passes,
                            res.mean_tokens_per_pass(),
                            res.io_reduction_factor(),
                            elapsed_ms,
                            tok_s,
                            st.nvme_reads,
                            st.nvme_bytes,
                            st.ram_evictions,
                            st.io_backend
                        );
                        ExitCode::SUCCESS
                    }
                    Err(err) => {
                        eprintln!("ERROR spec-decode {path}: {err}");
                        ExitCode::FAILURE
                    }
                }
            } else {
                match run_phase2_pareto_bench(path, cfg, &tokens, batch_k, &eps_sweep, 4) {
                    Ok(points) => {
                        println!("{}", BenchPoint::CSV_HEADER);
                        for p in &points {
                            println!("{}", p.to_csv_row());
                        }
                        ExitCode::SUCCESS
                    }
                    Err(err) => {
                        eprintln!("ERROR benchmarking {path}: {err}");
                        ExitCode::FAILURE
                    }
                }
            }
        }
        Some(other) => {
            eprintln!("unknown subcommand: {other}");
            ExitCode::FAILURE
        }
    }
}
