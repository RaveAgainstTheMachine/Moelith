//! `moelith-pack` CLI: streams GGUF v2/v3 checkpoints into 4096B-aligned RFC-0001 `.mlt` tiles
//! and calibrates/embeds RFC-0003 lookahead router probes (`moelith-pack calibrate`).

use std::env;
use std::process::ExitCode;
use std::time::Instant;

use moelith_core::VERSION;
use moelith_format::{PackOptions, embed_probes_into_mlt, pack_gguf_to_mlt, verify_mlt_file};
use moelith_router::CalibrationConfig;
use moelith_spec::MoeForwardEngine;
use moelith_vtm::{TierBudgets, VtmConfig};

fn print_usage() {
    eprintln!("moelith-pack v{VERSION} — GGUF to RFC-0001 .mlt packer & RFC-0003 probe calibrator");
    eprintln!("usage:");
    eprintln!(
        "  moelith-pack --input <model.gguf> --output <model.mlt> [--verify] [--max-layers <N>]"
    );
    eprintln!(
        "  moelith-pack calibrate --input <in.mlt> --output <out.mlt> [--tokens 1,2,3] [--deltas 1,2,4] [--rank 16]"
    );
}

fn run_calibrate(args: &[String]) -> ExitCode {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut tokens: Vec<u32> = (0..32).collect();
    let mut deltas: Vec<u16> = vec![1, 2, 4];
    let mut cfg = CalibrationConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                i += 1;
                input = args.get(i).cloned();
            }
            "--output" | "-o" => {
                i += 1;
                output = args.get(i).cloned();
            }
            "--tokens" => {
                i += 1;
                if let Some(csv) = args.get(i) {
                    tokens = csv
                        .split(',')
                        .filter_map(|s| s.trim().parse::<u32>().ok())
                        .collect();
                }
            }
            "--deltas" => {
                i += 1;
                if let Some(csv) = args.get(i) {
                    deltas = csv
                        .split(',')
                        .filter_map(|s| s.trim().parse::<u16>().ok())
                        .collect();
                }
            }
            "--rank" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                    cfg.rank = v;
                }
            }
            other => {
                eprintln!("error: unknown calibrate argument: {other}");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let (Some(in_path), Some(out_path)) = (input, output) else {
        eprintln!("error: --input and --output are required");
        print_usage();
        return ExitCode::FAILURE;
    };

    let vtm_cfg = VtmConfig {
        budgets: TierBudgets {
            vram_bytes: 0,
            ram_bytes: 8 * 1024 * 1024 * 1024,
        },
        slot_bytes: None,
        verify_checksums: true,
        enable_cuda: false,
        try_mlock: false,
    };

    let start = Instant::now();
    let mut engine = match MoeForwardEngine::open(&in_path, vtm_cfg, tokens.len() + 16) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("ERROR opening {in_path}: {err}");
            return ExitCode::FAILURE;
        }
    };
    let bank = match engine.calibrate_probes(&tokens, &deltas, cfg) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("ERROR calibrating probes: {err}");
            return ExitCode::FAILURE;
        }
    };
    let blob = bank.to_bytes();
    match embed_probes_into_mlt(&in_path, &out_path, &blob)
        .and_then(|_| verify_mlt_file(&out_path, true))
    {
        Ok(idx) => {
            println!(
                "OK: calibrated {} probes ({}B) into {} in {:.2}s (probes_offset={}, flags=0x{:x})",
                bank.probes.len(),
                blob.len(),
                out_path,
                start.elapsed().as_secs_f64(),
                idx.header.probes_offset,
                idx.header.flags
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("ERROR embedding probes: {err}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return ExitCode::SUCCESS;
    }
    if args.first().map(String::as_str) == Some("calibrate") {
        return run_calibrate(&args[1..]);
    }

    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut opts = PackOptions::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                i += 1;
                input = args.get(i).cloned();
            }
            "--output" | "-o" => {
                i += 1;
                output = args.get(i).cloned();
            }
            "--verify" => {
                opts.verify_after_write = true;
            }
            "--max-layers" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --max-layers requires an integer");
                    return ExitCode::FAILURE;
                };
                if let Ok(n) = val.parse::<u16>() {
                    opts.max_layers = Some(n);
                } else {
                    eprintln!("error: invalid --max-layers value: {val}");
                    return ExitCode::FAILURE;
                }
            }
            other => {
                eprintln!("error: unknown argument: {other}");
                print_usage();
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let (Some(in_path), Some(out_path)) = (input, output) else {
        eprintln!("error: --input and --output are required");
        print_usage();
        return ExitCode::FAILURE;
    };

    let start = Instant::now();
    match pack_gguf_to_mlt(&in_path, &out_path, opts) {
        Ok(summary) => {
            let secs = start.elapsed().as_secs_f64().max(1e-6);
            let mb = summary.total_file_bytes as f64 / (1024.0 * 1024.0);
            println!(
                "OK: packed {} -> {} in {:.2}s ({:.1} MiB/s)",
                in_path,
                out_path,
                secs,
                mb / secs
            );
            println!(
                "  tiles={} (expert={}, dense={}) payload={}B file={}B verified={}",
                summary.tiles_written,
                summary.expert_tiles,
                summary.dense_tiles,
                summary.total_payload_bytes,
                summary.total_file_bytes,
                opts.verify_after_write
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("ERROR packing {in_path}: {err}");
            ExitCode::FAILURE
        }
    }
}
