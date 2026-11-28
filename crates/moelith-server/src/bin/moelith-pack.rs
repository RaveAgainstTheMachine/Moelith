//! `moelith-pack` CLI: streams GGUF v2/v3 checkpoints into 4096B-aligned RFC-0001 `.mlt` tiles.

use std::env;
use std::process::ExitCode;
use std::time::Instant;

use moelith_core::VERSION;
use moelith_format::{PackOptions, pack_gguf_to_mlt};

fn print_usage() {
    eprintln!("moelith-pack v{VERSION} — GGUF to RFC-0001 .mlt streaming tile packer");
    eprintln!("usage:");
    eprintln!(
        "  moelith-pack --input <model.gguf> --output <model.mlt> [--verify] [--max-layers <N>]"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return ExitCode::SUCCESS;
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
