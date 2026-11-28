//! `moelith` CLI & future `moelithd` OpenAI/Anthropic-compatible inference daemon.

use std::env;
use std::process::ExitCode;

use moelith_core::{TILE_ALIGNMENT, VERSION};
use moelith_format::verify_mlt_file;
use moelith_spec::{MoeForwardEngine, argmax_token};
use moelith_vtm::{TierBudgets, VtmConfig};

#[allow(clippy::too_many_lines)]
fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--version" | "-V" | "version") => {
            println!("moelith {VERSION}");
            ExitCode::SUCCESS
        }
        Some("info") | None => {
            println!("Moelith v{VERSION} — Tiered MoE Inference Engine");
            println!("  Container Alignment : {TILE_ALIGNMENT} bytes (RFC-0001 .mlt)");
            println!("  Commands            : moelith --version | info | verify-mlt <path.mlt>");
            ExitCode::SUCCESS
        }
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
        Some("eval-tokens") => {
            let (Some(path), Some(tok_csv)) = (args.get(1), args.get(2)) else {
                eprintln!("usage: moelith eval-tokens <path.mlt> <tok1,tok2,...> [n_gen]");
                return ExitCode::FAILURE;
            };
            let n_gen = args
                .get(3)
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
                    vram_bytes: 0,
                    ram_bytes: 8 * 1024 * 1024 * 1024,
                },
                slot_bytes: None,
                verify_checksums: false,
                enable_cuda: false,
                try_mlock: false,
            };
            let mut engine = match MoeForwardEngine::open(path, cfg, prompt_tokens.len() + n_gen) {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("ERROR opening {path}: {err}");
                    return ExitCode::FAILURE;
                }
            };
            let mut last_tok = 0u32;
            for (pos, &tok) in prompt_tokens.iter().enumerate() {
                match engine.forward_token(tok, pos, 0.0) {
                    Ok(logits) => {
                        last_tok = argmax_token(logits).unwrap_or(0);
                    }
                    Err(err) => {
                        eprintln!("ERROR at prompt pos {pos}: {err}");
                        return ExitCode::FAILURE;
                    }
                }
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
        Some(other) => {
            eprintln!("unknown subcommand: {other}");
            ExitCode::FAILURE
        }
    }
}
