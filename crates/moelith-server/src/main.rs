//! `moelith` CLI & future `moelithd` OpenAI/Anthropic-compatible inference daemon.

use std::env;
use std::process::ExitCode;

use moelith_core::{TILE_ALIGNMENT, VERSION};
use moelith_format::verify_mlt_file;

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
        Some(other) => {
            eprintln!("unknown subcommand: {other}");
            ExitCode::FAILURE
        }
    }
}
