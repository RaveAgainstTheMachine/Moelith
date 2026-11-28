//! `moelith` CLI & future `moelithd` OpenAI/Anthropic-compatible inference daemon.

use std::env;
use std::fs::File;
use std::process::ExitCode;

use moelith_core::{TILE_ALIGNMENT, VERSION};
use moelith_format::read_mlt_index;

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
            let Some(path) = args.get(1) else {
                eprintln!("usage: moelith verify-mlt <path.mlt>");
                return ExitCode::FAILURE;
            };
            match File::open(path)
                .map_err(Into::into)
                .and_then(|mut f| read_mlt_index(&mut f))
            {
                Ok(index) => {
                    println!(
                        "OK: {} (format v{}, alignment={}B, tiles={}, manifest={}B)",
                        path,
                        index.header.format_version,
                        index.header.tile_alignment,
                        index.tiles.len(),
                        index.manifest_json.len()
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
