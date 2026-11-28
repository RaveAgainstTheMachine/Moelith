//! `moelithd` OpenAI-compatible HTTP/SSE inference daemon.

use std::env;
use std::process::ExitCode;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use moelith_core::VERSION;
use moelith_server::server::{DaemonState, MoelithServer};

fn print_usage() {
    eprintln!("moelithd v{VERSION} — OpenAI-compatible HTTP/SSE MoE inference daemon");
    eprintln!("usage:");
    eprintln!(
        "  moelithd [--bind 127.0.0.1:8080] [--model <path.mlt>] [--vram-budget-mb 6144] [--ram-budget-mb 16384]"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let mut bind = "127.0.0.1:8080".to_owned();
    let mut model: Option<String> = None;
    let mut vram_mb: usize = 6144;
    let mut ram_mb: usize = 16384;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    bind.clone_from(v);
                }
            }
            "--model" => {
                i += 1;
                model = args.get(i).cloned();
            }
            "--vram-budget-mb" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                    vram_mb = v;
                }
            }
            "--ram-budget-mb" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                    ram_mb = v;
                }
            }
            other => {
                eprintln!("unknown argument: {other}");
                print_usage();
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let state = Arc::new(DaemonState::new());
    if let Some(path) = model {
        match state.load_model(&path, vram_mb * 1024 * 1024, ram_mb * 1024 * 1024) {
            Ok(info) => {
                println!(
                    "moelithd: loaded {} (arch={}, tiles={}, io={}, cuda={})",
                    info.model_id, info.arch, info.tiles, info.io_backend, info.cuda_active
                );
            }
            Err(err) => {
                eprintln!("ERROR loading {path}: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    match MoelithServer::bind(&bind, Arc::clone(&state)) {
        Ok(server) => {
            println!(
                "moelithd v{VERSION} listening on http://{}",
                server.local_addr()
            );
            loop {
                thread::sleep(Duration::from_secs(60));
            }
        }
        Err(err) => {
            eprintln!("ERROR binding {bind}: {err}");
            ExitCode::FAILURE
        }
    }
}
