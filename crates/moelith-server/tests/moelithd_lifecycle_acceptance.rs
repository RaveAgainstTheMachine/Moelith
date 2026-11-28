//! Independent zero-mock loopback HTTP/SSE acceptance test for `moelithd` (`AGENTS.md` §4).

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use moelith_core::{QuantType, SliceKind};
use moelith_format::{MltManifest, TileInput, write_mlt};
use moelith_server::server::{DaemonState, MoelithServer};
use serde_json::Value;

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut schedule = [0u32; 64];
    for (idx, word) in block.as_chunks::<4>().0.iter().enumerate() {
        schedule[idx] = u32::from_be_bytes(*word);
    }
    for idx in 16..64 {
        let s0 = schedule[idx - 15].rotate_right(7)
            ^ schedule[idx - 15].rotate_right(18)
            ^ (schedule[idx - 15] >> 3);
        let s1 = schedule[idx - 2].rotate_right(17)
            ^ schedule[idx - 2].rotate_right(19)
            ^ (schedule[idx - 2] >> 10);
        schedule[idx] = schedule[idx - 16]
            .wrapping_add(s0)
            .wrapping_add(schedule[idx - 7])
            .wrapping_add(s1);
    }

    let [
        mut va,
        mut vb,
        mut vc,
        mut vd,
        mut ve,
        mut vf,
        mut vg,
        mut vh,
    ] = *state;
    for idx in 0..64 {
        let s1 = ve.rotate_right(6) ^ ve.rotate_right(11) ^ ve.rotate_right(25);
        let ch = (ve & vf) ^ ((!ve) & vg);
        let temp1 = vh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[idx])
            .wrapping_add(schedule[idx]);
        let s0 = va.rotate_right(2) ^ va.rotate_right(13) ^ va.rotate_right(22);
        let maj = (va & vb) ^ (va & vc) ^ (vb & vc);
        let temp2 = s0.wrapping_add(maj);

        vh = vg;
        vg = vf;
        vf = ve;
        ve = vd.wrapping_add(temp1);
        vd = vc;
        vc = vb;
        vb = va;
        va = temp1.wrapping_add(temp2);
    }

    for (dst, delta) in state.iter_mut().zip([va, vb, vc, vd, ve, vf, vg, vh]) {
        *dst = dst.wrapping_add(delta);
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 so acceptance tests compute real checksums without extra crates.
fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (data.len() as u64) * 8;
    let mut padded = data.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.as_chunks::<64>().0 {
        sha256_compress(&mut state, block);
    }

    let mut digest = [0u8; 32];
    for (idx, word) in state.iter().enumerate() {
        digest[idx * 4..(idx + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

struct HttpResponse {
    status_line: String,
    headers: String,
    body: String,
}

fn send_http(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> HttpResponse {
    let mut stream = TcpStream::connect(addr).expect("connect to loopback moelithd");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("set read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(10)))
        .expect("set write timeout");

    let req = if let Some(b) = body {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes()).expect("write request");
    stream.flush().expect("flush request");

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("read response");
    let text = String::from_utf8(raw).expect("valid utf8 HTTP response");
    let (head, body_part) = text
        .split_once("\r\n\r\n")
        .expect("HTTP response must separate headers and body");
    let mut lines = head.lines();
    let status_line = lines.next().expect("status line").to_owned();
    let headers = lines.collect::<Vec<_>>().join("\n");
    HttpResponse {
        status_line,
        headers,
        body: body_part.to_owned(),
    }
}

fn write_real_temp_mlt() -> PathBuf {
    let tmp_dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let mlt_path = tmp_dir.join(format!(
        "moelithd_lifecycle_acceptance_{}.mlt",
        std::process::id()
    ));

    let manifest = MltManifest {
        arch: "qwen3_moe".to_owned(),
        source_format: "gguf".to_owned(),
        gguf_version: 3,
        layer_count: 1,
        expert_count: 2,
        tiles: Vec::new(),
        ..MltManifest::default()
    };
    let manifest_json = serde_json::to_string(&manifest).expect("serialize manifest");

    let dense_payload: Vec<u8> = (0..512u32).map(|i| ((i * 7 + 13) & 0xFF) as u8).collect();
    let expert0_payload: Vec<u8> = (0..1024u32).map(|i| ((i * 11 + 3) & 0xFF) as u8).collect();
    let expert1_payload: Vec<u8> = (0..768u32).map(|i| ((i * 17 + 5) & 0xFF) as u8).collect();

    let tiles = [
        TileInput {
            layer_id: 0,
            expert_id: u16::MAX,
            slice_kind: SliceKind::Dense,
            quant_type: QuantType::F32,
            data: &dense_payload,
            sha256: sha256(&dense_payload),
        },
        TileInput {
            layer_id: 0,
            expert_id: 0,
            slice_kind: SliceKind::Base,
            quant_type: QuantType::Q4K,
            data: &expert0_payload,
            sha256: sha256(&expert0_payload),
        },
        TileInput {
            layer_id: 0,
            expert_id: 1,
            slice_kind: SliceKind::Base,
            quant_type: QuantType::Q4K,
            data: &expert1_payload,
            sha256: sha256(&expert1_payload),
        },
    ];

    let file = File::create(&mlt_path).expect("create temp .mlt file");
    let mut writer = BufWriter::new(file);
    write_mlt(&mut writer, &manifest_json, &tiles).expect("write valid .mlt container");
    writer.flush().expect("flush .mlt file");
    mlt_path
}

fn assert_sse_stream_valid(sse_resp: &HttpResponse) {
    assert!(sse_resp.status_line.contains("200 OK"));
    assert!(
        sse_resp
            .headers
            .to_ascii_lowercase()
            .contains("content-type: text/event-stream"),
        "missing text/event-stream header: {}",
        sse_resp.headers
    );
    let data_lines: Vec<&str> = sse_resp
        .body
        .lines()
        .filter(|line| line.starts_with("data: "))
        .collect();
    assert!(
        data_lines.len() >= 2,
        "expected SSE chunks + [DONE], got: {}",
        sse_resp.body
    );
    assert_eq!(
        *data_lines.last().expect("last SSE data line"),
        "data: [DONE]",
        "SSE stream must end with data: [DONE]"
    );
    let first_chunk: Value = serde_json::from_str(
        data_lines[0]
            .strip_prefix("data: ")
            .expect("strip data prefix"),
    )
    .expect("first SSE chunk must be valid JSON");
    assert_eq!(first_chunk["object"], "chat.completion.chunk");
}

fn assert_metrics_loaded_and_reads(metrics: &HttpResponse) {
    assert!(metrics.status_line.contains("200 OK"));
    assert!(
        metrics.body.lines().any(|l| l == "moelith_model_loaded 1"),
        "metrics missing moelith_model_loaded 1:\n{}",
        metrics.body
    );
    let nvme_reads: u64 = metrics
        .body
        .lines()
        .find_map(|l| l.strip_prefix("moelith_vtm_nvme_reads_total "))
        .and_then(|v| v.trim().parse().ok())
        .expect("metrics missing numeric moelith_vtm_nvme_reads_total");
    assert!(
        nvme_reads >= 1,
        "expected moelith_vtm_nvme_reads_total >= 1, got {nvme_reads}"
    );
}

#[test]
fn moelithd_full_http_sse_lifecycle_over_real_loopback_socket() {
    let mlt_path = write_real_temp_mlt();
    let expected_model_id = mlt_path
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("mlt stem")
        .to_owned();

    let state = Arc::new(DaemonState::new());
    let mut server =
        MoelithServer::bind("127.0.0.1:0", Arc::clone(&state)).expect("bind loopback server");
    let addr = server.local_addr();

    // a. GET /health -> 200 OK, model_loaded == false
    let health = send_http(addr, "GET", "/health", None);
    assert!(
        health.status_line.contains("200 OK"),
        "{}",
        health.status_line
    );
    let health_json: Value = serde_json::from_str(&health.body).expect("health json");
    assert_eq!(health_json["status"], "ok");
    assert_eq!(health_json["model_loaded"], false);

    // b. POST /v1/chat/completions while unloaded -> 409 Conflict
    let chat_req = serde_json::json!({
        "model": expected_model_id,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 8,
        "stream": false
    })
    .to_string();
    let unloaded_chat = send_http(addr, "POST", "/v1/chat/completions", Some(&chat_req));
    assert!(
        unloaded_chat.status_line.contains("409 Conflict"),
        "{}",
        unloaded_chat.status_line
    );

    // c. POST /v1/admin/load with real .mlt path -> 200 OK, loaded == true
    let load_req = serde_json::json!({
        "path": mlt_path.to_str().expect("utf8 mlt path"),
        "vram_budget_mb": 64,
        "ram_budget_mb": 128
    })
    .to_string();
    let load_resp = send_http(addr, "POST", "/v1/admin/load", Some(&load_req));
    assert!(
        load_resp.status_line.contains("200 OK"),
        "{}: {}",
        load_resp.status_line,
        load_resp.body
    );
    let load_json: Value = serde_json::from_str(&load_resp.body).expect("load json");
    assert_eq!(load_json["loaded"], true);
    assert_eq!(load_json["model_id"], expected_model_id);
    assert_eq!(load_json["arch"], "qwen3_moe");
    assert_eq!(load_json["tiles"], 3);

    // d. GET /v1/models -> 200 OK, lists loaded model
    let models_loaded = send_http(addr, "GET", "/v1/models", None);
    assert!(models_loaded.status_line.contains("200 OK"));
    let models_json: Value = serde_json::from_str(&models_loaded.body).expect("models json");
    let data = models_json["data"].as_array().expect("models data array");
    assert_eq!(data.len(), 1);
    assert_eq!(data[0]["id"], expected_model_id);
    assert_eq!(data[0]["arch"], "qwen3_moe");

    // e. POST /v1/chat/completions with "stream": true -> 200 OK, SSE chunks + data: [DONE]
    let sse_req = serde_json::json!({
        "model": expected_model_id,
        "messages": [{"role": "user", "content": "verify sse stream"}],
        "max_tokens": 8,
        "stream": true
    })
    .to_string();
    let sse_resp = send_http(addr, "POST", "/v1/chat/completions", Some(&sse_req));
    assert_sse_stream_valid(&sse_resp);

    // f. GET /metrics -> 200 OK, moelith_model_loaded 1 and moelith_vtm_nvme_reads_total >= 1
    let metrics = send_http(addr, "GET", "/metrics", None);
    assert_metrics_loaded_and_reads(&metrics);

    // g. POST /v1/admin/unload -> 200 OK, unloaded == true
    let unload_resp = send_http(addr, "POST", "/v1/admin/unload", Some("{}"));
    assert!(unload_resp.status_line.contains("200 OK"));
    let unload_json: Value = serde_json::from_str(&unload_resp.body).expect("unload json");
    assert_eq!(unload_json["unloaded"], true);

    // h. GET /v1/models -> 200 OK, data is empty []
    let models_unloaded = send_http(addr, "GET", "/v1/models", None);
    assert!(models_unloaded.status_line.contains("200 OK"));
    let models_unloaded_json: Value =
        serde_json::from_str(&models_unloaded.body).expect("unloaded models json");
    assert_eq!(models_unloaded_json["data"], serde_json::json!([]));

    server.shutdown();
    let _ = std::fs::remove_file(&mlt_path);
}
