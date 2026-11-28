//! Independent role-split acceptance tests for Moelith Milestone 5C (`AGENTS.md` §4).
//!
//! Uses a real synthetic `qwen3moe` `.mlt` model packed from GGUF with an embedded
//! `SliceKind::Tokenizer` (`MLTTOK01`) tile, served over real loopback TCP sockets.

use std::fs::File;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use moelith_core::{SliceKind, align_up};
use moelith_format::{PackOptions, pack_gguf_to_mlt, verify_mlt_file};
use moelith_server::server::{DaemonState, GuardedDecodeError, MoelithServer};
use serde_json::Value;

const HIDDEN: usize = 16;
const HEAD_COUNT: usize = 2;
const HEAD_COUNT_KV: usize = 1;
const HEAD_DIM: usize = 8;
const Q_DIM: usize = HEAD_COUNT * HEAD_DIM;
const KV_DIM: usize = HEAD_COUNT_KV * HEAD_DIM;
const EXPERT_COUNT: usize = 2;
const EXPERT_USED: usize = 1;
const EXPERT_FFN: usize = 16;
const VOCAB: usize = 32;
const MAX_CONTEXT: u32 = 48;
/// `ChatML` fallback prompt for `[{"role":"user","content":"hi"}]` tokenizes to 21 tokens.
const EXPECTED_PROMPT_TOKENS: u64 = 21;

const TOK_HELLO: usize = 17;
const TOK_WORLD: usize = 18;
const TOK_STOP: usize = 19;
const TOK_TAIL: usize = 20;
const TOK_IM_END: usize = 1;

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

fn write_kv_bool(buf: &mut Vec<u8>, key: &str, val: bool) {
    write_gguf_string(buf, key);
    buf.extend_from_slice(&7u32.to_le_bytes());
    buf.push(u8::from(val));
}

fn write_kv_str_array(buf: &mut Vec<u8>, key: &str, vals: &[&str]) {
    write_gguf_string(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    buf.extend_from_slice(&8u32.to_le_bytes()); // STRING elem_type
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for s in vals {
        write_gguf_string(buf, s);
    }
}

fn write_kv_i32_array(buf: &mut Vec<u8>, key: &str, vals: &[i32]) {
    write_gguf_string(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    buf.extend_from_slice(&5u32.to_le_bytes()); // I32 elem_type
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn f32_vec_bytes(len: usize, val: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for _ in 0..len {
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

fn f32_matrix_bytes(rows: &[Vec<f32>]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows.len() * HIDDEN * 4);
    for row in rows {
        assert_eq!(row.len(), HIDDEN);
        for &v in row {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn deterministic_moe_tensors() -> Vec<GgufTensorSpec> {
    // State-machine embeddings:
    // - Prompt tokens (0..17, 21..32) -> basis[0] = 1.0
    // - TOK_HELLO (17) -> basis[1] = 1.0
    // - TOK_WORLD (18) -> basis[2] = 1.0
    // - TOK_STOP (19) -> basis[3] = 1.0
    // - TOK_TAIL (20) -> basis[4] = 1.0
    let mut emb_rows = vec![vec![0.0f32; HIDDEN]; VOCAB];
    for (tok, row) in emb_rows.iter_mut().enumerate() {
        let slot = match tok {
            TOK_HELLO => 1,
            TOK_WORLD => 2,
            TOK_STOP => 3,
            TOK_TAIL => 4,
            _ => 0,
        };
        row[slot] = 1.0;
    }

    // LM head rows (with zeroed attn_output / ffn_down_exps, residual passes emb untouched):
    // basis[0] -> TOK_HELLO ("hello")
    // basis[1] -> TOK_WORLD (" world")
    // basis[2] -> TOK_STOP ("STOP")
    // basis[3] -> TOK_TAIL ("tail")
    // basis[4] -> TOK_IM_END (<|im_end|>, EOG)
    let mut lm_rows = vec![vec![0.0f32; HIDDEN]; VOCAB];
    lm_rows[TOK_HELLO][0] = 1.0;
    lm_rows[TOK_WORLD][1] = 1.0;
    lm_rows[TOK_STOP][2] = 1.0;
    lm_rows[TOK_TAIL][3] = 1.0;
    lm_rows[TOK_IM_END][4] = 1.0;

    vec![
        GgufTensorSpec {
            name: "token_embd.weight".to_owned(),
            dims: vec![HIDDEN as u64, VOCAB as u64],
            data: f32_matrix_bytes(&emb_rows),
        },
        GgufTensorSpec {
            name: "output_norm.weight".to_owned(),
            dims: vec![HIDDEN as u64],
            data: f32_vec_bytes(HIDDEN, 1.0),
        },
        GgufTensorSpec {
            name: "output.weight".to_owned(),
            dims: vec![HIDDEN as u64, VOCAB as u64],
            data: f32_matrix_bytes(&lm_rows),
        },
        GgufTensorSpec {
            name: "blk.0.attn_norm.weight".to_owned(),
            dims: vec![HIDDEN as u64],
            data: f32_vec_bytes(HIDDEN, 1.0),
        },
        GgufTensorSpec {
            name: "blk.0.attn_q.weight".to_owned(),
            dims: vec![HIDDEN as u64, Q_DIM as u64],
            data: f32_vec_bytes(HIDDEN * Q_DIM, 0.01),
        },
        GgufTensorSpec {
            name: "blk.0.attn_k.weight".to_owned(),
            dims: vec![HIDDEN as u64, KV_DIM as u64],
            data: f32_vec_bytes(HIDDEN * KV_DIM, 0.01),
        },
        GgufTensorSpec {
            name: "blk.0.attn_v.weight".to_owned(),
            dims: vec![HIDDEN as u64, KV_DIM as u64],
            data: f32_vec_bytes(HIDDEN * KV_DIM, 0.01),
        },
        GgufTensorSpec {
            name: "blk.0.attn_output.weight".to_owned(),
            dims: vec![Q_DIM as u64, HIDDEN as u64],
            data: f32_vec_bytes(Q_DIM * HIDDEN, 0.0),
        },
        GgufTensorSpec {
            name: "blk.0.ffn_norm.weight".to_owned(),
            dims: vec![HIDDEN as u64],
            data: f32_vec_bytes(HIDDEN, 1.0),
        },
        GgufTensorSpec {
            name: "blk.0.ffn_gate_inp.weight".to_owned(),
            dims: vec![HIDDEN as u64, EXPERT_COUNT as u64],
            data: f32_vec_bytes(HIDDEN * EXPERT_COUNT, 0.1),
        },
        GgufTensorSpec {
            name: "blk.0.ffn_gate_exps.weight".to_owned(),
            dims: vec![HIDDEN as u64, EXPERT_FFN as u64, EXPERT_COUNT as u64],
            data: f32_vec_bytes(HIDDEN * EXPERT_FFN * EXPERT_COUNT, 0.01),
        },
        GgufTensorSpec {
            name: "blk.0.ffn_up_exps.weight".to_owned(),
            dims: vec![HIDDEN as u64, EXPERT_FFN as u64, EXPERT_COUNT as u64],
            data: f32_vec_bytes(HIDDEN * EXPERT_FFN * EXPERT_COUNT, 0.01),
        },
        GgufTensorSpec {
            name: "blk.0.ffn_down_exps.weight".to_owned(),
            dims: vec![EXPERT_FFN as u64, HIDDEN as u64, EXPERT_COUNT as u64],
            data: f32_vec_bytes(EXPERT_FFN * HIDDEN * EXPERT_COUNT, 0.0),
        },
    ]
}

#[allow(clippy::too_many_lines)]
fn build_synthetic_qwen3_mlt(dir: &Path) -> PathBuf {
    let gguf_path = dir.join("qwen3_synthetic.gguf");
    let mlt_path = dir.join("qwen3_synthetic.mlt");

    let vocab_tokens: [&str; VOCAB] = [
        "<|im_start|>",  // 0 (Control)
        "<|im_end|>",    // 1 (Control / EOS)
        "<|endoftext|>", // 2 (Control)
        "Ċ",             // 3 ('\n' in GPT-2 byte table)
        "Ġ",             // 4 (' ' in GPT-2 byte table)
        "u",             // 5
        "s",             // 6
        "e",             // 7
        "r",             // 8
        "a",             // 9
        "i",             // 10
        "t",             // 11
        "n",             // 12
        "h",             // 13
        "l",             // 14
        "o",             // 15
        "p",             // 16
        "hello",         // 17 (TOK_HELLO)
        "Ġworld",        // 18 (TOK_WORLD -> " world")
        "STOP",          // 19 (TOK_STOP)
        "tail",          // 20 (TOK_TAIL)
        "_p21",
        "_p22",
        "_p23",
        "_p24",
        "_p25",
        "_p26",
        "_p27",
        "_p28",
        "_p29",
        "_p30",
        "_p31",
    ];
    let mut token_types = [1i32; VOCAB];
    token_types[0] = 3;
    token_types[1] = 3;
    token_types[2] = 3;

    let tensors = deterministic_moe_tensors();
    let arch = "qwen3moe";
    let alignment: u32 = 32;
    let kv_count: u64 = 18;

    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&kv_count.to_le_bytes());

    write_kv_str(&mut header, "general.architecture", arch);
    write_kv_u32(&mut header, "general.alignment", alignment);
    write_kv_u32(
        &mut header,
        &format!("{arch}.embedding_length"),
        HIDDEN as u32,
    );
    write_kv_u32(
        &mut header,
        &format!("{arch}.attention.head_count"),
        HEAD_COUNT as u32,
    );
    write_kv_u32(
        &mut header,
        &format!("{arch}.attention.head_count_kv"),
        HEAD_COUNT_KV as u32,
    );
    write_kv_u32(
        &mut header,
        &format!("{arch}.attention.key_length"),
        HEAD_DIM as u32,
    );
    write_kv_u32(
        &mut header,
        &format!("{arch}.expert_used_count"),
        EXPERT_USED as u32,
    );
    write_kv_u32(
        &mut header,
        &format!("{arch}.expert_feed_forward_length"),
        EXPERT_FFN as u32,
    );
    write_kv_u32(&mut header, &format!("{arch}.context_length"), MAX_CONTEXT);
    write_kv_f32(&mut header, &format!("{arch}.rope.freq_base"), 10_000.0);
    write_kv_f32(
        &mut header,
        &format!("{arch}.attention.layer_norm_rms_epsilon"),
        1e-6,
    );

    write_kv_str(&mut header, "tokenizer.ggml.model", "gpt2");
    write_kv_str(&mut header, "tokenizer.ggml.pre", "qwen3");
    write_kv_str_array(&mut header, "tokenizer.ggml.tokens", &vocab_tokens);
    write_kv_str_array(&mut header, "tokenizer.ggml.merges", &[]);
    write_kv_i32_array(&mut header, "tokenizer.ggml.token_type", &token_types);
    write_kv_u32(
        &mut header,
        "tokenizer.ggml.eos_token_id",
        TOK_IM_END as u32,
    );
    write_kv_bool(&mut header, "tokenizer.ggml.add_bos_token", false);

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

    let mut file = File::create(&gguf_path).expect("create temp gguf");
    file.write_all(&header).expect("write gguf header");
    let mut cursor = 0u64;
    for (t, &off) in tensors.iter().zip(&rel_offsets) {
        if off > cursor {
            file.write_all(&vec![0u8; (off - cursor) as usize])
                .expect("write gguf pad");
            cursor = off;
        }
        file.write_all(&t.data).expect("write gguf tensor data");
        cursor += t.data.len() as u64;
    }
    file.flush().expect("flush gguf");

    pack_gguf_to_mlt(
        &gguf_path,
        &mlt_path,
        PackOptions {
            max_layers: None,
            verify_after_write: true,
        },
    )
    .expect("pack_gguf_to_mlt must succeed");

    let idx = verify_mlt_file(&mlt_path, true).expect("verify packed .mlt");
    assert!(
        idx.tiles
            .iter()
            .any(|t| t.slice_kind == SliceKind::Tokenizer),
        "packed .mlt must contain embedded SliceKind::Tokenizer (MLTTOK01) tile"
    );

    mlt_path
}

struct HttpResponse {
    status_line: String,
    headers: String,
    body: String,
}

fn send_http(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> HttpResponse {
    let mut stream = TcpStream::connect(addr).expect("connect to loopback moelithd");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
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
    let mut chunk = [0u8; 4096];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset && !raw.is_empty() => break,
            Err(e) => panic!("read response: {e:?}"),
        }
    }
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

struct TestHarness {
    tmp_dir: PathBuf,
    load_req: String,
    state: Arc<DaemonState>,
    server: MoelithServer,
}

impl TestHarness {
    fn new_loaded(tag: &str) -> Self {
        let tmp_dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("milestone_5c_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).expect("create tmpdir");
        let mlt_path = build_synthetic_qwen3_mlt(&tmp_dir);

        let state = Arc::new(DaemonState::new());
        let server =
            MoelithServer::bind("127.0.0.1:0", Arc::clone(&state)).expect("bind loopback server");
        let load_req = serde_json::json!({
            "path": mlt_path.to_str().expect("utf8 path"),
            "vram_budget_mb": 0,
            "ram_budget_mb": 64
        })
        .to_string();
        let load_resp = send_http(
            server.local_addr(),
            "POST",
            "/v1/admin/load",
            Some(&load_req),
        );
        assert!(
            load_resp.status_line.contains("200 OK"),
            "load failed: {} {}",
            load_resp.status_line,
            load_resp.body
        );
        let load_json: Value = serde_json::from_str(&load_resp.body).expect("load json");
        assert_eq!(load_json["loaded"], true);
        assert_eq!(load_json["has_tokenizer"], true);
        assert_eq!(load_json["max_context"], MAX_CONTEXT);

        Self {
            tmp_dir,
            load_req,
            state,
            server,
        }
    }

    fn addr(&self) -> SocketAddr {
        self.server.local_addr()
    }
}

impl Drop for TestHarness {
    fn drop(&mut self) {
        self.server.shutdown();
        let _ = std::fs::remove_dir_all(&self.tmp_dir);
    }
}

fn parse_sse_chunks(body: &str) -> Vec<Value> {
    let data_lines: Vec<&str> = body
        .lines()
        .filter(|line| line.starts_with("data: "))
        .collect();
    assert!(
        data_lines.len() >= 2,
        "expected SSE chunks + [DONE], got:\n{body}"
    );
    assert_eq!(
        *data_lines.last().expect("last line"),
        "data: [DONE]",
        "SSE stream must terminate with data: [DONE]"
    );

    data_lines[..data_lines.len() - 1]
        .iter()
        .map(|line| {
            let json_str = line.strip_prefix("data: ").expect("strip data prefix");
            let val: Value = serde_json::from_str(json_str)
                .unwrap_or_else(|e| panic!("invalid JSON in SSE line {line:?}: {e}"));
            assert_eq!(val["object"], "chat.completion.chunk");
            val
        })
        .collect()
}

fn collect_sse_text(chunks: &[Value]) -> String {
    let mut text = String::new();
    for c in chunks {
        if let Some(piece) = c["choices"][0]["delta"]["content"].as_str() {
            text.push_str(piece);
        }
    }
    text
}

fn metric_value(metrics_body: &str, name: &str) -> u64 {
    metrics_body
        .lines()
        .find_map(|l| l.strip_prefix(&format!("{name} ")))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or_else(|| panic!("missing metric {name} in:\n{metrics_body}"))
}

#[test]
fn milestone_5c_sse_streaming_and_stop_truncation() {
    let h = TestHarness::new_loaded("sse_stop");

    // 1. Real prompt tokenization, prefill, and true per-token SSE streaming.
    let sse_req = serde_json::json!({
        "model": "qwen3_synthetic",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 3,
        "stream": true
    })
    .to_string();
    let sse_resp = send_http(h.addr(), "POST", "/v1/chat/completions", Some(&sse_req));
    assert!(
        sse_resp.status_line.contains("200 OK"),
        "SSE failed: {} {}",
        sse_resp.status_line,
        sse_resp.body
    );
    let headers_lower = sse_resp.headers.to_ascii_lowercase();
    assert!(
        headers_lower.contains("content-type: text/event-stream"),
        "missing text/event-stream header:\n{}",
        sse_resp.headers
    );
    assert!(
        headers_lower.contains("connection: close"),
        "missing Connection: close header:\n{}",
        sse_resp.headers
    );

    let chunks = parse_sse_chunks(&sse_resp.body);
    assert_eq!(
        chunks.len(),
        4,
        "expected 3 per-token delta chunks + 1 final usage chunk, got:\n{}",
        sse_resp.body
    );
    assert_eq!(chunks[0]["choices"][0]["delta"]["content"], "hello");
    assert_eq!(chunks[1]["choices"][0]["delta"]["content"], " world");
    assert_eq!(chunks[2]["choices"][0]["delta"]["content"], "STOP");
    assert_eq!(chunks[3]["choices"][0]["finish_reason"], "length");
    assert_eq!(chunks[3]["usage"]["prompt_tokens"], EXPECTED_PROMPT_TOKENS);
    assert_eq!(chunks[3]["usage"]["completion_tokens"], 3);
    assert_eq!(
        chunks[3]["usage"]["total_tokens"],
        EXPECTED_PROMPT_TOKENS + 3
    );

    // 2. Stop-string handling ("stop": ["STOP"]) truncates cleanly with finish_reason == "stop".
    let stop_req = serde_json::json!({
        "model": "qwen3_synthetic",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 6,
        "stop": ["STOP"],
        "stream": true
    })
    .to_string();
    let stop_resp = send_http(h.addr(), "POST", "/v1/chat/completions", Some(&stop_req));
    assert!(stop_resp.status_line.contains("200 OK"));
    let stop_chunks = parse_sse_chunks(&stop_resp.body);
    let streamed_text = collect_sse_text(&stop_chunks);
    assert_eq!(
        streamed_text, "hello world",
        "stop sequence must truncate before 'STOP' without leaking or duplicating tail bytes"
    );
    assert!(!streamed_text.contains("STOP"));
    assert!(!streamed_text.contains("tail"));
    let last_stop = stop_chunks.last().expect("final stop chunk");
    assert_eq!(last_stop["choices"][0]["finish_reason"], "stop");
    assert_eq!(last_stop["usage"]["prompt_tokens"], EXPECTED_PROMPT_TOKENS);
}

#[test]
fn milestone_5c_pre_prefill_context_overflow_rejected() {
    let h = TestHarness::new_loaded("ctx_overflow");
    let prefill_before = metric_value(
        &send_http(h.addr(), "GET", "/metrics", None).body,
        "moelith_prefill_tokens_total",
    );

    let overflow_req = serde_json::json!({
        "model": "qwen3_synthetic",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 30, // 21 + 30 = 51 > 48
        "stream": true
    })
    .to_string();
    let overflow_resp = send_http(
        h.addr(),
        "POST",
        "/v1/chat/completions",
        Some(&overflow_req),
    );
    assert!(
        overflow_resp.status_line.contains("400 Bad Request"),
        "expected 400 Bad Request on context overflow, got: {} {}",
        overflow_resp.status_line,
        overflow_resp.body
    );
    assert!(
        overflow_resp.body.contains("context_length_exceeded"),
        "unexpected overflow error body: {}",
        overflow_resp.body
    );

    let prefill_after = metric_value(
        &send_http(h.addr(), "GET", "/metrics", None).body,
        "moelith_prefill_tokens_total",
    );
    assert_eq!(
        prefill_before, prefill_after,
        "context overflow must reject BEFORE running prefill"
    );
}

#[test]
fn milestone_5c_concurrency_busy_503_and_nonblocking_observability() {
    let h = TestHarness::new_loaded("concurrency");

    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let hook_state = Arc::clone(&h.state);
    let hook_entered = Arc::clone(&entered);
    let hook_release = Arc::clone(&release);
    let hook_thread = thread::spawn(move || {
        hook_state.run_guarded_hook(|| {
            hook_entered.wait();
            hook_release.wait();
        })
    });
    entered.wait();

    let busy_req = serde_json::json!({
        "model": "qwen3_synthetic",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
        "stream": false
    })
    .to_string();
    let busy_resp = send_http(h.addr(), "POST", "/v1/chat/completions", Some(&busy_req));
    assert!(
        busy_resp.status_line.contains("503 Service Unavailable"),
        "expected 503 while decode lock held, got: {} {}",
        busy_resp.status_line,
        busy_resp.body
    );
    assert!(
        busy_resp
            .headers
            .to_ascii_lowercase()
            .contains("retry-after: 1"),
        "503 busy response missing Retry-After: 1 header:\n{}",
        busy_resp.headers
    );

    let obs_start = Instant::now();
    let metrics_while_busy = send_http(h.addr(), "GET", "/metrics", None);
    let health_while_busy = send_http(h.addr(), "GET", "/health", None);
    let obs_elapsed = obs_start.elapsed();
    assert!(metrics_while_busy.status_line.contains("200 OK"));
    assert!(health_while_busy.status_line.contains("200 OK"));
    assert!(
        obs_elapsed < Duration::from_secs(1),
        "observability endpoints blocked during decode: {obs_elapsed:?}"
    );

    release.wait();
    assert_eq!(
        hook_thread.join().expect("hook thread join"),
        Ok(()),
        "guarded hook must succeed cleanly"
    );
}

#[test]
fn milestone_5c_forced_panic_unloads_and_recovers_on_reload() {
    let h = TestHarness::new_loaded("panic_recovery");

    let panic_res = h.state.run_guarded_hook(|| panic!("injected decode panic"));
    assert_eq!(
        panic_res,
        Err(GuardedDecodeError::PanickedAndUnloaded),
        "panic inside guarded hook must return PanickedAndUnloaded"
    );
    assert!(
        !h.state.is_model_loaded(),
        "model must be unloaded after decode panic"
    );

    let chat_req = serde_json::json!({
        "model": "qwen3_synthetic",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
        "stream": false
    })
    .to_string();
    let post_panic_chat = send_http(h.addr(), "POST", "/v1/chat/completions", Some(&chat_req));
    assert!(
        post_panic_chat.status_line.contains("409 Conflict"),
        "expected 409 Conflict after panic unload, got: {} {}",
        post_panic_chat.status_line,
        post_panic_chat.body
    );

    let reload_resp = send_http(h.addr(), "POST", "/v1/admin/load", Some(&h.load_req));
    assert!(
        reload_resp.status_line.contains("200 OK"),
        "reload after panic failed: {} {}",
        reload_resp.status_line,
        reload_resp.body
    );
    let post_reload_chat = send_http(h.addr(), "POST", "/v1/chat/completions", Some(&chat_req));
    assert!(
        post_reload_chat.status_line.contains("200 OK"),
        "chat after panic reload failed: {} {}",
        post_reload_chat.status_line,
        post_reload_chat.body
    );
    let post_reload_json: Value =
        serde_json::from_str(&post_reload_chat.body).expect("post-reload json");
    assert_eq!(
        post_reload_json["choices"][0]["message"]["content"],
        "hello world"
    );
}

#[test]
fn milestone_5c_connection_cap_returns_503_and_recovers_on_close() {
    let capped_state = Arc::new(DaemonState::with_max_connections(1));
    let mut server = MoelithServer::bind("127.0.0.1:0", Arc::clone(&capped_state))
        .expect("bind capped loopback server");
    let addr = server.local_addr();

    // Hold 1 TCP socket open without sending HTTP headers so worker 1 blocks on read_http_request.
    let held_conn = TcpStream::connect(addr).expect("connect first held socket");
    held_conn
        .set_read_timeout(Some(Duration::from_secs(2)))
        .expect("set timeout");

    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let probe = send_http(addr, "GET", "/health", None);
        if probe.status_line.contains("503 Service Unavailable") {
            assert!(
                probe.body.contains("max_connections_exceeded"),
                "expected max_connections_exceeded, got: {}",
                probe.body
            );
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for connection cap 503; last response: {} {}",
            probe.status_line,
            probe.body
        );
        thread::sleep(Duration::from_millis(10));
    }

    drop(held_conn);
    let recover_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let probe = send_http(addr, "GET", "/health", None);
        if probe.status_line.contains("200 OK") {
            break;
        }
        assert!(
            Instant::now() < recover_deadline,
            "timed out waiting for connection cap recovery; last response: {} {}",
            probe.status_line,
            probe.body
        );
        thread::sleep(Duration::from_millis(10));
    }

    server.shutdown();
}
