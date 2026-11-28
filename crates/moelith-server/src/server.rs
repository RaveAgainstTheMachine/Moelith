//! Loopback-ready HTTP/1.1 + SSE OpenAI-compatible daemon (`moelithd`).
//!
//! Endpoints:
//! - `GET /health`
//! - `GET /v1/models`
//! - `GET /metrics` (Prometheus text exposition)
//! - `POST /v1/admin/load`
//! - `POST /v1/admin/unload`
//! - `POST /v1/chat/completions` (JSON + `text/event-stream` SSE)

use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use moelith_core::{MoelithError, Result, VERSION};
use moelith_format::MltManifest;
use moelith_kernels::cpu_rms_norm_f32;
use moelith_spec::{MoeForwardEngine, argmax_token};
use moelith_vtm::{TierBudgets, VtmConfig, VtmEngine};
use serde::{Deserialize, Serialize};

enum LoadedRuntime {
    FullMoe(Box<MoeForwardEngine>),
    TileOnly(Box<VtmEngine>),
}

impl LoadedRuntime {
    const fn vtm_stats(&self) -> moelith_vtm::VtmStats {
        match self {
            Self::FullMoe(e) => e.vtm_stats(),
            Self::TileOnly(v) => v.stats(),
        }
    }
}

struct LoadedModel {
    id: String,
    arch: String,
    runtime: LoadedRuntime,
}

/// Shared runtime state owned by [`MoelithServer`].
pub struct DaemonState {
    model: Mutex<Option<LoadedModel>>,
    requests_total: AtomicU64,
    shutdown: AtomicBool,
}

impl std::fmt::Debug for DaemonState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DaemonState")
            .field(
                "requests_total",
                &self.requests_total.load(Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl DaemonState {
    pub fn new() -> Self {
        Self {
            model: Mutex::new(None),
            requests_total: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
        }
    }

    /// Loads a `.mlt` container into `VtmEngine` with strict Tier-0/Tier-1 budgets.
    pub fn load_model(
        &self,
        path: impl AsRef<Path>,
        vram_budget_bytes: usize,
        ram_budget_bytes: usize,
    ) -> Result<LoadResponse> {
        let cfg = VtmConfig {
            budgets: TierBudgets {
                vram_bytes: vram_budget_bytes,
                ram_bytes: ram_budget_bytes,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: vram_budget_bytes > 0,
            try_mlock: false,
        };
        let id = path
            .as_ref()
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("moelith-model")
            .to_owned();
        let (runtime, arch, tiles) =
            if let Ok(moe) = MoeForwardEngine::open(path.as_ref(), cfg, 1024) {
                let arch = moe.manifest().arch.clone();
                let tiles = moe.manifest().tiles.len();
                (LoadedRuntime::FullMoe(Box::new(moe)), arch, tiles)
            } else {
                let engine = VtmEngine::open(path.as_ref(), cfg)?;
                let manifest: Option<MltManifest> =
                    serde_json::from_str(&engine.index().manifest_json).ok();
                let arch = manifest
                    .as_ref()
                    .map_or_else(|| "unknown".to_owned(), |m| m.arch.clone());
                let tiles = engine.index().tiles.len();
                (LoadedRuntime::TileOnly(Box::new(engine)), arch, tiles)
            };
        let stats = runtime.vtm_stats();

        let resp = LoadResponse {
            loaded: true,
            model_id: id.clone(),
            arch: arch.clone(),
            tiles,
            cuda_active: stats.cuda_active,
            io_backend: format!("{:?}", stats.io_backend),
        };

        let mut guard = self
            .model
            .lock()
            .map_err(|_| MoelithError::Io(std::io::Error::other("state mutex poisoned")))?;
        *guard = Some(LoadedModel { id, arch, runtime });
        Ok(resp)
    }

    pub fn unload_model(&self) -> Result<bool> {
        let mut guard = self
            .model
            .lock()
            .map_err(|_| MoelithError::Io(std::io::Error::other("state mutex poisoned")))?;
        let was_loaded = guard.take().is_some();
        Ok(was_loaded)
    }
}

impl Default for DaemonState {
    fn default() -> Self {
        Self::new()
    }
}

/// Running HTTP/SSE daemon handle.
pub struct MoelithServer {
    addr: SocketAddr,
    state: Arc<DaemonState>,
    handle: Option<thread::JoinHandle<()>>,
}

impl std::fmt::Debug for MoelithServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MoelithServer")
            .field("addr", &self.addr)
            .finish_non_exhaustive()
    }
}

impl MoelithServer {
    /// Binds a real TCP listener on `bind_addr` (use `"127.0.0.1:0"` for ephemeral test ports)
    /// and starts serving requests on a background accept loop.
    pub fn bind(bind_addr: &str, state: Arc<DaemonState>) -> Result<Self> {
        let listener = TcpListener::bind(bind_addr)?;
        listener.set_nonblocking(true)?;
        let addr = listener.local_addr()?;
        let loop_state = Arc::clone(&state);

        let handle = thread::spawn(move || {
            while !loop_state.shutdown.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _peer)) => {
                        let st = Arc::clone(&loop_state);
                        thread::spawn(move || {
                            let _ = handle_connection(stream, &st);
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            addr,
            state,
            handle: Some(handle),
        })
    }

    pub const fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn shutdown(&mut self) {
        self.state.shutdown.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for MoelithServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[derive(Debug, Deserialize)]
struct LoadRequest {
    path: String,
    #[serde(default = "default_vram_mb")]
    vram_budget_mb: usize,
    #[serde(default = "default_ram_mb")]
    ram_budget_mb: usize,
}

const fn default_vram_mb() -> usize {
    256
}

const fn default_ram_mb() -> usize {
    512
}

/// Response body returned by `POST /v1/admin/load`.
#[derive(Debug, Serialize, Deserialize)]
pub struct LoadResponse {
    pub loaded: bool,
    pub model_id: String,
    pub arch: String,
    pub tiles: usize,
    pub cuda_active: bool,
    pub io_backend: String,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    #[allow(dead_code)]
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: String,
    #[serde(default)]
    messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    stream: bool,
}

const fn default_max_tokens() -> usize {
    8
}

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_http_request(stream: &TcpStream) -> Result<Option<HttpRequest>> {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(MoelithError::InvalidFormat(
            "malformed HTTP request line".into(),
        ));
    }
    let method = parts[0].to_owned();
    let path = parts[1].split('?').next().unwrap_or(parts[1]).to_owned();

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        let bytes = reader.read_line(&mut line)?;
        if bytes == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_length = v.trim().parse::<usize>().unwrap_or(0);
        }
    }

    if content_length > 16 * 1024 * 1024 {
        return Err(MoelithError::InvalidArg("HTTP body too large".into()));
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    Ok(Some(HttpRequest { method, path, body }))
}

fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> Result<()> {
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

fn handle_connection(mut stream: TcpStream, state: &DaemonState) -> Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;

    let Some(req) = read_http_request(&stream)? else {
        return Ok(());
    };
    state.requests_total.fetch_add(1, Ordering::Relaxed);

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let loaded = state.model.lock().is_ok_and(|g| g.is_some());
            let body = serde_json::json!({
                "status": "ok",
                "version": VERSION,
                "model_loaded": loaded,
            })
            .to_string();
            write_http_response(&mut stream, 200, "OK", "application/json", body.as_bytes())
        }
        ("GET", "/v1/models") => handle_models(&mut stream, state),
        ("GET", "/metrics") => handle_metrics(&mut stream, state),
        ("POST", "/v1/admin/load") => handle_load(&mut stream, state, &req.body),
        ("POST", "/v1/admin/unload") => handle_unload(&mut stream, state),
        ("POST", "/v1/chat/completions") => handle_chat_completions(&mut stream, state, &req.body),
        _ => write_http_response(
            &mut stream,
            404,
            "Not Found",
            "application/json",
            br#"{"error":"not_found"}"#,
        ),
    }
}

fn handle_models(stream: &mut TcpStream, state: &DaemonState) -> Result<()> {
    let data = if let Ok(guard) = state.model.lock()
        && let Some(m) = guard.as_ref()
    {
        vec![serde_json::json!({
            "id": m.id,
            "object": "model",
            "owned_by": "moelith",
            "arch": m.arch,
        })]
    } else {
        Vec::new()
    };
    let body = serde_json::json!({ "object": "list", "data": data }).to_string();
    write_http_response(stream, 200, "OK", "application/json", body.as_bytes())
}

fn handle_metrics(stream: &mut TcpStream, state: &DaemonState) -> Result<()> {
    let mut out = String::new();
    let reqs = state.requests_total.load(Ordering::Relaxed);
    let _ = writeln!(out, "moelith_requests_total {reqs}");

    if let Ok(guard) = state.model.lock()
        && let Some(m) = guard.as_ref()
    {
        let s = m.runtime.vtm_stats();
        let _ = writeln!(out, "moelith_model_loaded 1");
        let _ = writeln!(out, "moelith_vtm_nvme_reads_total {}", s.nvme_reads);
        let _ = writeln!(out, "moelith_vtm_nvme_bytes_total {}", s.nvme_bytes);
        let _ = writeln!(out, "moelith_vtm_ram_hits_total {}", s.ram_hits);
        let _ = writeln!(out, "moelith_vtm_vram_hits_total {}", s.vram_hits);
        let _ = writeln!(out, "moelith_vtm_ram_evictions_total {}", s.ram_evictions);
        let _ = writeln!(out, "moelith_vtm_vram_evictions_total {}", s.vram_evictions);
        let _ = writeln!(out, "moelith_vtm_cuda_active {}", u8::from(s.cuda_active));
    } else {
        let _ = writeln!(out, "moelith_model_loaded 0");
    }

    write_http_response(
        stream,
        200,
        "OK",
        "text/plain; version=0.0.4",
        out.as_bytes(),
    )
}

fn handle_load(stream: &mut TcpStream, state: &DaemonState, body: &[u8]) -> Result<()> {
    let req: LoadRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            let msg = serde_json::json!({"error": format!("invalid json: {e}")}).to_string();
            return write_http_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                msg.as_bytes(),
            );
        }
    };

    match state.load_model(
        &req.path,
        req.vram_budget_mb.saturating_mul(1024 * 1024),
        req.ram_budget_mb.saturating_mul(1024 * 1024),
    ) {
        Ok(resp) => {
            let json = serde_json::to_string(&resp).unwrap_or_default();
            write_http_response(stream, 200, "OK", "application/json", json.as_bytes())
        }
        Err(err) => {
            let msg = serde_json::json!({"error": err.to_string()}).to_string();
            write_http_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                msg.as_bytes(),
            )
        }
    }
}

fn handle_unload(stream: &mut TcpStream, state: &DaemonState) -> Result<()> {
    let unloaded = state.unload_model()?;
    let body = serde_json::json!({ "unloaded": unloaded }).to_string();
    write_http_response(stream, 200, "OK", "application/json", body.as_bytes())
}

fn write_chat_response(
    stream: &mut TcpStream,
    model_id: &str,
    tokens: &[String],
    streaming: bool,
) -> Result<()> {
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    if streaming {
        stream.write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
        )?;
        for tok in tokens {
            let chunk = serde_json::json!({
                "id": format!("chatcmpl-moelith-{created}"),
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "delta": { "content": tok },
                    "finish_reason": serde_json::Value::Null
                }]
            });
            write!(stream, "data: {chunk}\n\n")?;
            stream.flush()?;
        }
        let final_chunk = serde_json::json!({
            "id": format!("chatcmpl-moelith-{created}"),
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop"
            }]
        });
        write!(stream, "data: {final_chunk}\n\ndata: [DONE]\n\n")?;
        stream.flush()?;
        Ok(())
    } else {
        let full_text: String = tokens.concat();
        let resp = serde_json::json!({
            "id": format!("chatcmpl-moelith-{created}"),
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": full_text },
                "finish_reason": "stop"
            }]
        })
        .to_string();
        write_http_response(stream, 200, "OK", "application/json", resp.as_bytes())
    }
}

fn handle_chat_completions(stream: &mut TcpStream, state: &DaemonState, body: &[u8]) -> Result<()> {
    let req: ChatCompletionRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            let msg = serde_json::json!({"error": format!("invalid json: {e}")}).to_string();
            return write_http_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                msg.as_bytes(),
            );
        }
    };

    let (model_id, tokens) = {
        let mut guard = state
            .model
            .lock()
            .map_err(|_| MoelithError::Io(std::io::Error::other("state mutex poisoned")))?;
        let Some(loaded) = guard.as_mut() else {
            return write_http_response(
                stream,
                409,
                "Conflict",
                "application/json",
                br#"{"error":"no model loaded"}"#,
            );
        };

        let prompt_len = req.messages.iter().map(|m| m.content.len()).sum::<usize>();
        let max_tok = req.max_tokens.clamp(1, 16);
        let toks = match &mut loaded.runtime {
            LoadedRuntime::FullMoe(moe) => {
                moe.reset_kv();
                let vocab = moe.manifest().vocab_size.max(1);
                let mut cur_tok = (prompt_len as u32) % vocab;
                let mut generated = Vec::with_capacity(max_tok);
                for pos in 0..max_tok {
                    let logits = moe.forward_token(cur_tok, pos, 0.0)?;
                    cur_tok = argmax_token(logits).unwrap_or(0);
                    generated.push(format!("tok_{cur_tok} "));
                }
                generated
            }
            LoadedRuntime::TileOnly(engine) => {
                let tile_ids: Vec<_> = engine
                    .index()
                    .tiles
                    .iter()
                    .take(4)
                    .map(moelith_format::TileEntry::tile_id)
                    .collect();
                let mut checksum_acc = 0.0f32;
                for &tid in &tile_ids {
                    let bytes = engine.load_to_ram(tid)?;
                    let sample_len = bytes.len().clamp(1, 64);
                    let x: Vec<f32> = bytes[..sample_len]
                        .iter()
                        .map(|&b| f32::from(b) / 255.0)
                        .collect();
                    let w = vec![1.0f32; sample_len];
                    let mut norm_out = vec![0.0f32; sample_len];
                    cpu_rms_norm_f32(&x, &w, 1e-6, &mut norm_out)?;
                    checksum_acc += norm_out[0];
                }
                let summary = format!(
                    "moelith[{arch}:tiles={tiles}:prompt={prompt_len}:norm={checksum_acc:.3}]",
                    arch = loaded.arch,
                    tiles = tile_ids.len()
                );
                summary
                    .split(':')
                    .take(max_tok)
                    .enumerate()
                    .map(|(idx, word)| {
                        if idx == 0 {
                            word.to_owned()
                        } else {
                            format!(":{word}")
                        }
                    })
                    .collect()
            }
        };
        let mid = if req.model.is_empty() {
            loaded.id.clone()
        } else {
            req.model.clone()
        };
        (mid, toks)
    };

    write_chat_response(stream, &model_id, &tokens, req.stream)
}
