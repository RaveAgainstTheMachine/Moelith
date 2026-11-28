//! Loopback-ready HTTP/1.1 + SSE OpenAI-compatible daemon (`moelithd`).
//!
//! Endpoints:
//! - `GET /health` (lock-free)
//! - `GET /v1/models` (lock-free metadata snapshot)
//! - `GET /metrics` (lock-free Prometheus text exposition)
//! - `POST /v1/admin/load`
//! - `POST /v1/admin/unload`
//! - `POST /v1/chat/completions` (JSON + true per-token `text/event-stream` SSE)

use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, TryLockError};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use moelith_core::{MoelithError, Result, VERSION};
use moelith_format::{BpeTokenizer, ChatMessageInput, MltManifest, read_mlt_tokenizer};
use moelith_spec::{ComputeBackend, MoeForwardEngine, QuantPlacementSummary};
use moelith_vtm::{TierBudgets, VtmConfig, VtmEngine, VtmStats};
use serde::{Deserialize, Serialize};

/// Default load-time context cap (`4096` tokens ≈ `1.12 GiB` F32 KV on Qwen3-4B).
pub const DEFAULT_MAX_CONTEXT: usize = 4096;
/// Hard cap on simultaneous TCP connections served by `moelithd`.
pub const DEFAULT_MAX_CONNECTIONS: usize = 32;

enum LoadedRuntime {
    FullMoe {
        engine: Box<MoeForwardEngine>,
        tokenizer: Option<Box<BpeTokenizer>>,
    },
    TileOnly(Box<VtmEngine>),
}

impl LoadedRuntime {
    const fn vtm_stats(&self) -> VtmStats {
        match self {
            Self::FullMoe { engine, .. } => engine.vtm_stats(),
            Self::TileOnly(v) => v.stats(),
        }
    }

    const fn cuda_cpu_fallback_ops(&self) -> u64 {
        match self {
            Self::FullMoe { engine, .. } => engine.cuda_cpu_fallback_ops(),
            Self::TileOnly(_) => 0,
        }
    }
}

struct LoadedModel {
    id: String,
    runtime: LoadedRuntime,
}

#[derive(Debug, Default)]
struct AtomicMetrics {
    model_loaded: AtomicBool,
    nvme_reads: AtomicU64,
    nvme_bytes: AtomicU64,
    ram_hits: AtomicU64,
    vram_hits: AtomicU64,
    ram_evictions: AtomicU64,
    vram_evictions: AtomicU64,
    cuda_active: AtomicBool,
    compute_backend_cuda: AtomicBool,
    cuda_cpu_fallback_ops: AtomicU64,
    tokens_generated: AtomicU64,
    prefill_tokens_total: AtomicU64,
}

impl AtomicMetrics {
    fn sync_from_stats(&self, s: VtmStats, cuda_cpu_fallback_ops: u64) {
        self.model_loaded.store(true, Ordering::Release);
        self.nvme_reads.store(s.nvme_reads, Ordering::Relaxed);
        self.nvme_bytes.store(s.nvme_bytes, Ordering::Relaxed);
        self.ram_hits.store(s.ram_hits, Ordering::Relaxed);
        self.vram_hits.store(s.vram_hits, Ordering::Relaxed);
        self.ram_evictions.store(s.ram_evictions, Ordering::Relaxed);
        self.vram_evictions
            .store(s.vram_evictions, Ordering::Relaxed);
        self.cuda_active.store(s.cuda_active, Ordering::Relaxed);
        self.cuda_cpu_fallback_ops
            .store(cuda_cpu_fallback_ops, Ordering::Relaxed);
    }

    fn clear_model(&self) {
        self.model_loaded.store(false, Ordering::Release);
    }
}

#[derive(Debug, Clone)]
struct ModelInfoSnapshot {
    id: String,
    arch: String,
    max_context: usize,
    has_tokenizer: bool,
    compute_backend: String,
    quant_placement: QuantPlacementSummary,
}

/// Shared runtime state owned by [`MoelithServer`].
pub struct DaemonState {
    model: Mutex<Option<LoadedModel>>,
    model_info: RwLock<Option<ModelInfoSnapshot>>,
    metrics: AtomicMetrics,
    requests_total: AtomicU64,
    active_connections: AtomicUsize,
    max_connections: usize,
    shutdown: AtomicBool,
}

impl std::fmt::Debug for DaemonState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DaemonState")
            .field(
                "requests_total",
                &self.requests_total.load(Ordering::Relaxed),
            )
            .field(
                "active_connections",
                &self.active_connections.load(Ordering::Relaxed),
            )
            .field("max_connections", &self.max_connections)
            .finish_non_exhaustive()
    }
}

/// Options for [`DaemonState::load_model_with_options`].
#[derive(Debug, Clone, Copy)]
pub struct LoadOptions {
    pub vram_budget_bytes: usize,
    pub ram_budget_bytes: usize,
    pub max_context: Option<usize>,
    pub allow_tile_only: bool,
    pub strict_cuda: bool,
}

impl DaemonState {
    pub fn new() -> Self {
        Self::with_max_connections(DEFAULT_MAX_CONNECTIONS)
    }

    pub fn with_max_connections(max_connections: usize) -> Self {
        Self {
            model: Mutex::new(None),
            model_info: RwLock::new(None),
            metrics: AtomicMetrics::default(),
            requests_total: AtomicU64::new(0),
            active_connections: AtomicUsize::new(0),
            max_connections: max_connections.max(1),
            shutdown: AtomicBool::new(false),
        }
    }

    /// Loads a `.mlt` container with default context cap (`4096`) and strict error surfacing.
    pub fn load_model(
        &self,
        path: impl AsRef<Path>,
        vram_budget_bytes: usize,
        ram_budget_bytes: usize,
    ) -> Result<LoadResponse> {
        self.load_model_with_options(
            path,
            LoadOptions {
                vram_budget_bytes,
                ram_budget_bytes,
                max_context: None,
                allow_tile_only: false,
                strict_cuda: false,
            },
        )
    }

    /// Loads a `.mlt` container into `MoeForwardEngine` (or `TileOnly` only when explicitly enabled).
    #[allow(clippy::too_many_lines)]
    pub fn load_model_with_options(
        &self,
        path: impl AsRef<Path>,
        opts: LoadOptions,
    ) -> Result<LoadResponse> {
        let cfg = VtmConfig {
            budgets: TierBudgets {
                vram_bytes: opts.vram_budget_bytes,
                ram_bytes: opts.ram_budget_bytes,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: opts.vram_budget_bytes > 0,
            try_mlock: false,
        };
        let id = path
            .as_ref()
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("moelith-model")
            .to_owned();

        // Peek manifest first to determine real context_length cap (default 4096).
        let idx = moelith_format::verify_mlt_file(path.as_ref(), false)?;
        let parsed_manifest: Option<MltManifest> = serde_json::from_str(&idx.manifest_json).ok();
        let model_ctx = parsed_manifest
            .as_ref()
            .map_or(0, |m| m.context_length as usize);
        let requested_ctx = opts.max_context.unwrap_or(DEFAULT_MAX_CONTEXT).max(1);
        let effective_ctx = if model_ctx > 0 {
            requested_ctx.min(model_ctx)
        } else {
            requested_ctx
        };

        let env_strict = std::env::var("MOELITH_CUDA_STRICT")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let strict_cuda = opts.strict_cuda || env_strict;

        let (runtime, arch, tiles, has_tokenizer, compute_backend, quant_placement) =
            match MoeForwardEngine::open_with_options(
                path.as_ref(),
                cfg,
                effective_ctx,
                ComputeBackend::Auto,
                strict_cuda,
            ) {
                Ok(moe) => {
                    let arch = moe.manifest().arch.clone();
                    let tiles = moe.manifest().tiles.len();
                    let backend_str = moe.active_backend().as_str().to_owned();
                    let quant_placement = moe.quant_placement_summary().clone();
                    let tokenizer = read_mlt_tokenizer(path.as_ref())?.map(Box::new);
                    let has_tok = tokenizer.is_some();
                    (
                        LoadedRuntime::FullMoe {
                            engine: Box::new(moe),
                            tokenizer,
                        },
                        arch,
                        tiles,
                        has_tok,
                        backend_str,
                        quant_placement,
                    )
                }
                Err(err) if opts.allow_tile_only => {
                    let _ = err;
                    let engine = VtmEngine::open(path.as_ref(), cfg)?;
                    let arch = parsed_manifest
                        .as_ref()
                        .map_or_else(|| "unknown".to_owned(), |m| m.arch.clone());
                    let tiles = engine.index().tiles.len();
                    (
                        LoadedRuntime::TileOnly(Box::new(engine)),
                        arch,
                        tiles,
                        false,
                        ComputeBackend::Cpu.as_str().to_owned(),
                        QuantPlacementSummary::default(),
                    )
                }
                Err(err) => return Err(err),
            };

        let stats = runtime.vtm_stats();
        let fallback_ops = runtime.cuda_cpu_fallback_ops();
        let is_cuda_backend = compute_backend == "cuda";
        let resp = LoadResponse {
            loaded: true,
            model_id: id.clone(),
            arch: arch.clone(),
            tiles,
            cuda_active: stats.cuda_active,
            io_backend: format!("{:?}", stats.io_backend),
            max_context: effective_ctx,
            has_tokenizer,
            compute_backend: compute_backend.clone(),
            quant_placement: quant_placement.clone(),
        };

        let mut guard = self
            .model
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(LoadedModel {
            id: id.clone(),
            runtime,
        });
        drop(guard);

        if let Ok(mut info) = self.model_info.write() {
            *info = Some(ModelInfoSnapshot {
                id,
                arch,
                max_context: effective_ctx,
                has_tokenizer,
                compute_backend,
                quant_placement,
            });
        }
        self.metrics
            .compute_backend_cuda
            .store(is_cuda_backend, Ordering::Relaxed);
        self.metrics.sync_from_stats(stats, fallback_ops);
        Ok(resp)
    }

    pub fn unload_model(&self) -> Result<bool> {
        let mut guard = self
            .model
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let was_loaded = guard.take().is_some();
        drop(guard);
        if let Ok(mut info) = self.model_info.write() {
            *info = None;
        }
        self.metrics.clear_model();
        Ok(was_loaded)
    }

    /// Runs `f` while holding the model lock; if `f` panics, poisons and unloads the model
    /// cleanly so half-written KV cache or pinned VTM tiles are never reused.
    fn run_decode_guarded<F, R>(&self, f: F) -> std::result::Result<R, GuardedDecodeError>
    where
        F: FnOnce(&mut LoadedModel) -> R,
    {
        let mut guard = match self.model.try_lock() {
            Ok(g) => g,
            Err(TryLockError::WouldBlock) => return Err(GuardedDecodeError::Busy),
            Err(TryLockError::Poisoned(p)) => {
                // Recover from an earlier panic by ensuring model is unloaded.
                let mut g = p.into_inner();
                *g = None;
                drop(g);
                if let Ok(mut info) = self.model_info.write() {
                    *info = None;
                }
                self.metrics.clear_model();
                return Err(GuardedDecodeError::NoModel);
            }
        };
        let Some(loaded) = guard.as_mut() else {
            return Err(GuardedDecodeError::NoModel);
        };
        if let Ok(res) = catch_unwind(AssertUnwindSafe(|| f(loaded))) {
            self.metrics.sync_from_stats(
                loaded.runtime.vtm_stats(),
                loaded.runtime.cuda_cpu_fallback_ops(),
            );
            Ok(res)
        } else {
            // Panic occurred mid-decode: drop model immediately so corrupted state is never reused.
            *guard = None;
            drop(guard);
            if let Ok(mut info) = self.model_info.write() {
                *info = None;
            }
            self.metrics.clear_model();
            Err(GuardedDecodeError::PanickedAndUnloaded)
        }
    }

    /// Invokes a caller-supplied closure inside the decode panic guard (for acceptance tests
    /// verifying panic-unload recovery and busy lock contention).
    pub fn run_guarded_hook<F>(&self, f: F) -> std::result::Result<(), GuardedDecodeError>
    where
        F: FnOnce(),
    {
        self.run_decode_guarded(|_loaded| f())
    }

    pub fn is_model_loaded(&self) -> bool {
        self.metrics.model_loaded.load(Ordering::Acquire)
    }
}

/// Outcome error from [`DaemonState::run_decode_guarded`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardedDecodeError {
    Busy,
    NoModel,
    PanickedAndUnloaded,
}

impl Default for DaemonState {
    fn default() -> Self {
        Self::new()
    }
}

struct ConnGuard {
    state: Arc<DaemonState>,
}

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.state.active_connections.fetch_sub(1, Ordering::AcqRel);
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
    /// and starts serving requests on a bounded-connection background accept loop.
    pub fn bind(bind_addr: &str, state: Arc<DaemonState>) -> Result<Self> {
        let listener = TcpListener::bind(bind_addr)?;
        listener.set_nonblocking(true)?;
        let addr = listener.local_addr()?;
        let loop_state = Arc::clone(&state);

        let handle = thread::spawn(move || {
            while !loop_state.shutdown.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _peer)) => {
                        let prev = loop_state.active_connections.fetch_add(1, Ordering::AcqRel);
                        if prev >= loop_state.max_connections {
                            loop_state.active_connections.fetch_sub(1, Ordering::AcqRel);
                            let _ = write_http_response(
                                &mut stream,
                                503,
                                "Service Unavailable",
                                "application/json",
                                br#"{"error":"max_connections_exceeded"}"#,
                            );
                            continue;
                        }
                        let st = Arc::clone(&loop_state);
                        thread::spawn(move || {
                            let _guard = ConnGuard {
                                state: Arc::clone(&st),
                            };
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
    #[serde(default)]
    max_context: Option<usize>,
    #[serde(default)]
    allow_tile_only: bool,
    #[serde(default)]
    strict_cuda: bool,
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
    pub max_context: usize,
    pub has_tokenizer: bool,
    pub compute_backend: String,
    pub quant_placement: QuantPlacementSummary,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopSpec {
    Single(String),
    Multiple(Vec<String>),
}

impl StopSpec {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) if !s.is_empty() => vec![s],
            Self::Single(_) => Vec::new(),
            Self::Multiple(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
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
    #[serde(default)]
    stop: Option<StopSpec>,
    #[serde(default)]
    enable_thinking: bool,
}

const fn default_max_tokens() -> usize {
    256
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

fn write_busy_503(stream: &mut TcpStream) -> Result<()> {
    let body = br#"{"error":"engine_busy"}"#;
    let header = format!(
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nRetry-After: 1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

/// Checks non-blockingly whether the remote client closed the TCP connection (EOF/reset).
fn is_peer_disconnected(stream: &TcpStream) -> bool {
    let prev = stream.set_nonblocking(true);
    let mut buf = [0u8; 1];
    let disconnected = match stream.peek(&mut buf) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => false,
        Err(_) => true,
    };
    if prev.is_ok() {
        let _ = stream.set_nonblocking(false);
    }
    disconnected
}

fn handle_connection(mut stream: TcpStream, state: &DaemonState) -> Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;

    let Some(req) = read_http_request(&stream)? else {
        return Ok(());
    };
    state.requests_total.fetch_add(1, Ordering::Relaxed);

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let loaded = state.metrics.model_loaded.load(Ordering::Acquire);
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
    let data = if let Ok(guard) = state.model_info.read()
        && let Some(m) = guard.as_ref()
    {
        vec![serde_json::json!({
            "id": m.id,
            "object": "model",
            "owned_by": "moelith",
            "arch": m.arch,
            "max_context": m.max_context,
            "has_tokenizer": m.has_tokenizer,
            "compute_backend": m.compute_backend,
            "quant_placement": m.quant_placement,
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
    let conns = state.active_connections.load(Ordering::Relaxed);
    let _ = writeln!(out, "moelith_requests_total {reqs}");
    let _ = writeln!(out, "moelith_active_connections {conns}");
    let _ = writeln!(
        out,
        "moelith_tokens_generated_total {}",
        state.metrics.tokens_generated.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "moelith_prefill_tokens_total {}",
        state.metrics.prefill_tokens_total.load(Ordering::Relaxed)
    );

    if state.metrics.model_loaded.load(Ordering::Acquire) {
        let _ = writeln!(out, "moelith_model_loaded 1");
        let _ = writeln!(
            out,
            "moelith_vtm_nvme_reads_total {}",
            state.metrics.nvme_reads.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "moelith_vtm_nvme_bytes_total {}",
            state.metrics.nvme_bytes.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "moelith_vtm_ram_hits_total {}",
            state.metrics.ram_hits.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "moelith_vtm_vram_hits_total {}",
            state.metrics.vram_hits.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "moelith_vtm_ram_evictions_total {}",
            state.metrics.ram_evictions.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "moelith_vtm_vram_evictions_total {}",
            state.metrics.vram_evictions.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "moelith_vtm_cuda_active {}",
            u8::from(state.metrics.cuda_active.load(Ordering::Relaxed))
        );
        let _ = writeln!(
            out,
            "moelith_compute_backend_cuda {}",
            u8::from(state.metrics.compute_backend_cuda.load(Ordering::Relaxed))
        );
        let _ = writeln!(
            out,
            "moelith_cuda_cpu_fallback_ops_total {}",
            state.metrics.cuda_cpu_fallback_ops.load(Ordering::Relaxed)
        );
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

    match state.load_model_with_options(
        &req.path,
        LoadOptions {
            vram_budget_bytes: req.vram_budget_mb.saturating_mul(1024 * 1024),
            ram_budget_bytes: req.ram_budget_mb.saturating_mul(1024 * 1024),
            max_context: req.max_context,
            allow_tile_only: req.allow_tile_only,
            strict_cuda: req.strict_cuda,
        },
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

fn write_sse_chunk(
    stream: &mut TcpStream,
    created: u64,
    model_id: &str,
    content: Option<&str>,
    finish_reason: Option<&str>,
    usage: Option<serde_json::Value>,
) -> Result<()> {
    let delta = match content {
        Some(text) => serde_json::json!({ "content": text }),
        None => serde_json::json!({}),
    };
    let mut chunk = serde_json::json!({
        "id": format!("chatcmpl-moelith-{created}"),
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }]
    });
    if let Some(u) = usage {
        chunk["usage"] = u;
    }
    write!(stream, "data: {chunk}\n\n")?;
    stream.flush()?;
    Ok(())
}

fn find_stop_cut(text: &str, stops: &[String]) -> Option<usize> {
    let mut earliest: Option<usize> = None;
    for s in stops {
        if let Some(pos) = text.find(s.as_str()) {
            earliest = Some(match earliest {
                Some(prev) => prev.min(pos),
                None => pos,
            });
        }
    }
    earliest
}

#[allow(clippy::too_many_lines)]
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

    if req.messages.is_empty() {
        return write_http_response(
            stream,
            400,
            "Bad Request",
            "application/json",
            br#"{"error":"messages must not be empty"}"#,
        );
    }
    if req.max_tokens == 0 {
        return write_http_response(
            stream,
            400,
            "Bad Request",
            "application/json",
            br#"{"error":"max_tokens must be >= 1"}"#,
        );
    }

    let stops = req.stop.map_or_default(StopSpec::into_vec);
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    let outcome = state.run_decode_guarded(|loaded| -> Result<()> {
        let model_id = if req.model.is_empty() {
            loaded.id.clone()
        } else {
            req.model.clone()
        };

        let (moe, tokenizer) = match &mut loaded.runtime {
            LoadedRuntime::FullMoe {
                engine,
                tokenizer: Some(tok),
            } => (engine.as_mut(), tok),
            LoadedRuntime::FullMoe {
                tokenizer: None, ..
            } => {
                return write_http_response(
                    stream,
                    422,
                    "Unprocessable Entity",
                    "application/json",
                    br#"{"error":"loaded .mlt model has no embedded tokenizer tile (repack with moelith-pack)"}"#,
                );
            }
            LoadedRuntime::TileOnly(_) => {
                return write_http_response(
                    stream,
                    422,
                    "Unprocessable Entity",
                    "application/json",
                    br#"{"error":"tile-only container cannot serve /v1/chat/completions"}"#,
                );
            }
        };

        let chat_msgs: Vec<ChatMessageInput> = req
            .messages
            .iter()
            .map(|m| ChatMessageInput {
                role: m.role.clone(),
                content: m.content.clone(),
            })
            .collect();
        let prompt_str =
            match tokenizer.apply_chat_template(&chat_msgs, true, req.enable_thinking) {
                Ok(s) => s,
                Err(err) => {
                    let msg = serde_json::json!({"error": err.to_string()}).to_string();
                    return write_http_response(
                        stream,
                        400,
                        "Bad Request",
                        "application/json",
                        msg.as_bytes(),
                    );
                }
            };

        let prompt_tokens = tokenizer.encode(&prompt_str, true);
        if prompt_tokens.is_empty() {
            return write_http_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                br#"{"error":"prompt tokenized to zero tokens"}"#,
            );
        }

        let max_ctx = moe.max_seq_len();
        if prompt_tokens.len().saturating_add(req.max_tokens) > max_ctx {
            let msg = serde_json::json!({
                "error": format!(
                    "context_length_exceeded: prompt_tokens ({}) + max_tokens ({}) > max_context ({max_ctx})",
                    prompt_tokens.len(),
                    req.max_tokens
                )
            })
            .to_string();
            return write_http_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                msg.as_bytes(),
            );
        }

        // Prefill phase (with per-token non-blocking peer-disconnect check; skips dead LM head
        // and final-layer O/FFN on all non-final prompt tokens).
        moe.reset_kv();
        let prefill_start = Instant::now();
        let Some(mut next_tok) =
            moe.prefill_tokens(&prompt_tokens, 0, 0.0, |_| !is_peer_disconnected(stream))?
        else {
            return Ok(());
        };
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
        state
            .metrics
            .prefill_tokens_total
            .fetch_add(prompt_tokens.len() as u64, Ordering::Relaxed);

        if req.stream {
            // Connection: close SSE framing (per plan — no Transfer-Encoding: chunked mismatch).
            stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
            )?;
            stream.flush()?;
        }

        let decode_start = Instant::now();
        let mut pending_utf8 = Vec::new();
        let mut full_text = String::new();
        let mut emitted_len = 0usize;
        let mut completion_tokens = 0usize;
        let mut finish_reason = "length";
        let max_stop_len = stops.iter().map(String::len).max().unwrap_or(0);

        for step in 0..req.max_tokens {
            if tokenizer.is_eog(next_tok) {
                finish_reason = "stop";
                break;
            }
            completion_tokens += 1;
            state
                .metrics
                .tokens_generated
                .fetch_add(1, Ordering::Relaxed);

            let piece = tokenizer.decode_token_streaming(next_tok, true, &mut pending_utf8);
            full_text.push_str(&piece);

            if !stops.is_empty()
                && let Some(cut) = find_stop_cut(&full_text, &stops)
            {
                if req.stream && cut > emitted_len {
                    write_sse_chunk(
                        stream,
                        created,
                        &model_id,
                        Some(&full_text[emitted_len..cut]),
                        None,
                        None,
                    )?;
                    emitted_len = cut;
                }
                full_text.truncate(cut);
                finish_reason = "stop";
                break;
            }

            if req.stream {
                // Hold back at most `max_stop_len - 1` bytes when stop strings are active
                // so a partial stop sequence is never leaked across SSE chunks.
                let safe_end = if max_stop_len > 1 {
                    let target = full_text.len().saturating_sub(max_stop_len - 1);
                    let mut idx = target.min(full_text.len());
                    while idx > emitted_len && !full_text.is_char_boundary(idx) {
                        idx -= 1;
                    }
                    idx
                } else {
                    full_text.len()
                };
                if safe_end > emitted_len {
                    if write_sse_chunk(
                        stream,
                        created,
                        &model_id,
                        Some(&full_text[emitted_len..safe_end]),
                        None,
                        None,
                    )
                    .is_err()
                    {
                        // Client disconnected / backpressure write failure -> cancel decode.
                        return Ok(());
                    }
                    emitted_len = safe_end;
                }
            }

            if step + 1 < req.max_tokens {
                let pos = prompt_tokens.len() + step;
                next_tok = moe.forward_token_argmax(next_tok, pos, 0.0)?;
            }
        }

        // Flush any remaining held-back bytes (or incomplete UTF-8 lossily at EOF).
        if !pending_utf8.is_empty() {
            full_text.push_str(&String::from_utf8_lossy(&pending_utf8));
            pending_utf8.clear();
        }
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        let usage = serde_json::json!({
            "prompt_tokens": prompt_tokens.len(),
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens.len() + completion_tokens,
            "prefill_ms": (prefill_ms * 100.0).round() / 100.0,
            "decode_ms": (decode_ms * 100.0).round() / 100.0,
        });

        if req.stream {
            if full_text.len() > emitted_len {
                let _ = write_sse_chunk(
                    stream,
                    created,
                    &model_id,
                    Some(&full_text[emitted_len..]),
                    None,
                    None,
                );
            }
            let _ = write_sse_chunk(
                stream,
                created,
                &model_id,
                None,
                Some(finish_reason),
                Some(usage),
            );
            let _ = stream.write_all(b"data: [DONE]\n\n");
            let _ = stream.flush();
            Ok(())
        } else {
            let resp = serde_json::json!({
                "id": format!("chatcmpl-moelith-{created}"),
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": full_text },
                    "finish_reason": finish_reason,
                }],
                "usage": usage,
            })
            .to_string();
            write_http_response(stream, 200, "OK", "application/json", resp.as_bytes())
        }
    });

    match outcome {
        Ok(res) => res,
        Err(GuardedDecodeError::Busy) => write_busy_503(stream),
        Err(GuardedDecodeError::NoModel) => write_http_response(
            stream,
            409,
            "Conflict",
            "application/json",
            br#"{"error":"no model loaded"}"#,
        ),
        Err(GuardedDecodeError::PanickedAndUnloaded) => write_http_response(
            stream,
            500,
            "Internal Server Error",
            "application/json",
            br#"{"error":"decode_panicked_model_unloaded"}"#,
        ),
    }
}
