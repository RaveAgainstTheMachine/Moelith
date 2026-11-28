//! RFC-0006 Binary TCP RPC Framing (`MLTMESH1`), `MeshWorkerServer`, and `MeshClient`.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use moelith_core::{MoelithError, Result, SliceKind, TileId};

use crate::ExpertRpcHeader;

/// 8-byte wire magic for RFC-0006 mesh frames.
pub const MESH_WIRE_MAGIC: [u8; 8] = *b"MLTMESH1";
/// Fixed 40-byte frame header (`16B` envelope + `24B` `ExpertRpcHeader`).
pub const MESH_FRAME_HEADER_SIZE: usize = 40;
/// Hard 64 MiB payload cap for zero-trust wire parsing.
pub const MAX_MESH_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

/// Wire opcodes (RFC-0006 §2.2).
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshOpcode {
    Ping = 1,
    Pong = 2,
    ExecExpertReq = 3,
    ExecExpertResp = 4,
    Error = 5,
}

impl TryFrom<u16> for MeshOpcode {
    type Error = MoelithError;

    fn try_from(value: u16) -> Result<Self> {
        match value {
            1 => Ok(Self::Ping),
            2 => Ok(Self::Pong),
            3 => Ok(Self::ExecExpertReq),
            4 => Ok(Self::ExecExpertResp),
            5 => Ok(Self::Error),
            _ => Err(MoelithError::InvalidFormat(format!(
                "unknown mesh opcode: {value}"
            ))),
        }
    }
}

/// Decoded 40-byte RFC-0006 wire frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshFrameHeader {
    pub opcode: MeshOpcode,
    pub flags: u16,
    pub payload_len: u32,
    pub rpc: ExpertRpcHeader,
}

impl MeshFrameHeader {
    pub fn to_bytes(&self) -> [u8; MESH_FRAME_HEADER_SIZE] {
        let mut buf = [0u8; MESH_FRAME_HEADER_SIZE];
        buf[0..8].copy_from_slice(&MESH_WIRE_MAGIC);
        buf[8..10].copy_from_slice(&(self.opcode as u16).to_le_bytes());
        buf[10..12].copy_from_slice(&self.flags.to_le_bytes());
        buf[12..16].copy_from_slice(&self.payload_len.to_le_bytes());
        buf[16..24].copy_from_slice(&self.rpc.request_id.to_le_bytes());
        buf[24..26].copy_from_slice(&self.rpc.tile.layer_id.to_le_bytes());
        buf[26..28].copy_from_slice(&self.rpc.tile.expert_id.to_le_bytes());
        buf[28] = self.rpc.tile.slice_kind;
        buf[29..32].copy_from_slice(&self.rpc.tile.reserved);
        buf[32..36].copy_from_slice(&self.rpc.token_batch_k.to_le_bytes());
        buf[36..40].copy_from_slice(&self.rpc.hidden_dim.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8; MESH_FRAME_HEADER_SIZE]) -> Result<Self> {
        if buf[0..8] != MESH_WIRE_MAGIC {
            return Err(MoelithError::InvalidFormat(
                "bad MLTMESH1 wire magic".into(),
            ));
        }
        let opcode = MeshOpcode::try_from(u16::from_le_bytes([buf[8], buf[9]]))?;
        let flags = u16::from_le_bytes([buf[10], buf[11]]);
        let payload_len = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        if (payload_len as usize) > MAX_MESH_PAYLOAD_BYTES {
            return Err(MoelithError::InvalidFormat(format!(
                "mesh payload_len {payload_len} exceeds 64 MiB cap"
            )));
        }
        let request_id = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let layer_id = u16::from_le_bytes([buf[24], buf[25]]);
        let expert_id = u16::from_le_bytes([buf[26], buf[27]]);
        let slice_kind = SliceKind::try_from(buf[28])?;
        let token_batch_k = u32::from_le_bytes([buf[32], buf[33], buf[34], buf[35]]);
        let hidden_dim = u32::from_le_bytes([buf[36], buf[37], buf[38], buf[39]]);

        Ok(Self {
            opcode,
            flags,
            payload_len,
            rpc: ExpertRpcHeader {
                request_id,
                tile: TileId::new(layer_id, expert_id, slice_kind),
                token_batch_k,
                hidden_dim,
            },
        })
    }
}

/// Pluggable remote expert compute backend hosted on a `WarmExpertBank` peer
/// (e.g. Apple Silicon Metal MSL or high-RAM CPU SIMD).
pub trait ExpertExecutor: Send + Sync + 'static {
    fn execute_expert(
        &self,
        tile: TileId,
        batch_k: usize,
        hidden_dim: usize,
        activations: &[f32],
    ) -> Result<Vec<f32>>;
}

/// Live TCP `WarmExpertBank` worker server.
pub struct MeshWorkerServer {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    requests_served: Arc<AtomicU64>,
    handle: Option<thread::JoinHandle<()>>,
}

impl std::fmt::Debug for MeshWorkerServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MeshWorkerServer")
            .field("addr", &self.addr)
            .field(
                "requests_served",
                &self.requests_served.load(Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl MeshWorkerServer {
    /// Binds a real TCP listener on `bind_addr` (use `"127.0.0.1:0"` for ephemeral tests).
    pub fn bind<E: ExpertExecutor>(bind_addr: &str, executor: Arc<E>) -> Result<Self> {
        let listener = TcpListener::bind(bind_addr)?;
        listener.set_nonblocking(true)?;
        let addr = listener.local_addr()?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let requests_served = Arc::new(AtomicU64::new(0));

        let loop_shutdown = Arc::clone(&shutdown);
        let loop_served = Arc::clone(&requests_served);

        let handle = thread::spawn(move || {
            while !loop_shutdown.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let exec = Arc::clone(&executor);
                        let srv_cnt = Arc::clone(&loop_served);
                        thread::spawn(move || {
                            let _ = serve_peer(stream, exec.as_ref(), &srv_cnt);
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            addr,
            shutdown,
            requests_served,
            handle: Some(handle),
        })
    }

    pub const fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn requests_served(&self) -> u64 {
        self.requests_served.load(Ordering::Relaxed)
    }

    pub fn shutdown(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for MeshWorkerServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[allow(clippy::too_many_lines)]
fn serve_peer<E: ExpertExecutor>(
    mut stream: TcpStream,
    executor: &E,
    served: &AtomicU64,
) -> Result<()> {
    stream.set_nonblocking(false)?;
    let _ = stream.set_nodelay(true);
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;

    loop {
        let mut hdr_buf = [0u8; MESH_FRAME_HEADER_SIZE];
        match stream.read_exact(&mut hdr_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(e) => return Err(MoelithError::Io(e)),
        }

        let hdr = match MeshFrameHeader::from_bytes(&hdr_buf) {
            Ok(h) => h,
            Err(err) => {
                let msg = err.to_string();
                let resp = MeshFrameHeader {
                    opcode: MeshOpcode::Error,
                    flags: 0,
                    payload_len: msg.len() as u32,
                    rpc: ExpertRpcHeader {
                        request_id: 0,
                        tile: TileId::new(0, 0, SliceKind::Base),
                        token_batch_k: 0,
                        hidden_dim: 0,
                    },
                };
                let _ = stream.write_all(&resp.to_bytes());
                let _ = stream.write_all(msg.as_bytes());
                let _ = stream.flush();
                return Err(err);
            }
        };

        let mut payload = vec![0u8; hdr.payload_len as usize];
        if !payload.is_empty() {
            stream.read_exact(&mut payload)?;
        }

        match hdr.opcode {
            MeshOpcode::Ping => {
                let resp = MeshFrameHeader {
                    opcode: MeshOpcode::Pong,
                    flags: 0,
                    payload_len: 0,
                    rpc: hdr.rpc,
                };
                stream.write_all(&resp.to_bytes())?;
                stream.flush()?;
                served.fetch_add(1, Ordering::Relaxed);
            }
            MeshOpcode::ExecExpertReq => {
                let batch_k = hdr.rpc.token_batch_k as usize;
                let hidden_dim = hdr.rpc.hidden_dim as usize;
                let expected_bytes = batch_k
                    .checked_mul(hidden_dim)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| MoelithError::InvalidFormat("mesh dim overflow".into()))?;
                if payload.len() != expected_bytes {
                    let msg = format!(
                        "payload len {} != expected {}",
                        payload.len(),
                        expected_bytes
                    );
                    let resp = MeshFrameHeader {
                        opcode: MeshOpcode::Error,
                        flags: 0,
                        payload_len: msg.len() as u32,
                        rpc: hdr.rpc,
                    };
                    stream.write_all(&resp.to_bytes())?;
                    stream.write_all(msg.as_bytes())?;
                    stream.flush()?;
                    continue;
                }
                let x: Vec<f32> = payload
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect();
                match executor.execute_expert(hdr.rpc.tile, batch_k, hidden_dim, &x) {
                    Ok(out) => {
                        let mut out_bytes = Vec::with_capacity(out.len() * 4);
                        for v in out {
                            out_bytes.extend_from_slice(&v.to_le_bytes());
                        }
                        let resp = MeshFrameHeader {
                            opcode: MeshOpcode::ExecExpertResp,
                            flags: 0,
                            payload_len: out_bytes.len() as u32,
                            rpc: hdr.rpc,
                        };
                        stream.write_all(&resp.to_bytes())?;
                        stream.write_all(&out_bytes)?;
                        stream.flush()?;
                        served.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        let resp = MeshFrameHeader {
                            opcode: MeshOpcode::Error,
                            flags: 0,
                            payload_len: msg.len() as u32,
                            rpc: hdr.rpc,
                        };
                        stream.write_all(&resp.to_bytes())?;
                        stream.write_all(msg.as_bytes())?;
                        stream.flush()?;
                    }
                }
            }
            _ => {
                return Err(MoelithError::InvalidFormat(format!(
                    "unexpected client opcode: {:?}",
                    hdr.opcode
                )));
            }
        }
    }
}

/// Persistent TCP client used by a `CoordinatorGpu` node to invoke remote `WarmExpertBank` peers.
#[derive(Debug)]
pub struct MeshClient {
    stream: TcpStream,
    next_req_id: u64,
}

impl MeshClient {
    pub fn connect(addr: SocketAddr) -> Result<Self> {
        let stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5))?;
        let _ = stream.set_nodelay(true);
        stream.set_read_timeout(Some(Duration::from_secs(10)))?;
        stream.set_write_timeout(Some(Duration::from_secs(10)))?;
        Ok(Self {
            stream,
            next_req_id: 1,
        })
    }

    pub fn ping(&mut self) -> Result<()> {
        let req_id = self.next_req_id;
        self.next_req_id += 1;
        let hdr = MeshFrameHeader {
            opcode: MeshOpcode::Ping,
            flags: 0,
            payload_len: 0,
            rpc: ExpertRpcHeader {
                request_id: req_id,
                tile: TileId::new(0, 0, SliceKind::Base),
                token_batch_k: 0,
                hidden_dim: 0,
            },
        };
        self.stream.write_all(&hdr.to_bytes())?;
        self.stream.flush()?;

        let mut resp_buf = [0u8; MESH_FRAME_HEADER_SIZE];
        self.stream.read_exact(&mut resp_buf)?;
        let resp = MeshFrameHeader::from_bytes(&resp_buf)?;
        if resp.opcode != MeshOpcode::Pong || resp.rpc.request_id != req_id {
            return Err(MoelithError::InvalidFormat("invalid Pong response".into()));
        }
        Ok(())
    }

    /// Ships `activations` (`len == batch_k * hidden_dim`) to the remote warm-expert peer and
    /// returns the computed `f32` outputs (`len == batch_k * hidden_dim`).
    pub fn execute_expert_remote(
        &mut self,
        tile: TileId,
        batch_k: usize,
        hidden_dim: usize,
        activations: &[f32],
    ) -> Result<Vec<f32>> {
        if batch_k == 0 || hidden_dim == 0 || activations.len() != batch_k * hidden_dim {
            return Err(MoelithError::InvalidArg(
                "remote expert activation length mismatch".into(),
            ));
        }
        let req_id = self.next_req_id;
        self.next_req_id += 1;

        let mut payload = Vec::with_capacity(activations.len() * 4);
        for &v in activations {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let hdr = MeshFrameHeader {
            opcode: MeshOpcode::ExecExpertReq,
            flags: 0,
            payload_len: payload.len() as u32,
            rpc: ExpertRpcHeader {
                request_id: req_id,
                tile,
                token_batch_k: batch_k as u32,
                hidden_dim: hidden_dim as u32,
            },
        };
        self.stream.write_all(&hdr.to_bytes())?;
        self.stream.write_all(&payload)?;
        self.stream.flush()?;

        let mut resp_buf = [0u8; MESH_FRAME_HEADER_SIZE];
        self.stream.read_exact(&mut resp_buf)?;
        let resp = MeshFrameHeader::from_bytes(&resp_buf)?;
        let mut resp_payload = vec![0u8; resp.payload_len as usize];
        if !resp_payload.is_empty() {
            self.stream.read_exact(&mut resp_payload)?;
        }

        if resp.opcode == MeshOpcode::Error {
            let msg = String::from_utf8_lossy(&resp_payload).into_owned();
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "remote mesh error: {msg}"
            ))));
        }
        if resp.opcode != MeshOpcode::ExecExpertResp
            || resp.rpc.request_id != req_id
            || resp.rpc.tile != tile
        {
            return Err(MoelithError::InvalidFormat(
                "mismatched ExecExpertResp header".into(),
            ));
        }
        if resp_payload.len() != batch_k * hidden_dim * 4 {
            return Err(MoelithError::InvalidFormat(
                "unexpected ExecExpertResp payload size".into(),
            ));
        }

        Ok(resp_payload
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect())
    }
}
