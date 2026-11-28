//! Tier-2 direct `NVMe` tile reader (`io_uring` + `O_DIRECT` on Linux, portable fallback elsewhere).

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use moelith_core::{MoelithError, Result, TILE_ALIGNMENT, TileId};
use sha2::{Digest, Sha256};

use crate::aligned::AlignedBuffer;

/// Active I/O backend selected at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoBackendKind {
    /// Linux `io_uring` asynchronous ring + `O_DIRECT` unbuffered `NVMe` DMA.
    IoUringDirect,
    /// Linux `O_DIRECT` synchronous `pread` (when `io_uring` is restricted).
    PreadDirect,
    /// Portable buffered `pread` / `seek+read` fallback (non-Linux or `tmpfs`).
    PreadBuffered,
}

/// Single aligned tile read descriptor submitted to [`DirectTileReader`].
#[derive(Debug, Clone, Copy)]
pub struct TileReadRequest {
    pub tile: TileId,
    pub file_offset: u64,
    pub byte_len: u64,
    pub padded_len: u64,
    pub expected_sha256: Option<[u8; 32]>,
}

/// Direct `.mlt` tile reader with batched Linux `io_uring` + `O_DIRECT` support.
pub struct DirectTileReader {
    file: File,
    backend: IoBackendKind,
    #[cfg(target_os = "linux")]
    ring: Option<io_uring::IoUring>,
}

impl std::fmt::Debug for DirectTileReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectTileReader")
            .field("backend", &self.backend)
            .finish_non_exhaustive()
    }
}

impl DirectTileReader {
    /// Opens a `.mlt` file for direct tile reads. Attempts `O_DIRECT` + `io_uring` on Linux
    /// and falls back cleanly if the filesystem or kernel restricts either capability.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::OpenOptionsExt;

            let direct_open = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(path.as_ref());

            let (file, is_direct) = match direct_open {
                Ok(f) => (f, true),
                Err(_) => (OpenOptions::new().read(true).open(path.as_ref())?, false),
            };

            let ring = io_uring::IoUring::new(64).ok();
            let backend = match (is_direct, ring.is_some()) {
                (true, true) => IoBackendKind::IoUringDirect,
                (true, false) => IoBackendKind::PreadDirect,
                (false, _) => IoBackendKind::PreadBuffered,
            };

            Ok(Self {
                file,
                backend,
                ring,
            })
        }

        #[cfg(not(target_os = "linux"))]
        {
            let file = OpenOptions::new().read(true).open(path.as_ref())?;
            Ok(Self {
                file,
                backend: IoBackendKind::PreadBuffered,
            })
        }
    }

    pub const fn backend_kind(&self) -> IoBackendKind {
        self.backend
    }

    /// Reads a single 4096B-aligned tile into `buf` and optionally verifies its SHA-256 checksum.
    pub fn read_tile(&mut self, req: &TileReadRequest, buf: &mut AlignedBuffer) -> Result<()> {
        let mut results = self.read_batch(std::slice::from_ref(req), std::slice::from_mut(buf))?;
        results
            .pop()
            .unwrap_or_else(|| Err(MoelithError::InvalidArg("empty read batch".into())))
    }

    /// Reads a batch of 4096B-aligned tiles in parallel via `io_uring` (or sequential fallback).
    pub fn read_batch(
        &mut self,
        requests: &[TileReadRequest],
        buffers: &mut [AlignedBuffer],
    ) -> Result<Vec<Result<()>>> {
        if requests.len() != buffers.len() {
            return Err(MoelithError::InvalidArg(
                "requests and buffers length mismatch".into(),
            ));
        }
        if requests.is_empty() {
            return Ok(Vec::new());
        }

        let align = u64::from(TILE_ALIGNMENT);
        for (req, buf) in requests.iter().zip(buffers.iter()) {
            if !req.file_offset.is_multiple_of(align) || !req.padded_len.is_multiple_of(align) {
                return Err(MoelithError::InvalidFormat(
                    "tile read request not aligned to 4096B".into(),
                ));
            }
            if req.byte_len > req.padded_len {
                return Err(MoelithError::InvalidFormat(
                    "tile byte_len exceeds padded_len".into(),
                ));
            }
            if (buf.len() as u64) < req.padded_len {
                return Err(MoelithError::InvalidArg(format!(
                    "destination buffer {}B smaller than tile padded_len {}B",
                    buf.len(),
                    req.padded_len
                )));
            }
        }

        #[cfg(target_os = "linux")]
        if self.backend == IoBackendKind::IoUringDirect && self.ring.is_some() {
            return self.read_batch_io_uring(requests, buffers);
        }

        let mut outcomes = Vec::with_capacity(requests.len());
        for (req, buf) in requests.iter().zip(buffers.iter_mut()) {
            outcomes.push(self.read_single_fallback(req, buf));
        }
        Ok(outcomes)
    }

    #[cfg(target_os = "linux")]
    fn read_batch_io_uring(
        &mut self,
        requests: &[TileReadRequest],
        buffers: &mut [AlignedBuffer],
    ) -> Result<Vec<Result<()>>> {
        use std::os::fd::AsRawFd;

        use io_uring::{opcode, types};

        let fd = types::Fd(self.file.as_raw_fd());
        let ring = self
            .ring
            .as_mut()
            .ok_or_else(|| MoelithError::Unsupported("io_uring unavailable".into()))?;

        let mut outcomes: Vec<Option<Result<()>>> = (0..requests.len()).map(|_| None).collect();

        // Submit in chunks matching SQ ring capacity.
        let max_batch = ring.params().sq_entries() as usize;
        let mut start = 0usize;
        while start < requests.len() {
            let end = (start + max_batch).min(requests.len());
            let chunk_len = end - start;

            for idx in start..end {
                let req = &requests[idx];
                let buf = &mut buffers[idx];
                let read_len = u32::try_from(req.padded_len).map_err(|_| {
                    MoelithError::InvalidFormat("tile padded_len exceeds u32".into())
                })?;
                let sqe = opcode::Read::new(fd, buf.as_mut_ptr(), read_len)
                    .offset(req.file_offset)
                    .build()
                    .user_data(idx as u64);

                // SAFETY: `buffers[idx]` stays pinned in place and outlives the CQE reap below.
                unsafe {
                    ring.submission().push(&sqe).map_err(|_| {
                        MoelithError::Io(std::io::Error::other("io_uring submission queue full"))
                    })?;
                }
            }

            ring.submit_and_wait(chunk_len)?;

            let mut reaped = 0usize;
            while reaped < chunk_len {
                let Some(cqe) = ring.completion().next() else {
                    ring.submit_and_wait(chunk_len - reaped)?;
                    continue;
                };
                reaped += 1;
                let idx = cqe.user_data() as usize;
                let res = cqe.result();
                let req = &requests[idx];
                let outcome = if res < 0 {
                    Err(MoelithError::Io(std::io::Error::from_raw_os_error(-res)))
                } else if (res as u64) != req.padded_len {
                    Err(MoelithError::InvalidFormat(format!(
                        "short O_DIRECT read for tile {:?}: got {}B, expected {}B",
                        req.tile, res, req.padded_len
                    )))
                } else {
                    verify_sha256(req, &buffers[idx])
                };
                outcomes[idx] = Some(outcome);
            }

            start = end;
        }

        Ok(outcomes
            .into_iter()
            .map(|o| {
                o.unwrap_or_else(|| Err(MoelithError::Io(std::io::Error::other("missing CQE"))))
            })
            .collect())
    }

    fn read_single_fallback(
        &mut self,
        req: &TileReadRequest,
        buf: &mut AlignedBuffer,
    ) -> Result<()> {
        self.file.seek(SeekFrom::Start(req.file_offset))?;
        let target = &mut buf.as_mut_slice()[..req.padded_len as usize];
        self.file.read_exact(target)?;
        verify_sha256(req, buf)
    }
}

fn verify_sha256(req: &TileReadRequest, buf: &AlignedBuffer) -> Result<()> {
    if let Some(expected) = req.expected_sha256
        && expected != [0u8; 32]
    {
        let payload = &buf.as_slice()[..req.byte_len as usize];
        let actual: [u8; 32] = Sha256::digest(payload).into();
        if actual != expected {
            return Err(MoelithError::ChecksumMismatch { tile: req.tile });
        }
    }
    Ok(())
}
