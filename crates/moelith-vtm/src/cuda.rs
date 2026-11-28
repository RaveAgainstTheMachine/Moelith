//! Runtime-loaded CUDA VRAM slab allocator and async H2D/D2H DMA engine (Tier 0).
//!
//! Uses dynamic `libloading` of `libcudart` so CPU-only CI runners (macOS/Windows/Linux)
//! compile and run cleanly while RTX/CUDA hosts execute real GPU slab allocations and DMA.

use std::ffi::c_void;
use std::fmt;
use std::ptr;

use libloading::Library;
use moelith_core::{MemoryTier, MoelithError, Result};

const CUDA_SUCCESS: i32 = 0;
const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;
const CUDA_STREAM_NON_BLOCKING: u32 = 1;

type CudaMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
type CudaFreeFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CudaStreamCreateWithFlagsFn = unsafe extern "C" fn(*mut *mut c_void, u32) -> i32;
type CudaStreamDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CudaStreamSynchronizeFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CudaMemcpyAsyncFn =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32, *mut c_void) -> i32;
type CudaGetDeviceCountFn = unsafe extern "C" fn(*mut i32) -> i32;

/// Dynamically loaded CUDA Runtime API symbols.
pub struct CudaRuntime {
    _lib: Library,
    cuda_malloc: CudaMallocFn,
    cuda_free: CudaFreeFn,
    cuda_stream_create: CudaStreamCreateWithFlagsFn,
    cuda_stream_destroy: CudaStreamDestroyFn,
    cuda_stream_sync: CudaStreamSynchronizeFn,
    cuda_memcpy_async: CudaMemcpyAsyncFn,
    device_count: i32,
}

// SAFETY: CUDA Runtime API functions are thread-safe across host threads.
unsafe impl Send for CudaRuntime {}
// SAFETY: Shared access to immutable function pointers is thread-safe.
unsafe impl Sync for CudaRuntime {}

impl fmt::Debug for CudaRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaRuntime")
            .field("device_count", &self.device_count)
            .finish_non_exhaustive()
    }
}

impl CudaRuntime {
    /// Attempts to load `libcudart` and verify at least one CUDA device is present.
    pub fn try_load() -> Option<Self> {
        let candidates: &[&str] = if cfg!(target_os = "linux") {
            &[
                "libcudart.so",
                "/opt/cuda/lib64/libcudart.so",
                "/usr/local/cuda/lib64/libcudart.so",
                "libcudart.so.13",
                "libcudart.so.12",
            ]
        } else if cfg!(target_os = "windows") {
            &["cudart64_13.dll", "cudart64_12.dll"]
        } else {
            return None;
        };

        let mut loaded = None;
        for name in candidates {
            // SAFETY: Loading standard NVIDIA CUDA runtime shared library by path/soname.
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some(lib);
                break;
            }
        }
        let lib = loaded?;

        // SAFETY: Symbol signatures match the official CUDA Runtime C ABI (`cuda_runtime_api.h`).
        unsafe {
            let get_count: CudaGetDeviceCountFn = *lib.get(b"cudaGetDeviceCount\0").ok()?;
            let mut device_count: i32 = 0;
            if get_count(&raw mut device_count) != CUDA_SUCCESS || device_count <= 0 {
                return None;
            }

            let cuda_malloc: CudaMallocFn = *lib.get(b"cudaMalloc\0").ok()?;
            let cuda_free: CudaFreeFn = *lib.get(b"cudaFree\0").ok()?;
            let cuda_stream_create: CudaStreamCreateWithFlagsFn =
                *lib.get(b"cudaStreamCreateWithFlags\0").ok()?;
            let cuda_stream_destroy: CudaStreamDestroyFn = *lib.get(b"cudaStreamDestroy\0").ok()?;
            let cuda_stream_sync: CudaStreamSynchronizeFn =
                *lib.get(b"cudaStreamSynchronize\0").ok()?;
            let cuda_memcpy_async: CudaMemcpyAsyncFn = *lib.get(b"cudaMemcpyAsync\0").ok()?;

            Some(Self {
                _lib: lib,
                cuda_malloc,
                cuda_free,
                cuda_stream_create,
                cuda_stream_destroy,
                cuda_stream_sync,
                cuda_memcpy_async,
                device_count,
            })
        }
    }

    pub const fn device_count(&self) -> i32 {
        self.device_count
    }
}

/// Pre-allocated fixed-slot CUDA VRAM arena enforcing a strict byte cap (`vram_bytes`).
pub struct VramSlabPool {
    rt: CudaRuntime,
    arena_ptr: *mut c_void,
    stream: *mut c_void,
    slot_bytes: usize,
    total_slots: usize,
    free_slots: Vec<usize>,
}

// SAFETY: `VramSlabPool` exclusively owns its VRAM arena and CUDA stream.
unsafe impl Send for VramSlabPool {}

impl fmt::Debug for VramSlabPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VramSlabPool")
            .field("slot_bytes", &self.slot_bytes)
            .field("total_slots", &self.total_slots)
            .field("free_slots", &self.free_slots.len())
            .finish_non_exhaustive()
    }
}

impl VramSlabPool {
    /// Pre-allocates `floor(vram_budget_bytes / slot_bytes)` fixed VRAM slots on device 0.
    pub fn new(rt: CudaRuntime, vram_budget_bytes: usize, slot_bytes: usize) -> Result<Self> {
        if slot_bytes == 0 {
            return Err(MoelithError::InvalidArg("slot_bytes must be > 0".into()));
        }
        let total_slots = vram_budget_bytes / slot_bytes;
        if total_slots == 0 {
            return Err(MoelithError::OutOfMemory {
                tier: MemoryTier::Vram,
                requested: slot_bytes,
            });
        }
        let alloc_bytes = total_slots * slot_bytes;

        let mut arena_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: `arena_ptr` is a valid out-pointer; `alloc_bytes > 0`.
        let rc = unsafe { (rt.cuda_malloc)(&raw mut arena_ptr, alloc_bytes) };
        if rc != CUDA_SUCCESS || arena_ptr.is_null() {
            return Err(MoelithError::OutOfMemory {
                tier: MemoryTier::Vram,
                requested: alloc_bytes,
            });
        }

        let mut stream: *mut c_void = ptr::null_mut();
        // SAFETY: `stream` is a valid out-pointer.
        let s_rc = unsafe { (rt.cuda_stream_create)(&raw mut stream, CUDA_STREAM_NON_BLOCKING) };
        if s_rc != CUDA_SUCCESS {
            // SAFETY: Free arena on stream creation failure.
            let _ = unsafe { (rt.cuda_free)(arena_ptr) };
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cudaStreamCreateWithFlags failed: error {s_rc}"
            ))));
        }

        let free_slots = (0..total_slots).rev().collect();
        Ok(Self {
            rt,
            arena_ptr,
            stream,
            slot_bytes,
            total_slots,
            free_slots,
        })
    }

    pub const fn total_slots(&self) -> usize {
        self.total_slots
    }

    pub const fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn free_count(&self) -> usize {
        self.free_slots.len()
    }

    pub fn alloc_slot(&mut self) -> Option<usize> {
        self.free_slots.pop()
    }

    pub fn free_slot(&mut self, slot: usize) {
        debug_assert!(slot < self.total_slots);
        self.free_slots.push(slot);
    }

    fn slot_device_ptr(&self, slot: usize) -> *mut c_void {
        // SAFETY: `slot < total_slots`, so offset is strictly within the allocated VRAM arena.
        unsafe {
            self.arena_ptr
                .cast::<u8>()
                .add(slot * self.slot_bytes)
                .cast::<c_void>()
        }
    }

    /// Returns a read-only device pointer for `slot` if `slot < total_slots`.
    pub fn slot_device_ptr_checked(&self, slot: usize) -> Option<*const c_void> {
        if slot < self.total_slots {
            Some(self.slot_device_ptr(slot).cast_const())
        } else {
            None
        }
    }

    /// Returns the non-blocking CUDA stream associated with this VRAM arena.
    pub const fn stream(&self) -> *mut c_void {
        self.stream
    }

    /// Copies `src` from host RAM to VRAM `slot` via `cudaMemcpyAsync` and synchronizes stream.
    pub fn upload_sync(&self, slot: usize, src: &[u8]) -> Result<()> {
        if slot >= self.total_slots || src.len() > self.slot_bytes {
            return Err(MoelithError::InvalidArg("VRAM upload out of bounds".into()));
        }
        let dst = self.slot_device_ptr(slot);
        // SAFETY: `dst` is valid for `slot_bytes >= src.len()` in device memory; `src` is valid host memory.
        let rc = unsafe {
            (self.rt.cuda_memcpy_async)(
                dst,
                src.as_ptr().cast::<c_void>(),
                src.len(),
                CUDA_MEMCPY_HOST_TO_DEVICE,
                self.stream,
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cudaMemcpyAsync H2D failed: error {rc}"
            ))));
        }
        // SAFETY: `self.stream` is a valid CUDA stream owned by this pool.
        let sync_rc = unsafe { (self.rt.cuda_stream_sync)(self.stream) };
        if sync_rc != CUDA_SUCCESS {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cudaStreamSynchronize failed: error {sync_rc}"
            ))));
        }
        Ok(())
    }

    /// Copies `dst.len()` bytes from VRAM `slot` back to host RAM (used for parity verification).
    pub fn download_sync(&self, slot: usize, dst: &mut [u8]) -> Result<()> {
        if slot >= self.total_slots || dst.len() > self.slot_bytes {
            return Err(MoelithError::InvalidArg(
                "VRAM download out of bounds".into(),
            ));
        }
        let src = self.slot_device_ptr(slot);
        // SAFETY: `src` is valid for `slot_bytes >= dst.len()` in device memory; `dst` is valid host memory.
        let rc = unsafe {
            (self.rt.cuda_memcpy_async)(
                dst.as_mut_ptr().cast::<c_void>(),
                src.cast_const(),
                dst.len(),
                CUDA_MEMCPY_DEVICE_TO_HOST,
                self.stream,
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cudaMemcpyAsync D2H failed: error {rc}"
            ))));
        }
        // SAFETY: `self.stream` is a valid CUDA stream owned by this pool.
        let sync_rc = unsafe { (self.rt.cuda_stream_sync)(self.stream) };
        if sync_rc != CUDA_SUCCESS {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cudaStreamSynchronize failed: error {sync_rc}"
            ))));
        }
        Ok(())
    }
}

impl Drop for VramSlabPool {
    fn drop(&mut self) {
        // SAFETY: Both `stream` and `arena_ptr` were allocated by `self.rt`.
        unsafe {
            let _ = (self.rt.cuda_stream_destroy)(self.stream);
            let _ = (self.rt.cuda_free)(self.arena_ptr);
        }
    }
}

/// Byte-budgeted CUDA VRAM tile pool supporting heterogeneous tile sizes (e.g. 650 MB global
/// embeddings alongside 53 MB layer tiles) without `max_padded` slab waste.
pub struct VramBytePool {
    rt: CudaRuntime,
    stream: *mut c_void,
    budget_bytes: usize,
    used_bytes: usize,
}

// SAFETY: `VramBytePool` exclusively owns its CUDA runtime and stream.
unsafe impl Send for VramBytePool {}

impl fmt::Debug for VramBytePool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VramBytePool")
            .field("budget_bytes", &self.budget_bytes)
            .field("used_bytes", &self.used_bytes)
            .finish_non_exhaustive()
    }
}

impl VramBytePool {
    pub fn new(rt: CudaRuntime, budget_bytes: usize) -> Result<Self> {
        if budget_bytes == 0 {
            return Err(MoelithError::OutOfMemory {
                tier: MemoryTier::Vram,
                requested: 1,
            });
        }
        let mut stream: *mut c_void = ptr::null_mut();
        // SAFETY: `stream` is a valid out-pointer.
        let s_rc = unsafe { (rt.cuda_stream_create)(&raw mut stream, CUDA_STREAM_NON_BLOCKING) };
        if s_rc != CUDA_SUCCESS {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cudaStreamCreateWithFlags failed: error {s_rc}"
            ))));
        }
        Ok(Self {
            rt,
            stream,
            budget_bytes,
            used_bytes: 0,
        })
    }

    pub const fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub const fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub const fn stream(&self) -> *mut c_void {
        self.stream
    }

    pub fn alloc_and_upload_sync(
        &mut self,
        padded_bytes: usize,
        src: &[u8],
    ) -> Result<*mut c_void> {
        if src.len() > padded_bytes
            || self.used_bytes.saturating_add(padded_bytes) > self.budget_bytes
        {
            return Err(MoelithError::OutOfMemory {
                tier: MemoryTier::Vram,
                requested: padded_bytes,
            });
        }
        let mut ptr: *mut c_void = ptr::null_mut();
        // SAFETY: `ptr` is a valid out-pointer; `padded_bytes > 0`.
        let rc = unsafe { (self.rt.cuda_malloc)(&raw mut ptr, padded_bytes.max(1)) };
        if rc != CUDA_SUCCESS || ptr.is_null() {
            return Err(MoelithError::OutOfMemory {
                tier: MemoryTier::Vram,
                requested: padded_bytes,
            });
        }
        if !src.is_empty() {
            // SAFETY: `ptr` has capacity >= `src.len()`; `src` is valid host memory.
            let c_rc = unsafe {
                (self.rt.cuda_memcpy_async)(
                    ptr,
                    src.as_ptr().cast::<c_void>(),
                    src.len(),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    self.stream,
                )
            };
            if c_rc != CUDA_SUCCESS {
                unsafe {
                    let _ = (self.rt.cuda_free)(ptr);
                }
                return Err(MoelithError::Io(std::io::Error::other(format!(
                    "cudaMemcpyAsync H2D failed: error {c_rc}"
                ))));
            }
            let sync_rc = unsafe { (self.rt.cuda_stream_sync)(self.stream) };
            if sync_rc != CUDA_SUCCESS {
                unsafe {
                    let _ = (self.rt.cuda_free)(ptr);
                }
                return Err(MoelithError::Io(std::io::Error::other(format!(
                    "cudaStreamSynchronize failed: error {sync_rc}"
                ))));
            }
        }
        self.used_bytes += padded_bytes;
        Ok(ptr)
    }

    /// # Safety
    /// `ptr` must have been returned by [`Self::alloc_and_upload_sync`] with `padded_bytes`.
    pub unsafe fn free_tile(&mut self, ptr: *mut c_void, padded_bytes: usize) {
        if !ptr.is_null() {
            unsafe {
                let _ = (self.rt.cuda_free)(ptr);
            }
        }
        self.used_bytes = self.used_bytes.saturating_sub(padded_bytes);
    }

    /// # Safety
    /// `src` must point to at least `dst.len()` valid device bytes allocated by this pool.
    pub unsafe fn download_ptr_sync(&self, src: *const c_void, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let rc = unsafe {
            (self.rt.cuda_memcpy_async)(
                dst.as_mut_ptr().cast::<c_void>(),
                src,
                dst.len(),
                CUDA_MEMCPY_DEVICE_TO_HOST,
                self.stream,
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cudaMemcpyAsync D2H failed: error {rc}"
            ))));
        }
        let sync_rc = unsafe { (self.rt.cuda_stream_sync)(self.stream) };
        if sync_rc != CUDA_SUCCESS {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cudaStreamSynchronize failed: error {sync_rc}"
            ))));
        }
        Ok(())
    }
}

impl Drop for VramBytePool {
    fn drop(&mut self) {
        // SAFETY: `self.stream` was created by `self.rt`.
        unsafe {
            let _ = (self.rt.cuda_stream_destroy)(self.stream);
        }
    }
}
