//! 4096-byte-aligned heap buffer for `O_DIRECT` `NVMe` DMA and pinned RAM slabs.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::NonNull;
use std::slice;

use moelith_core::{MemoryTier, MoelithError, Result, TILE_ALIGNMENT};

/// Owned buffer whose base pointer and capacity are strictly aligned to `TILE_ALIGNMENT` (4096B).
#[derive(Debug)]
pub struct AlignedBuffer {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
    mlocked: bool,
}

// SAFETY: `AlignedBuffer` owns its heap allocation exclusively, identical to `Vec<u8>`.
unsafe impl Send for AlignedBuffer {}
// SAFETY: Shared references only allow immutable slice reads.
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    /// Allocates a zeroed buffer aligned to 4096 bytes. `len` is rounded up to a 4096B multiple.
    pub fn new(min_len: usize, try_mlock: bool) -> Result<Self> {
        let align = TILE_ALIGNMENT as usize;
        let padded = min_len.max(align).div_ceil(align) * align;
        let layout = Layout::from_size_align(padded, align)
            .map_err(|_| MoelithError::InvalidArg(format!("invalid aligned layout: {padded}")))?;

        // SAFETY: `padded >= 4096 > 0` and `align == 4096` is a power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(MoelithError::OutOfMemory {
                tier: MemoryTier::Ram,
                requested: padded,
            });
        };

        let mut mlocked = false;
        #[cfg(target_os = "linux")]
        if try_mlock {
            // SAFETY: `ptr` points to a valid allocation of `padded` bytes.
            let rc = unsafe { libc::mlock(ptr.as_ptr().cast::<libc::c_void>(), padded) };
            mlocked = rc == 0;
        }
        #[cfg(not(target_os = "linux"))]
        let _ = try_mlock;

        Ok(Self {
            ptr,
            len: padded,
            layout,
            mlocked,
        })
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub const fn is_mlocked(&self) -> bool {
        self.mlocked
    }

    pub const fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub const fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `len` initialized bytes for `&self` lifetime.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is uniquely owned and valid for `len` initialized bytes.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if self.mlocked {
            // SAFETY: Buffer was successfully `mlock`'d over `self.len` bytes.
            let _ = unsafe { libc::munlock(self.ptr.as_ptr().cast::<libc::c_void>(), self.len) };
        }
        // SAFETY: `ptr` was allocated via `alloc_zeroed(self.layout)`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}
