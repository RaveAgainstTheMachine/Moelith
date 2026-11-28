//! Phase 6 (`v0.6.0`) GPU-Resident CUDA Device Buffers & Warp-Parallel `*_dev` Kernel Wrappers.
//!
//! All functions return `Err(MoelithError::Unsupported)` when compiled without CUDA (`nvcc`),
//! preserving clean CPU-only CI builds on macOS/Windows/Linux.

use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr;

use moelith_core::{MoelithError, Result};

/// GGML tensor type IDs supported directly by device-pointer CUDA GEMV ([`cuda_gemv_ggml_dev`]).
pub const SUPPORTED_CUDA_DEV_GEMV_TYPES: &[u32] = &[0, 1, 2, 8, 12, 13, 14, 20, 21, 23, 30];

/// Opaque handle to a CUDA stream (`null` = default stream 0).
#[derive(Debug, Clone, Copy)]
pub struct CudaStreamHandle(*mut c_void);

impl CudaStreamHandle {
    pub const fn default_stream() -> Self {
        Self(ptr::null_mut())
    }

    /// # Safety
    /// `raw` must be null or a valid live `cudaStream_t` handle.
    pub const unsafe fn from_raw(raw: *mut c_void) -> Self {
        Self(raw)
    }

    pub const fn as_raw(self) -> *mut c_void {
        self.0
    }
}

#[cfg(moelith_has_cuda)]
unsafe extern "C" {
    fn moelith_cuda_malloc(out_ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn moelith_cuda_free(ptr: *mut c_void) -> i32;
    fn moelith_cuda_memcpy_h2d_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_memcpy_d2h_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_memcpy_d2d_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_stream_sync(stream: *mut c_void) -> i32;
    fn moelith_cuda_rms_norm_f32_dev(
        d_x: *const f32,
        d_w: *const f32,
        eps: f32,
        d_out: *mut f32,
        n: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_head_rms_norm_f32_dev(
        d_buf: *mut f32,
        d_w: *const f32,
        eps: f32,
        n_heads: usize,
        head_dim: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_rope_neox_f32_dev(
        d_buf: *mut f32,
        d_cos_row: *const f32,
        d_sin_row: *const f32,
        n_heads: usize,
        head_dim: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_silu_mul_f32_dev(
        d_gate: *const f32,
        d_up: *const f32,
        d_out: *mut f32,
        n: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_axpy_f32_dev(
        d_y: *mut f32,
        d_x: *const f32,
        alpha: f32,
        n: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_gemv_f32_dev(
        d_w: *const f32,
        d_x: *const f32,
        d_out: *mut f32,
        rows: usize,
        cols: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_dequant_q4_k_gemv_dev(
        d_blocks: *const u8,
        d_x: *const f32,
        d_out: *mut f32,
        rows: usize,
        cols: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_dequant_q6_k_gemv_dev(
        d_blocks: *const u8,
        d_x: *const f32,
        d_out: *mut f32,
        rows: usize,
        cols: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_gemv_f16_dev(
        d_w: *const u16,
        d_x: *const f32,
        d_out: *mut f32,
        rows: usize,
        cols: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_gemv_bf16_dev(
        d_w: *const u16,
        d_x: *const f32,
        d_out: *mut f32,
        rows: usize,
        cols: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_dequant_q4_0_gemv_dev(
        d_blocks: *const u8,
        d_x: *const f32,
        d_out: *mut f32,
        rows: usize,
        cols: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_dequant_q8_0_gemv_dev(
        d_blocks: *const u8,
        d_x: *const f32,
        d_out: *mut f32,
        rows: usize,
        cols: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_dequant_q5_k_gemv_dev(
        d_blocks: *const u8,
        d_x: *const f32,
        d_out: *mut f32,
        rows: usize,
        cols: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_dequant_iq4_nl_gemv_dev(
        d_blocks: *const u8,
        d_x: *const f32,
        d_out: *mut f32,
        rows: usize,
        cols: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_dequant_iq3_s_gemv_dev(
        d_blocks: *const u8,
        d_x: *const f32,
        d_out: *mut f32,
        rows: usize,
        cols: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_dequant_iq4_xs_gemv_dev(
        d_blocks: *const u8,
        d_x: *const f32,
        d_out: *mut f32,
        rows: usize,
        cols: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_gqa_attention_f32_dev(
        d_q: *const f32,
        d_k_cache: *const f32,
        d_v_cache: *const f32,
        d_out: *mut f32,
        n_q_heads: usize,
        n_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
        stream: *mut c_void,
    ) -> i32;
    fn moelith_cuda_argmax_f32_dev(
        d_logits: *const f32,
        d_out_idx: *mut u32,
        n: usize,
        stream: *mut c_void,
    ) -> i32;
}

/// Persistent RAII CUDA device buffer (`cudaMalloc` once, `cudaFree` on `Drop`).
pub struct CudaDeviceBuf<T: Copy> {
    ptr: *mut c_void,
    len: usize,
    _marker: PhantomData<T>,
}

// SAFETY: Exclusively owns its CUDA device allocation.
unsafe impl<T: Copy> Send for CudaDeviceBuf<T> {}

impl<T: Copy> std::fmt::Debug for CudaDeviceBuf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaDeviceBuf")
            .field("len", &self.len)
            .field("bytes", &(self.len * std::mem::size_of::<T>()))
            .finish_non_exhaustive()
    }
}

impl<T: Copy> CudaDeviceBuf<T> {
    /// Allocates `len` elements of `T` in device memory.
    pub fn alloc(len: usize) -> Result<Self> {
        #[cfg(moelith_has_cuda)]
        {
            let alloc_len = len.max(1);
            let bytes = alloc_len
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| MoelithError::InvalidArg("CudaDeviceBuf size overflow".into()))?;
            let mut raw: *mut c_void = ptr::null_mut();
            // SAFETY: `raw` is a valid out-pointer; `bytes > 0`.
            let rc = unsafe { moelith_cuda_malloc(&raw mut raw, bytes) };
            if rc != 0 || raw.is_null() {
                return Err(MoelithError::OutOfMemory {
                    tier: moelith_core::MemoryTier::Vram,
                    requested: bytes,
                });
            }
            Ok(Self {
                ptr: raw,
                len,
                _marker: PhantomData,
            })
        }
        #[cfg(not(moelith_has_cuda))]
        {
            let _ = len;
            Err(MoelithError::Unsupported(
                "CUDA kernels not compiled".into(),
            ))
        }
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub const fn as_ptr(&self) -> *const T {
        self.ptr.cast::<T>().cast_const()
    }

    pub const fn as_mut_ptr(&self) -> *mut T {
        self.ptr.cast::<T>()
    }

    pub fn copy_from_host(&mut self, src: &[T], stream: CudaStreamHandle) -> Result<()> {
        if src.len() > self.len {
            return Err(MoelithError::InvalidArg(
                "H2D copy exceeds buffer len".into(),
            ));
        }
        if src.is_empty() {
            return Ok(());
        }
        #[cfg(moelith_has_cuda)]
        {
            let bytes = std::mem::size_of_val(src);
            // SAFETY: `self.ptr` has capacity >= `bytes`; `src` is valid host memory.
            let rc = unsafe {
                moelith_cuda_memcpy_h2d_async(
                    self.ptr,
                    src.as_ptr().cast::<c_void>(),
                    bytes,
                    stream.as_raw(),
                )
            };
            if rc != 0 {
                return Err(MoelithError::Io(std::io::Error::other(format!(
                    "cuda H2D failed rc={rc}"
                ))));
            }
            Ok(())
        }
        #[cfg(not(moelith_has_cuda))]
        {
            let _ = stream;
            Err(MoelithError::Unsupported(
                "CUDA kernels not compiled".into(),
            ))
        }
    }

    pub fn copy_to_host(&self, dst: &mut [T], stream: CudaStreamHandle) -> Result<()> {
        if dst.len() > self.len {
            return Err(MoelithError::InvalidArg(
                "D2H copy exceeds buffer len".into(),
            ));
        }
        if dst.is_empty() {
            return Ok(());
        }
        #[cfg(moelith_has_cuda)]
        {
            let bytes = std::mem::size_of_val(dst);
            // SAFETY: `self.ptr` has capacity >= `bytes`; `dst` is valid host memory.
            let rc = unsafe {
                moelith_cuda_memcpy_d2h_async(
                    dst.as_mut_ptr().cast::<c_void>(),
                    self.ptr.cast_const(),
                    bytes,
                    stream.as_raw(),
                )
            };
            if rc != 0 {
                return Err(MoelithError::Io(std::io::Error::other(format!(
                    "cuda D2H failed rc={rc}"
                ))));
            }
            cuda_stream_sync(stream)
        }
        #[cfg(not(moelith_has_cuda))]
        {
            let _ = stream;
            Err(MoelithError::Unsupported(
                "CUDA kernels not compiled".into(),
            ))
        }
    }

    /// Copies `src[0..count]` into `self[dst_offset..dst_offset+count]` device-to-device.
    pub fn copy_from_device_at(
        &mut self,
        dst_offset: usize,
        src: &Self,
        count: usize,
        stream: CudaStreamHandle,
    ) -> Result<()> {
        if dst_offset.saturating_add(count) > self.len || count > src.len {
            return Err(MoelithError::InvalidArg("D2D copy out of bounds".into()));
        }
        if count == 0 {
            return Ok(());
        }
        #[cfg(moelith_has_cuda)]
        {
            let bytes = count * std::mem::size_of::<T>();
            // SAFETY: Both device ranges are verified in-bounds above.
            let rc = unsafe {
                let dst_ptr = self.as_mut_ptr().add(dst_offset).cast::<c_void>();
                moelith_cuda_memcpy_d2d_async(dst_ptr, src.ptr.cast_const(), bytes, stream.as_raw())
            };
            if rc != 0 {
                return Err(MoelithError::Io(std::io::Error::other(format!(
                    "cuda D2D failed rc={rc}"
                ))));
            }
            Ok(())
        }
        #[cfg(not(moelith_has_cuda))]
        {
            let _ = stream;
            Err(MoelithError::Unsupported(
                "CUDA kernels not compiled".into(),
            ))
        }
    }
}

impl<T: Copy> Drop for CudaDeviceBuf<T> {
    fn drop(&mut self) {
        #[cfg(moelith_has_cuda)]
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `moelith_cuda_malloc`.
            unsafe {
                let _ = moelith_cuda_free(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

pub fn cuda_stream_sync(stream: CudaStreamHandle) -> Result<()> {
    #[cfg(moelith_has_cuda)]
    {
        // SAFETY: `stream` is a valid CUDA stream or null (default stream).
        let rc = unsafe { moelith_cuda_stream_sync(stream.as_raw()) };
        if rc != 0 {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cudaStreamSynchronize failed rc={rc}"
            ))));
        }
        Ok(())
    }
    #[cfg(not(moelith_has_cuda))]
    {
        let _ = stream;
        Err(MoelithError::Unsupported(
            "CUDA kernels not compiled".into(),
        ))
    }
}

/// # Safety
/// `d_w` must point to at least `n * 4` valid device bytes of `f32` weights.
pub unsafe fn cuda_rms_norm_f32_dev(
    d_x: &CudaDeviceBuf<f32>,
    d_w: *const f32,
    eps: f32,
    d_out: &mut CudaDeviceBuf<f32>,
    n: usize,
    stream: CudaStreamHandle,
) -> Result<()> {
    if n == 0 || n > d_x.len() || n > d_out.len() {
        return Err(MoelithError::InvalidArg("cuda_rms_norm_dev bounds".into()));
    }
    #[cfg(moelith_has_cuda)]
    {
        let rc = unsafe {
            moelith_cuda_rms_norm_f32_dev(
                d_x.as_ptr(),
                d_w,
                eps,
                d_out.as_mut_ptr(),
                n,
                stream.as_raw(),
            )
        };
        if rc != 0 {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cuda_rms_norm_dev rc={rc}"
            ))));
        }
        Ok(())
    }
    #[cfg(not(moelith_has_cuda))]
    {
        let _ = (d_w, eps, stream);
        Err(MoelithError::Unsupported(
            "CUDA kernels not compiled".into(),
        ))
    }
}

/// # Safety
/// `d_w` must point to at least `head_dim * 4` valid device bytes of `f32` weights.
pub unsafe fn cuda_head_rms_norm_f32_dev(
    d_buf: &mut CudaDeviceBuf<f32>,
    d_w: *const f32,
    eps: f32,
    n_heads: usize,
    head_dim: usize,
    stream: CudaStreamHandle,
) -> Result<()> {
    if n_heads == 0 || head_dim == 0 || n_heads * head_dim > d_buf.len() {
        return Err(MoelithError::InvalidArg(
            "cuda_head_rms_norm_dev bounds".into(),
        ));
    }
    #[cfg(moelith_has_cuda)]
    {
        let rc = unsafe {
            moelith_cuda_head_rms_norm_f32_dev(
                d_buf.as_mut_ptr(),
                d_w,
                eps,
                n_heads,
                head_dim,
                stream.as_raw(),
            )
        };
        if rc != 0 {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cuda_head_rms_norm_dev rc={rc}"
            ))));
        }
        Ok(())
    }
    #[cfg(not(moelith_has_cuda))]
    {
        let _ = (d_w, eps, stream);
        Err(MoelithError::Unsupported(
            "CUDA kernels not compiled".into(),
        ))
    }
}

pub fn cuda_rope_neox_f32_dev(
    d_buf: &mut CudaDeviceBuf<f32>,
    d_cos_table: &CudaDeviceBuf<f32>,
    d_sin_table: &CudaDeviceBuf<f32>,
    pos: usize,
    n_heads: usize,
    head_dim: usize,
    stream: CudaStreamHandle,
) -> Result<()> {
    let half = head_dim / 2;
    let off = pos * half;
    if n_heads == 0
        || head_dim == 0
        || !head_dim.is_multiple_of(2)
        || n_heads * head_dim > d_buf.len()
        || off + half > d_cos_table.len()
        || off + half > d_sin_table.len()
    {
        return Err(MoelithError::InvalidArg("cuda_rope_neox_dev bounds".into()));
    }
    #[cfg(moelith_has_cuda)]
    {
        // SAFETY: `off + half <= table.len()` verified above.
        let rc = unsafe {
            moelith_cuda_rope_neox_f32_dev(
                d_buf.as_mut_ptr(),
                d_cos_table.as_ptr().add(off),
                d_sin_table.as_ptr().add(off),
                n_heads,
                head_dim,
                stream.as_raw(),
            )
        };
        if rc != 0 {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cuda_rope_neox_dev rc={rc}"
            ))));
        }
        Ok(())
    }
    #[cfg(not(moelith_has_cuda))]
    {
        let _ = stream;
        Err(MoelithError::Unsupported(
            "CUDA kernels not compiled".into(),
        ))
    }
}

pub fn cuda_silu_mul_f32_dev(
    d_gate: &CudaDeviceBuf<f32>,
    d_up: &CudaDeviceBuf<f32>,
    d_out: &mut CudaDeviceBuf<f32>,
    n: usize,
    stream: CudaStreamHandle,
) -> Result<()> {
    if n == 0 || n > d_gate.len() || n > d_up.len() || n > d_out.len() {
        return Err(MoelithError::InvalidArg("cuda_silu_mul_dev bounds".into()));
    }
    #[cfg(moelith_has_cuda)]
    {
        // SAFETY: Bounds verified above.
        let rc = unsafe {
            moelith_cuda_silu_mul_f32_dev(
                d_gate.as_ptr(),
                d_up.as_ptr(),
                d_out.as_mut_ptr(),
                n,
                stream.as_raw(),
            )
        };
        if rc != 0 {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cuda_silu_mul_dev rc={rc}"
            ))));
        }
        Ok(())
    }
    #[cfg(not(moelith_has_cuda))]
    {
        let _ = stream;
        Err(MoelithError::Unsupported(
            "CUDA kernels not compiled".into(),
        ))
    }
}

pub fn cuda_axpy_f32_dev(
    d_y: &mut CudaDeviceBuf<f32>,
    d_x: &CudaDeviceBuf<f32>,
    alpha: f32,
    n: usize,
    stream: CudaStreamHandle,
) -> Result<()> {
    if n == 0 || n > d_y.len() || n > d_x.len() {
        return Err(MoelithError::InvalidArg("cuda_axpy_dev bounds".into()));
    }
    #[cfg(moelith_has_cuda)]
    {
        // SAFETY: Bounds verified above.
        let rc = unsafe {
            moelith_cuda_axpy_f32_dev(d_y.as_mut_ptr(), d_x.as_ptr(), alpha, n, stream.as_raw())
        };
        if rc != 0 {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cuda_axpy_dev rc={rc}"
            ))));
        }
        Ok(())
    }
    #[cfg(not(moelith_has_cuda))]
    {
        let _ = (alpha, stream);
        Err(MoelithError::Unsupported(
            "CUDA kernels not compiled".into(),
        ))
    }
}

/// Dispatches warp-parallel device-pointer GEMV for `ggml_type` in [`SUPPORTED_CUDA_DEV_GEMV_TYPES`]
/// (`F32=0`, `F16=1`, `Q4_0=2`, `Q8_0=8`, `Q4_K=12`, `Q5_K=13`, `Q6_K=14`, `IQ4_NL=20`, `IQ3_S=21`, `IQ4_XS=23`, `BF16=30`).
///
/// # Safety
/// `d_weights` must point to a valid VRAM weight tensor of size `rows * ggml_bytes_per_row(ggml_type, cols)`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe fn cuda_gemv_ggml_dev(
    ggml_type: u32,
    d_weights: *const c_void,
    d_x: &CudaDeviceBuf<f32>,
    d_out: &mut CudaDeviceBuf<f32>,
    rows: usize,
    cols: usize,
    stream: CudaStreamHandle,
) -> Result<()> {
    if rows == 0 || cols == 0 || cols > d_x.len() || rows > d_out.len() {
        return Err(MoelithError::InvalidArg("cuda_gemv_dev bounds".into()));
    }
    #[cfg(moelith_has_cuda)]
    {
        let rc = match ggml_type {
            0 => unsafe {
                moelith_cuda_gemv_f32_dev(
                    d_weights.cast::<f32>(),
                    d_x.as_ptr(),
                    d_out.as_mut_ptr(),
                    rows,
                    cols,
                    stream.as_raw(),
                )
            },
            1 => unsafe {
                moelith_cuda_gemv_f16_dev(
                    d_weights.cast::<u16>(),
                    d_x.as_ptr(),
                    d_out.as_mut_ptr(),
                    rows,
                    cols,
                    stream.as_raw(),
                )
            },
            2 => unsafe {
                moelith_cuda_dequant_q4_0_gemv_dev(
                    d_weights.cast::<u8>(),
                    d_x.as_ptr(),
                    d_out.as_mut_ptr(),
                    rows,
                    cols,
                    stream.as_raw(),
                )
            },
            8 => unsafe {
                moelith_cuda_dequant_q8_0_gemv_dev(
                    d_weights.cast::<u8>(),
                    d_x.as_ptr(),
                    d_out.as_mut_ptr(),
                    rows,
                    cols,
                    stream.as_raw(),
                )
            },
            12 => unsafe {
                moelith_cuda_dequant_q4_k_gemv_dev(
                    d_weights.cast::<u8>(),
                    d_x.as_ptr(),
                    d_out.as_mut_ptr(),
                    rows,
                    cols,
                    stream.as_raw(),
                )
            },
            13 => unsafe {
                moelith_cuda_dequant_q5_k_gemv_dev(
                    d_weights.cast::<u8>(),
                    d_x.as_ptr(),
                    d_out.as_mut_ptr(),
                    rows,
                    cols,
                    stream.as_raw(),
                )
            },
            14 => unsafe {
                moelith_cuda_dequant_q6_k_gemv_dev(
                    d_weights.cast::<u8>(),
                    d_x.as_ptr(),
                    d_out.as_mut_ptr(),
                    rows,
                    cols,
                    stream.as_raw(),
                )
            },
            20 => unsafe {
                moelith_cuda_dequant_iq4_nl_gemv_dev(
                    d_weights.cast::<u8>(),
                    d_x.as_ptr(),
                    d_out.as_mut_ptr(),
                    rows,
                    cols,
                    stream.as_raw(),
                )
            },
            21 => unsafe {
                moelith_cuda_dequant_iq3_s_gemv_dev(
                    d_weights.cast::<u8>(),
                    d_x.as_ptr(),
                    d_out.as_mut_ptr(),
                    rows,
                    cols,
                    stream.as_raw(),
                )
            },
            23 => unsafe {
                moelith_cuda_dequant_iq4_xs_gemv_dev(
                    d_weights.cast::<u8>(),
                    d_x.as_ptr(),
                    d_out.as_mut_ptr(),
                    rows,
                    cols,
                    stream.as_raw(),
                )
            },
            30 => unsafe {
                moelith_cuda_gemv_bf16_dev(
                    d_weights.cast::<u16>(),
                    d_x.as_ptr(),
                    d_out.as_mut_ptr(),
                    rows,
                    cols,
                    stream.as_raw(),
                )
            },
            other => {
                return Err(MoelithError::Unsupported(format!(
                    "ggml_type {other} not yet supported in cuda_gemv_ggml_dev"
                )));
            }
        };
        if rc != 0 {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cuda_gemv_ggml_dev(type={ggml_type}) rc={rc}"
            ))));
        }
        Ok(())
    }
    #[cfg(not(moelith_has_cuda))]
    {
        let _ = (ggml_type, d_weights, stream);
        Err(MoelithError::Unsupported(
            "CUDA kernels not compiled".into(),
        ))
    }
}

#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn cuda_gqa_attention_f32_dev(
    d_q: &CudaDeviceBuf<f32>,
    d_k_cache: &CudaDeviceBuf<f32>,
    d_v_cache: &CudaDeviceBuf<f32>,
    d_out: &mut CudaDeviceBuf<f32>,
    n_q_heads: usize,
    n_kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
    stream: CudaStreamHandle,
) -> Result<()> {
    if n_q_heads == 0
        || n_kv_heads == 0
        || seq_len == 0
        || head_dim == 0
        || !n_q_heads.is_multiple_of(n_kv_heads)
        || n_q_heads * head_dim > d_q.len()
        || n_q_heads * head_dim > d_out.len()
        || seq_len * n_kv_heads * head_dim > d_k_cache.len()
        || seq_len * n_kv_heads * head_dim > d_v_cache.len()
    {
        return Err(MoelithError::InvalidArg("cuda_gqa_dev bounds".into()));
    }
    #[cfg(moelith_has_cuda)]
    {
        // SAFETY: All device buffer bounds verified above.
        let rc = unsafe {
            moelith_cuda_gqa_attention_f32_dev(
                d_q.as_ptr(),
                d_k_cache.as_ptr(),
                d_v_cache.as_ptr(),
                d_out.as_mut_ptr(),
                n_q_heads,
                n_kv_heads,
                seq_len,
                head_dim,
                stream.as_raw(),
            )
        };
        if rc != 0 {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cuda_gqa_dev rc={rc}"
            ))));
        }
        Ok(())
    }
    #[cfg(not(moelith_has_cuda))]
    {
        let _ = stream;
        Err(MoelithError::Unsupported(
            "CUDA kernels not compiled".into(),
        ))
    }
}

pub fn cuda_argmax_f32_dev(
    d_logits: &CudaDeviceBuf<f32>,
    d_out_idx: &mut CudaDeviceBuf<u32>,
    n: usize,
    stream: CudaStreamHandle,
) -> Result<u32> {
    if n == 0 || n > d_logits.len() || d_out_idx.is_empty() {
        return Err(MoelithError::InvalidArg("cuda_argmax_dev bounds".into()));
    }
    #[cfg(moelith_has_cuda)]
    {
        // SAFETY: Bounds verified above.
        let rc = unsafe {
            moelith_cuda_argmax_f32_dev(
                d_logits.as_ptr(),
                d_out_idx.as_mut_ptr(),
                n,
                stream.as_raw(),
            )
        };
        if rc != 0 {
            return Err(MoelithError::Io(std::io::Error::other(format!(
                "cuda_argmax_dev rc={rc}"
            ))));
        }
        let mut idx = [0u32; 1];
        d_out_idx.copy_to_host(&mut idx, stream)?;
        Ok(idx[0])
    }
    #[cfg(not(moelith_has_cuda))]
    {
        let _ = stream;
        Err(MoelithError::Unsupported(
            "CUDA kernels not compiled".into(),
        ))
    }
}
