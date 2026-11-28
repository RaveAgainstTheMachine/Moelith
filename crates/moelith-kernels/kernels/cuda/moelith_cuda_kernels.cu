#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "../iq3s_grid.h"

__constant__ uint32_t d_iq3s_grid[512] = {
    MOELITH_IQ3S_GRID_INIT
};

__constant__ int8_t d_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__global__ void rms_norm_f32_kernel(
    const float *x,
    const float *weight,
    float eps,
    float *out,
    size_t n
) {
    __shared__ float shared_sum[256];
    unsigned int tid = threadIdx.x;
    float local = 0.0f;
    for (size_t i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        local += v * v;
    }
    shared_sum[tid] = local;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        __syncthreads();
    }

    float inv_rms = rsqrtf(shared_sum[0] / (float)n + eps);
    for (size_t i = tid; i < n; i += blockDim.x) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

__global__ void silu_mul_f32_kernel(
    const float *gate,
    const float *up,
    float *out,
    size_t n
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + expf(-g));
        out[i] = g * sig * up[i];
    }
}

__device__ __forceinline__ void cuda_get_scale_min_k4(
    int j,
    const uint8_t *q,
    uint8_t *d,
    uint8_t *m
) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__global__ void dequant_q4_k_gemv_kernel(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) {
        return;
    }
    size_t blocks_per_row = cols / 256u;
    size_t row_stride = blocks_per_row * 144u;
    const uint8_t *row_ptr = blocks + r * row_stride;

    double acc = 0.0;
    for (size_t b = 0; b < blocks_per_row; ++b) {
        const uint8_t *blk = row_ptr + b * 144u;
        __half dh, dminh;
        memcpy(&dh, blk, sizeof(__half));
        memcpy(&dminh, blk + 2u, sizeof(__half));
        double d = (double)__half2float(dh);
        double dmin = (double)__half2float(dminh);
        const uint8_t *scales = blk + 4u;
        const uint8_t *qs = blk + 16u;
        const float *xb = x + b * 256u;

        int is = 0;
        size_t x_off = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            cuda_get_scale_min_k4(is, scales, &sc1, &m1);
            cuda_get_scale_min_k4(is + 1, scales, &sc2, &m2);
            double d1 = d * (double)sc1;
            double min1 = dmin * (double)m1;
            double d2 = d * (double)sc2;
            double min2 = dmin * (double)m2;
            const uint8_t *q = qs + (j / 2);

            for (size_t l = 0; l < 32u; ++l) {
                double w = d1 * (double)(q[l] & 0x0Fu) - min1;
                acc += w * (double)xb[x_off + l];
            }
            for (size_t l = 0; l < 32u; ++l) {
                double w = d2 * (double)(q[l] >> 4) - min2;
                acc += w * (double)xb[x_off + 32u + l];
            }
            x_off += 64u;
            is += 2;
        }
    }
    out[r] = (float)acc;
}

__global__ void dequant_q4_k_gemm_kernel(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols,
    size_t batch_k
) {
    size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t k = (size_t)blockIdx.y;
    if (r >= rows || k >= batch_k) {
        return;
    }
    size_t blocks_per_row = cols / 256u;
    size_t row_stride = blocks_per_row * 144u;
    const uint8_t *row_ptr = blocks + r * row_stride;
    const float *xk = x + k * cols;

    double acc = 0.0;
    for (size_t b = 0; b < blocks_per_row; ++b) {
        const uint8_t *blk = row_ptr + b * 144u;
        __half dh, dminh;
        memcpy(&dh, blk, sizeof(__half));
        memcpy(&dminh, blk + 2u, sizeof(__half));
        double d = (double)__half2float(dh);
        double dmin = (double)__half2float(dminh);
        const uint8_t *scales = blk + 4u;
        const uint8_t *qs = blk + 16u;
        const float *xb = xk + b * 256u;

        int is = 0;
        size_t x_off = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            cuda_get_scale_min_k4(is, scales, &sc1, &m1);
            cuda_get_scale_min_k4(is + 1, scales, &sc2, &m2);
            double d1 = d * (double)sc1;
            double min1 = dmin * (double)m1;
            double d2 = d * (double)sc2;
            double min2 = dmin * (double)m2;
            const uint8_t *q = qs + (j / 2);

            for (size_t l = 0; l < 32u; ++l) {
                double w = d1 * (double)(q[l] & 0x0Fu) - min1;
                acc += w * (double)xb[x_off + l];
            }
            for (size_t l = 0; l < 32u; ++l) {
                double w = d2 * (double)(q[l] >> 4) - min2;
                acc += w * (double)xb[x_off + 32u + l];
            }
            x_off += 64u;
            is += 2;
        }
    }
    out[k * rows + r] = (float)acc;
}

__global__ void bs2_fused_gemv_kernel(
    const uint8_t *base_blocks,
    const uint8_t *delta_blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) {
        return;
    }
    size_t bpr = cols / 32u;
    const uint8_t *base_row = base_blocks + r * (bpr * 10u);
    const uint8_t *delta_row = delta_blocks + r * (bpr * 8u);
    double acc = 0.0;
    for (size_t b = 0; b < bpr; ++b) {
        const uint8_t *bblk = base_row + b * 10u;
        const uint8_t *dblk = delta_row + b * 8u;
        __half sh;
        memcpy(&sh, bblk, sizeof(__half));
        double scale = (double)__half2float(sh);
        const uint8_t *bq = bblk + 2u;
        const float *xb = x + b * 32u;
        double bdot = 0.0;
        for (size_t j = 0; j < 8u; ++j) {
            uint8_t bb = bq[j];
            uint8_t db = dblk[j];
            for (size_t sub = 0; sub < 4u; ++sub) {
                int c_base = (int)((bb >> (2u * sub)) & 3u);
                int c_delta = (int)((db >> (2u * sub)) & 3u);
                double w = (double)(c_base * 4 + c_delta) - 7.5;
                bdot += w * (double)xb[j * 4u + sub];
            }
        }
        acc += scale * bdot;
    }
    out[r] = (float)acc;
}

extern "C" {

int32_t moelith_cuda_rms_norm_f32_host(
    const float *x,
    const float *weight,
    float eps,
    float *out,
    size_t n
) {
    if (!x || !weight || !out || n == 0) {
        return 1;
    }
    float *d_x = nullptr, *d_w = nullptr, *d_o = nullptr;
    size_t bytes = n * sizeof(float);
    if (cudaMalloc(&d_x, bytes) != cudaSuccess) return 2;
    if (cudaMalloc(&d_w, bytes) != cudaSuccess) { cudaFree(d_x); return 2; }
    if (cudaMalloc(&d_o, bytes) != cudaSuccess) { cudaFree(d_x); cudaFree(d_w); return 2; }

    cudaError_t err = cudaMemcpy(d_x, x, bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_w, weight, bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        rms_norm_f32_kernel<<<1, 256>>>(d_x, d_w, eps, d_o, n);
        err = cudaDeviceSynchronize();
    }
    if (err == cudaSuccess) err = cudaMemcpy(out, d_o, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_o);
    return (err == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_silu_mul_f32_host(
    const float *gate,
    const float *up,
    float *out,
    size_t n
) {
    if (!gate || !up || !out || n == 0) {
        return 1;
    }
    float *d_g = nullptr, *d_u = nullptr, *d_o = nullptr;
    size_t bytes = n * sizeof(float);
    if (cudaMalloc(&d_g, bytes) != cudaSuccess) return 2;
    if (cudaMalloc(&d_u, bytes) != cudaSuccess) { cudaFree(d_g); return 2; }
    if (cudaMalloc(&d_o, bytes) != cudaSuccess) { cudaFree(d_g); cudaFree(d_u); return 2; }

    cudaError_t err = cudaMemcpy(d_g, gate, bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_u, up, bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        unsigned int threads = 256;
        unsigned int blocks = (unsigned int)((n + threads - 1) / threads);
        silu_mul_f32_kernel<<<blocks, threads>>>(d_g, d_u, d_o, n);
        err = cudaDeviceSynchronize();
    }
    if (err == cudaSuccess) err = cudaMemcpy(out, d_o, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_g);
    cudaFree(d_u);
    cudaFree(d_o);
    return (err == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_dequant_q4_k_gemv_host(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    if (!blocks || !x || !out || rows == 0 || cols == 0 || (cols % 256u) != 0) {
        return 1;
    }
    size_t blk_bytes = rows * (cols / 256u) * 144u;
    size_t x_bytes = cols * sizeof(float);
    size_t out_bytes = rows * sizeof(float);
    uint8_t *d_b = nullptr;
    float *d_x = nullptr, *d_o = nullptr;
    if (cudaMalloc(&d_b, blk_bytes) != cudaSuccess) return 2;
    if (cudaMalloc(&d_x, x_bytes) != cudaSuccess) { cudaFree(d_b); return 2; }
    if (cudaMalloc(&d_o, out_bytes) != cudaSuccess) { cudaFree(d_b); cudaFree(d_x); return 2; }

    cudaError_t err = cudaMemcpy(d_b, blocks, blk_bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_x, x, x_bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        unsigned int threads = 128;
        unsigned int blocks_grid = (unsigned int)((rows + threads - 1) / threads);
        dequant_q4_k_gemv_kernel<<<blocks_grid, threads>>>(d_b, d_x, d_o, rows, cols);
        err = cudaDeviceSynchronize();
    }
    if (err == cudaSuccess) err = cudaMemcpy(out, d_o, out_bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_b);
    cudaFree(d_x);
    cudaFree(d_o);
    return (err == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_dequant_q4_k_gemm_host(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols,
    size_t batch_k
) {
    if (!blocks || !x || !out || rows == 0 || cols == 0 || batch_k == 0 || (cols % 256u) != 0) {
        return 1;
    }
    size_t blk_bytes = rows * (cols / 256u) * 144u;
    size_t x_bytes = batch_k * cols * sizeof(float);
    size_t out_bytes = batch_k * rows * sizeof(float);
    uint8_t *d_b = nullptr;
    float *d_x = nullptr, *d_o = nullptr;
    if (cudaMalloc(&d_b, blk_bytes) != cudaSuccess) return 2;
    if (cudaMalloc(&d_x, x_bytes) != cudaSuccess) { cudaFree(d_b); return 2; }
    if (cudaMalloc(&d_o, out_bytes) != cudaSuccess) { cudaFree(d_b); cudaFree(d_x); return 2; }

    cudaError_t err = cudaMemcpy(d_b, blocks, blk_bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_x, x, x_bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        dim3 threads(128, 1);
        dim3 grid((unsigned int)((rows + 127) / 128), (unsigned int)batch_k);
        dequant_q4_k_gemm_kernel<<<grid, threads>>>(d_b, d_x, d_o, rows, cols, batch_k);
        err = cudaDeviceSynchronize();
    }
    if (err == cudaSuccess) err = cudaMemcpy(out, d_o, out_bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_b);
    cudaFree(d_x);
    cudaFree(d_o);
    return (err == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_bs2_fused_gemv_host(
    const uint8_t *base_blocks,
    const uint8_t *delta_blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    if (!base_blocks || !delta_blocks || !x || !out || rows == 0 || cols == 0 || (cols % 32u) != 0) {
        return 1;
    }
    size_t bpr = cols / 32u;
    size_t base_bytes = rows * bpr * 10u;
    size_t delta_bytes = rows * bpr * 8u;
    size_t x_bytes = cols * sizeof(float);
    size_t out_bytes = rows * sizeof(float);
    uint8_t *d_base = nullptr, *d_delta = nullptr;
    float *d_x = nullptr, *d_o = nullptr;
    if (cudaMalloc(&d_base, base_bytes) != cudaSuccess) return 2;
    if (cudaMalloc(&d_delta, delta_bytes) != cudaSuccess) { cudaFree(d_base); return 2; }
    if (cudaMalloc(&d_x, x_bytes) != cudaSuccess) { cudaFree(d_base); cudaFree(d_delta); return 2; }
    if (cudaMalloc(&d_o, out_bytes) != cudaSuccess) { cudaFree(d_base); cudaFree(d_delta); cudaFree(d_x); return 2; }

    cudaError_t err = cudaMemcpy(d_base, base_blocks, base_bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_delta, delta_blocks, delta_bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_x, x, x_bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        unsigned int threads = 128;
        unsigned int grid = (unsigned int)((rows + threads - 1) / threads);
        bs2_fused_gemv_kernel<<<grid, threads>>>(d_base, d_delta, d_x, d_o, rows, cols);
        err = cudaDeviceSynchronize();
    }
    if (err == cudaSuccess) err = cudaMemcpy(out, d_o, out_bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_base);
    cudaFree(d_delta);
    cudaFree(d_x);
    cudaFree(d_o);
    return (err == cudaSuccess) ? 0 : 3;
}

} // extern "C"

/* ============================================================================
 * Phase 6 (v0.6.0): Persistent Device Memory & Warp-Parallel `*_dev` Kernels
 * Zero per-call cudaMalloc, zero host-bounce weight copies.
 * ============================================================================ */

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__global__ void head_rms_norm_f32_kernel(
    float *buf,
    const float *weight,
    float eps,
    size_t n_heads,
    size_t head_dim
) {
    size_t h = (size_t)blockIdx.x;
    if (h >= n_heads) return;
    float *row = buf + h * head_dim;

    __shared__ float shared_sum[128];
    unsigned int tid = threadIdx.x;
    float local = 0.0f;
    for (size_t i = tid; i < head_dim; i += blockDim.x) {
        float v = row[i];
        local += v * v;
    }
    shared_sum[tid] = local;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        __syncthreads();
    }
    float inv_rms = rsqrtf(shared_sum[0] / (float)head_dim + eps);
    for (size_t i = tid; i < head_dim; i += blockDim.x) {
        row[i] = row[i] * inv_rms * weight[i];
    }
}

__global__ void rope_neox_f32_kernel(
    float *buf,
    const float *cos_row,
    const float *sin_row,
    size_t n_heads,
    size_t head_dim
) {
    size_t half = head_dim / 2u;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = n_heads * half;
    if (idx >= total) return;
    size_t h = idx / half;
    size_t i = idx % half;
    float *row = buf + h * head_dim;
    float x0 = row[i];
    float x1 = row[i + half];
    float c = cos_row[i];
    float s = sin_row[i];
    row[i] = x0 * c - x1 * s;
    row[i + half] = x0 * s + x1 * c;
}

__global__ void axpy_f32_kernel(
    float *y,
    const float *x,
    float alpha,
    size_t n
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] += alpha * x[i];
    }
}

/* 1 warp (32 lanes) per output row, 4 warps (128 threads) per block. */
__global__ void gemv_f32_warp_kernel(
    const float *w,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    size_t r = (size_t)blockIdx.x * 4u + warp_id;
    if (r >= rows) return;

    const float *row = w + r * cols;
    float acc = 0.0f;
    for (size_t c = lane; c < cols; c += 32u) {
        acc = fmaf(row[c], x[c], acc);
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0u) {
        out[r] = acc;
    }
}

/* 1 warp (32 lanes) per output row; all 32 lanes cooperate across each Q4_K superblock. */
__global__ void dequant_q4_k_gemv_warp_kernel(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    size_t r = (size_t)blockIdx.x * 4u + warp_id;
    if (r >= rows) return;

    size_t blocks_per_row = cols / 256u;
    const uint8_t *row_ptr = blocks + r * blocks_per_row * 144u;

    float acc = 0.0f;
    for (size_t b = 0; b < blocks_per_row; ++b) {
        const uint8_t *blk = row_ptr + b * 144u;
        __half dh, dminh;
        memcpy(&dh, blk, sizeof(__half));
        memcpy(&dminh, blk + 2u, sizeof(__half));
        float d = __half2float(dh);
        float dmin = __half2float(dminh);
        const uint8_t *scales = blk + 4u;
        const uint8_t *qs = blk + 16u;
        const float *xb = x + b * 256u;

        int is = 0;
        size_t x_off = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            cuda_get_scale_min_k4(is, scales, &sc1, &m1);
            cuda_get_scale_min_k4(is + 1, scales, &sc2, &m2);
            float d1 = d * (float)sc1;
            float min1 = dmin * (float)m1;
            float d2 = d * (float)sc2;
            float min2 = dmin * (float)m2;
            const uint8_t *q = qs + (j / 2);

            uint8_t ql = q[lane];
            float w1 = fmaf(d1, (float)(ql & 0x0Fu), -min1);
            float w2 = fmaf(d2, (float)(ql >> 4), -min2);
            acc = fmaf(w1, xb[x_off + lane], acc);
            acc = fmaf(w2, xb[x_off + 32u + lane], acc);
            x_off += 64u;
            is += 2;
        }
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0u) {
        out[r] = acc;
    }
}

/* 1 warp (32 lanes) per output row; all 32 lanes cooperate across each Q6_K superblock (210B). */
__global__ void dequant_q6_k_gemv_warp_kernel(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    size_t r = (size_t)blockIdx.x * 4u + warp_id;
    if (r >= rows) return;

    size_t blocks_per_row = cols / 256u;
    const uint8_t *row_ptr = blocks + r * blocks_per_row * 210u;

    float acc = 0.0f;
    unsigned int is = lane >> 4; /* 0 for lanes 0..15, 1 for lanes 16..31 */
    for (size_t b = 0; b < blocks_per_row; ++b) {
        const uint8_t *blk = row_ptr + b * 210u;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128u;
        const int8_t *sc = (const int8_t *)(blk + 192u);
        __half dh;
        memcpy(&dh, blk + 208u, sizeof(__half));
        float d = __half2float(dh);
        const float *xb = x + b * 256u;

        for (size_t n = 0; n < 256u; n += 128u) {
            const uint8_t *ql_n = ql + (n / 2u);
            const uint8_t *qh_n = qh + (n / 4u);
            const int8_t *sc_n = sc + (n / 16u);
            const float *xn = xb + n;

            uint8_t qh_b = qh_n[lane];
            uint8_t ql_lo = ql_n[lane];
            uint8_t ql_hi = ql_n[lane + 32u];

            float q1 = (float)((int)((ql_lo & 0x0Fu) | ((qh_b & 3u) << 4)) - 32);
            float q2 = (float)((int)((ql_hi & 0x0Fu) | (((qh_b >> 2) & 3u) << 4)) - 32);
            float q3 = (float)((int)((ql_lo >> 4) | (((qh_b >> 4) & 3u) << 4)) - 32);
            float q4 = (float)((int)((ql_hi >> 4) | (((qh_b >> 6) & 3u) << 4)) - 32);

            acc = fmaf(d * (float)sc_n[is] * q1, xn[lane], acc);
            acc = fmaf(d * (float)sc_n[is + 2u] * q2, xn[lane + 32u], acc);
            acc = fmaf(d * (float)sc_n[is + 4u] * q3, xn[lane + 64u], acc);
            acc = fmaf(d * (float)sc_n[is + 6u] * q4, xn[lane + 96u], acc);
        }
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0u) {
        out[r] = acc;
    }
}

/* 1 warp (32 lanes) per output row; F16 dense GEMV. */
__global__ void gemv_f16_warp_kernel(
    const uint16_t *w,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    size_t r = (size_t)blockIdx.x * 4u + warp_id;
    if (r >= rows) return;

    const uint16_t *row = w + r * cols;
    float acc = 0.0f;
    for (size_t c = lane; c < cols; c += 32u) {
        __half h;
        uint16_t bits = row[c];
        memcpy(&h, &bits, sizeof(__half));
        acc = fmaf(__half2float(h), x[c], acc);
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0u) {
        out[r] = acc;
    }
}

/* 1 warp (32 lanes) per output row; BF16 dense GEMV. */
__global__ void gemv_bf16_warp_kernel(
    const uint16_t *w,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    size_t r = (size_t)blockIdx.x * 4u + warp_id;
    if (r >= rows) return;

    const uint16_t *row = w + r * cols;
    float acc = 0.0f;
    for (size_t c = lane; c < cols; c += 32u) {
        uint32_t bits = ((uint32_t)row[c]) << 16;
        float fv;
        memcpy(&fv, &bits, sizeof(float));
        acc = fmaf(fv, x[c], acc);
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0u) {
        out[r] = acc;
    }
}

/* 1 warp (32 lanes) per output row; Q4_0 (18B / 32 elems). */
__global__ void dequant_q4_0_gemv_warp_kernel(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    size_t r = (size_t)blockIdx.x * 4u + warp_id;
    if (r >= rows) return;

    size_t bpr = cols / 32u;
    const uint8_t *row_ptr = blocks + r * bpr * 18u;
    unsigned int j = lane & 15u;
    unsigned int hi = lane >> 4; /* 0 for 0..15, 1 for 16..31 */

    float acc = 0.0f;
    for (size_t b = 0; b < bpr; ++b) {
        const uint8_t *blk = row_ptr + b * 18u;
        __half dh;
        memcpy(&dh, blk, sizeof(__half));
        float d = __half2float(dh);
        uint8_t qbyte = blk[2u + j];
        int qv = hi ? (int)(qbyte >> 4) : (int)(qbyte & 0x0Fu);
        float w = d * (float)(qv - 8);
        acc = fmaf(w, x[b * 32u + lane], acc);
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0u) {
        out[r] = acc;
    }
}

/* 1 warp (32 lanes) per output row; Q8_0 (34B / 32 elems). */
__global__ void dequant_q8_0_gemv_warp_kernel(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    size_t r = (size_t)blockIdx.x * 4u + warp_id;
    if (r >= rows) return;

    size_t bpr = cols / 32u;
    const uint8_t *row_ptr = blocks + r * bpr * 34u;

    float acc = 0.0f;
    for (size_t b = 0; b < bpr; ++b) {
        const uint8_t *blk = row_ptr + b * 34u;
        __half dh;
        memcpy(&dh, blk, sizeof(__half));
        float d = __half2float(dh);
        int8_t qs = (int8_t)blk[2u + lane];
        acc = fmaf(d * (float)qs, x[b * 32u + lane], acc);
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0u) {
        out[r] = acc;
    }
}

/* 1 warp (32 lanes) per output row; Q5_K (176B / 256 elems). */
__global__ void dequant_q5_k_gemv_warp_kernel(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    size_t r = (size_t)blockIdx.x * 4u + warp_id;
    if (r >= rows) return;

    size_t bpr = cols / 256u;
    const uint8_t *row_ptr = blocks + r * bpr * 176u;

    float acc = 0.0f;
    for (size_t b = 0; b < bpr; ++b) {
        const uint8_t *blk = row_ptr + b * 176u;
        __half dh, dminh;
        memcpy(&dh, blk, sizeof(__half));
        memcpy(&dminh, blk + 2u, sizeof(__half));
        float d = __half2float(dh);
        float dmin = __half2float(dminh);
        const uint8_t *scales = blk + 4u;
        const uint8_t *qh = blk + 16u;
        const uint8_t *qs = blk + 48u;
        const float *xb = x + b * 256u;

        uint8_t qh_l = qh[lane];
        int is = 0;
        uint8_t u1 = 1u;
        uint8_t u2 = 2u;
        size_t x_off = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            cuda_get_scale_min_k4(is, scales, &sc1, &m1);
            cuda_get_scale_min_k4(is + 1, scales, &sc2, &m2);
            float d1 = d * (float)sc1;
            float min1 = dmin * (float)m1;
            float d2 = d * (float)sc2;
            float min2 = dmin * (float)m2;
            uint8_t ql = qs[(j / 2) + (int)lane];

            int v0 = (int)(ql & 0x0Fu) + ((qh_l & u1) ? 16 : 0);
            int v1 = (int)(ql >> 4) + ((qh_l & u2) ? 16 : 0);
            float w1 = fmaf(d1, (float)v0, -min1);
            float w2 = fmaf(d2, (float)v1, -min2);
            acc = fmaf(w1, xb[x_off + lane], acc);
            acc = fmaf(w2, xb[x_off + 32u + lane], acc);
            x_off += 64u;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0u) {
        out[r] = acc;
    }
}

/* 1 warp (32 lanes) per output row; IQ4_NL (18B / 32 elems). */
__global__ void dequant_iq4_nl_gemv_warp_kernel(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    size_t r = (size_t)blockIdx.x * 4u + warp_id;
    if (r >= rows) return;

    size_t bpr = cols / 32u;
    const uint8_t *row_ptr = blocks + r * bpr * 18u;
    unsigned int j = lane & 15u;
    unsigned int hi = lane >> 4;

    float acc = 0.0f;
    for (size_t b = 0; b < bpr; ++b) {
        const uint8_t *blk = row_ptr + b * 18u;
        __half dh;
        memcpy(&dh, blk, sizeof(__half));
        float d = __half2float(dh);
        uint8_t qbyte = blk[2u + j];
        unsigned int qidx = hi ? (unsigned int)(qbyte >> 4) : (unsigned int)(qbyte & 0x0Fu);
        float w = d * (float)d_kvalues_iq4nl[qidx];
        acc = fmaf(w, x[b * 32u + lane], acc);
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0u) {
        out[r] = acc;
    }
}

/* 1 warp (32 lanes) per output row; IQ4_XS (136B / 256 elems). */
__global__ void dequant_iq4_xs_gemv_warp_kernel(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    size_t r = (size_t)blockIdx.x * 4u + warp_id;
    if (r >= rows) return;

    size_t bpr = cols / 256u;
    const uint8_t *row_ptr = blocks + r * bpr * 136u;
    unsigned int j = lane & 15u;
    unsigned int hi = lane >> 4;

    float acc = 0.0f;
    for (size_t b = 0; b < bpr; ++b) {
        const uint8_t *blk = row_ptr + b * 136u;
        __half dh;
        memcpy(&dh, blk, sizeof(__half));
        float d = __half2float(dh);
        uint16_t scales_h = (uint16_t)blk[2u] | ((uint16_t)blk[3u] << 8);
        const uint8_t *scales_l = blk + 4u;
        const uint8_t *qs = blk + 8u;
        const float *xb = x + b * 256u;

        for (unsigned int ib = 0; ib < 8u; ++ib) {
            int ls = (int)(((scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu)
                         | (((scales_h >> (2u * ib)) & 3u) << 4));
            float dl = d * (float)(ls - 32);
            uint8_t qbyte = qs[ib * 16u + j];
            unsigned int qidx = hi ? (unsigned int)(qbyte >> 4) : (unsigned int)(qbyte & 0x0Fu);
            acc = fmaf(dl * (float)d_kvalues_iq4nl[qidx], xb[ib * 32u + lane], acc);
        }
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0u) {
        out[r] = acc;
    }
}

/* 1 warp (32 lanes) per output row; IQ3_S (110B / 256 elems, 8 elems per lane). */
__global__ void dequant_iq3_s_gemv_warp_kernel(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    size_t r = (size_t)blockIdx.x * 4u + warp_id;
    if (r >= rows) return;

    size_t bpr = cols / 256u;
    const uint8_t *row_ptr = blocks + r * bpr * 110u;
    unsigned int ib32 = lane >> 2;
    unsigned int l = lane & 3u;

    float acc = 0.0f;
    for (size_t b = 0; b < bpr; ++b) {
        const uint8_t *blk = row_ptr + b * 110u;
        __half dh;
        memcpy(&dh, blk, sizeof(__half));
        float d = __half2float(dh);
        const uint8_t *qs = blk + 2u;
        const uint8_t *qh = blk + 66u;
        const uint8_t *signs = blk + 74u;
        const uint8_t *scales = blk + 106u;
        const float *x8 = x + b * 256u + lane * 8u;

        unsigned int sc = (unsigned int)((scales[ib32 >> 1] >> (4u * (ib32 & 1u))) & 0x0Fu);
        float dl = d * (float)(1u + 2u * sc);
        uint8_t qh_b = qh[ib32];
        uint32_t idx1 = (uint32_t)qs[8u * ib32 + 2u * l]
                      | (((uint32_t)(qh_b >> (2u * l)) & 1u) << 8);
        uint32_t idx2 = (uint32_t)qs[8u * ib32 + 2u * l + 1u]
                      | (((uint32_t)(qh_b >> (2u * l + 1u)) & 1u) << 8);
        uint32_t g1 = d_iq3s_grid[idx1];
        uint32_t g2 = d_iq3s_grid[idx2];
        uint8_t sb = signs[lane];

        #pragma unroll
        for (unsigned int j = 0; j < 4u; ++j) {
            float b1 = (float)((g1 >> (8u * j)) & 0xFFu);
            float b2 = (float)((g2 >> (8u * j)) & 0xFFu);
            float s1 = (sb & (1u << j)) ? -dl : dl;
            float s2 = (sb & (1u << (j + 4u))) ? -dl : dl;
            acc = fmaf(s1 * b1, x8[j], acc);
            acc = fmaf(s2 * b2, x8[j + 4u], acc);
        }
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0u) {
        out[r] = acc;
    }
}

/* Single-token GQA decode attention: 1 block (128 threads) per query head, online softmax. */
__global__ void gqa_attention_f32_kernel(
    const float *q,
    const float *k_cache,
    const float *v_cache,
    float *out,
    size_t n_q_heads,
    size_t n_kv_heads,
    size_t seq_len,
    size_t head_dim
) {
    size_t qh = (size_t)blockIdx.x;
    if (qh >= n_q_heads) return;

    size_t group = n_q_heads / n_kv_heads;
    size_t kvh = qh / group;
    size_t kv_stride = n_kv_heads * head_dim;
    const float *q_ptr = q + qh * head_dim;
    float *o_ptr = out + qh * head_dim;
    double scale = 1.0 / sqrt((double)head_dim);

    unsigned int tid = threadIdx.x;
    __shared__ double s_reduce[128];
    __shared__ double s_max;
    __shared__ double s_sum;

    double running_max = -1e300;
    double running_sum = 0.0;

    /* Per-thread accumulator for head_dim elements (supports head_dim <= 512 with 128 threads). */
    double acc_v[4] = {0.0, 0.0, 0.0, 0.0};

    for (size_t t = 0; t < seq_len; ++t) {
        const float *k_ptr = k_cache + t * kv_stride + kvh * head_dim;
        const float *v_ptr = v_cache + t * kv_stride + kvh * head_dim;

        double dot_part = 0.0;
        for (size_t d = tid; d < head_dim; d += blockDim.x) {
            dot_part += (double)q_ptr[d] * (double)k_ptr[d];
        }
        s_reduce[tid] = dot_part;
        __syncthreads();
        for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_reduce[tid] += s_reduce[tid + stride];
            }
            __syncthreads();
        }
        double score = s_reduce[0] * scale;

        double new_max = (score > running_max) ? score : running_max;
        double rescale = (t == 0) ? 0.0 : exp(running_max - new_max);
        double p = exp(score - new_max);
        running_sum = running_sum * rescale + p;
        running_max = new_max;

        unsigned int slot = 0;
        for (size_t d = tid; d < head_dim; d += blockDim.x) {
            acc_v[slot] = acc_v[slot] * rescale + p * (double)v_ptr[d];
            slot++;
        }
    }

    if (tid == 0) {
        s_max = running_max;
        s_sum = running_sum;
    }
    __syncthreads();
    (void)s_max;
    double inv_sum = (s_sum > 0.0) ? (1.0 / s_sum) : 0.0;
    unsigned int slot = 0;
    for (size_t d = tid; d < head_dim; d += blockDim.x) {
        o_ptr[d] = (float)(acc_v[slot] * inv_sum);
        slot++;
    }
}

__global__ void argmax_f32_kernel(
    const float *logits,
    uint32_t *out_idx,
    size_t n
) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    unsigned int tid = threadIdx.x;

    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0u;
    for (size_t i = tid; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = (uint32_t)i;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            uint32_t oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        *out_idx = s_idx[0];
    }
}

extern "C" {

int32_t moelith_cuda_malloc(void **out_ptr, size_t bytes) {
    if (!out_ptr || bytes == 0) return 1;
    return (cudaMalloc(out_ptr, bytes) == cudaSuccess) ? 0 : 2;
}

int32_t moelith_cuda_free(void *ptr) {
    if (!ptr) return 0;
    return (cudaFree(ptr) == cudaSuccess) ? 0 : 2;
}

int32_t moelith_cuda_memcpy_h2d_async(void *dst, const void *src, size_t bytes, void *stream) {
    if (!dst || !src || bytes == 0) return 1;
    cudaStream_t st = (cudaStream_t)stream;
    return (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st) == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_memcpy_d2h_async(void *dst, const void *src, size_t bytes, void *stream) {
    if (!dst || !src || bytes == 0) return 1;
    cudaStream_t st = (cudaStream_t)stream;
    return (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, st) == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_memcpy_d2d_async(void *dst, const void *src, size_t bytes, void *stream) {
    if (!dst || !src || bytes == 0) return 1;
    cudaStream_t st = (cudaStream_t)stream;
    return (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st) == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_stream_sync(void *stream) {
    cudaStream_t st = (cudaStream_t)stream;
    return (cudaStreamSynchronize(st) == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_rms_norm_f32_dev(
    const float *d_x,
    const float *d_w,
    float eps,
    float *d_out,
    size_t n,
    void *stream
) {
    if (!d_x || !d_w || !d_out || n == 0) return 1;
    rms_norm_f32_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(d_x, d_w, eps, d_out, n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_head_rms_norm_f32_dev(
    float *d_buf,
    const float *d_w,
    float eps,
    size_t n_heads,
    size_t head_dim,
    void *stream
) {
    if (!d_buf || !d_w || n_heads == 0 || head_dim == 0) return 1;
    head_rms_norm_f32_kernel<<<(unsigned int)n_heads, 128, 0, (cudaStream_t)stream>>>(
        d_buf, d_w, eps, n_heads, head_dim
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_rope_neox_f32_dev(
    float *d_buf,
    const float *d_cos_row,
    const float *d_sin_row,
    size_t n_heads,
    size_t head_dim,
    void *stream
) {
    if (!d_buf || !d_cos_row || !d_sin_row || n_heads == 0 || head_dim == 0 || (head_dim % 2u) != 0) {
        return 1;
    }
    size_t total = n_heads * (head_dim / 2u);
    unsigned int threads = 256u;
    unsigned int grid = (unsigned int)((total + threads - 1u) / threads);
    rope_neox_f32_kernel<<<grid, threads, 0, (cudaStream_t)stream>>>(
        d_buf, d_cos_row, d_sin_row, n_heads, head_dim
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_silu_mul_f32_dev(
    const float *d_gate,
    const float *d_up,
    float *d_out,
    size_t n,
    void *stream
) {
    if (!d_gate || !d_up || !d_out || n == 0) return 1;
    unsigned int threads = 256u;
    unsigned int grid = (unsigned int)((n + threads - 1u) / threads);
    silu_mul_f32_kernel<<<grid, threads, 0, (cudaStream_t)stream>>>(d_gate, d_up, d_out, n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_axpy_f32_dev(
    float *d_y,
    const float *d_x,
    float alpha,
    size_t n,
    void *stream
) {
    if (!d_y || !d_x || n == 0) return 1;
    unsigned int threads = 256u;
    unsigned int grid = (unsigned int)((n + threads - 1u) / threads);
    axpy_f32_kernel<<<grid, threads, 0, (cudaStream_t)stream>>>(d_y, d_x, alpha, n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_gemv_f32_dev(
    const float *d_w,
    const float *d_x,
    float *d_out,
    size_t rows,
    size_t cols,
    void *stream
) {
    if (!d_w || !d_x || !d_out || rows == 0 || cols == 0) return 1;
    unsigned int grid = (unsigned int)((rows + 3u) / 4u);
    gemv_f32_warp_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(d_w, d_x, d_out, rows, cols);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_dequant_q4_k_gemv_dev(
    const uint8_t *d_blocks,
    const float *d_x,
    float *d_out,
    size_t rows,
    size_t cols,
    void *stream
) {
    if (!d_blocks || !d_x || !d_out || rows == 0 || cols == 0 || (cols % 256u) != 0) return 1;
    unsigned int grid = (unsigned int)((rows + 3u) / 4u);
    dequant_q4_k_gemv_warp_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        d_blocks, d_x, d_out, rows, cols
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_dequant_q6_k_gemv_dev(
    const uint8_t *d_blocks,
    const float *d_x,
    float *d_out,
    size_t rows,
    size_t cols,
    void *stream
) {
    if (!d_blocks || !d_x || !d_out || rows == 0 || cols == 0 || (cols % 256u) != 0) return 1;
    unsigned int grid = (unsigned int)((rows + 3u) / 4u);
    dequant_q6_k_gemv_warp_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        d_blocks, d_x, d_out, rows, cols
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_gemv_f16_dev(
    const uint16_t *d_w,
    const float *d_x,
    float *d_out,
    size_t rows,
    size_t cols,
    void *stream
) {
    if (!d_w || !d_x || !d_out || rows == 0 || cols == 0) return 1;
    unsigned int grid = (unsigned int)((rows + 3u) / 4u);
    gemv_f16_warp_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(d_w, d_x, d_out, rows, cols);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_gemv_bf16_dev(
    const uint16_t *d_w,
    const float *d_x,
    float *d_out,
    size_t rows,
    size_t cols,
    void *stream
) {
    if (!d_w || !d_x || !d_out || rows == 0 || cols == 0) return 1;
    unsigned int grid = (unsigned int)((rows + 3u) / 4u);
    gemv_bf16_warp_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(d_w, d_x, d_out, rows, cols);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_dequant_q4_0_gemv_dev(
    const uint8_t *d_blocks,
    const float *d_x,
    float *d_out,
    size_t rows,
    size_t cols,
    void *stream
) {
    if (!d_blocks || !d_x || !d_out || rows == 0 || cols == 0 || (cols % 32u) != 0) return 1;
    unsigned int grid = (unsigned int)((rows + 3u) / 4u);
    dequant_q4_0_gemv_warp_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        d_blocks, d_x, d_out, rows, cols
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_dequant_q8_0_gemv_dev(
    const uint8_t *d_blocks,
    const float *d_x,
    float *d_out,
    size_t rows,
    size_t cols,
    void *stream
) {
    if (!d_blocks || !d_x || !d_out || rows == 0 || cols == 0 || (cols % 32u) != 0) return 1;
    unsigned int grid = (unsigned int)((rows + 3u) / 4u);
    dequant_q8_0_gemv_warp_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        d_blocks, d_x, d_out, rows, cols
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_dequant_q5_k_gemv_dev(
    const uint8_t *d_blocks,
    const float *d_x,
    float *d_out,
    size_t rows,
    size_t cols,
    void *stream
) {
    if (!d_blocks || !d_x || !d_out || rows == 0 || cols == 0 || (cols % 256u) != 0) return 1;
    unsigned int grid = (unsigned int)((rows + 3u) / 4u);
    dequant_q5_k_gemv_warp_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        d_blocks, d_x, d_out, rows, cols
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_dequant_iq4_nl_gemv_dev(
    const uint8_t *d_blocks,
    const float *d_x,
    float *d_out,
    size_t rows,
    size_t cols,
    void *stream
) {
    if (!d_blocks || !d_x || !d_out || rows == 0 || cols == 0 || (cols % 32u) != 0) return 1;
    unsigned int grid = (unsigned int)((rows + 3u) / 4u);
    dequant_iq4_nl_gemv_warp_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        d_blocks, d_x, d_out, rows, cols
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_dequant_iq3_s_gemv_dev(
    const uint8_t *d_blocks,
    const float *d_x,
    float *d_out,
    size_t rows,
    size_t cols,
    void *stream
) {
    if (!d_blocks || !d_x || !d_out || rows == 0 || cols == 0 || (cols % 256u) != 0) return 1;
    unsigned int grid = (unsigned int)((rows + 3u) / 4u);
    dequant_iq3_s_gemv_warp_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        d_blocks, d_x, d_out, rows, cols
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_dequant_iq4_xs_gemv_dev(
    const uint8_t *d_blocks,
    const float *d_x,
    float *d_out,
    size_t rows,
    size_t cols,
    void *stream
) {
    if (!d_blocks || !d_x || !d_out || rows == 0 || cols == 0 || (cols % 256u) != 0) return 1;
    unsigned int grid = (unsigned int)((rows + 3u) / 4u);
    dequant_iq4_xs_gemv_warp_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        d_blocks, d_x, d_out, rows, cols
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_gqa_attention_f32_dev(
    const float *d_q,
    const float *d_k_cache,
    const float *d_v_cache,
    float *d_out,
    size_t n_q_heads,
    size_t n_kv_heads,
    size_t seq_len,
    size_t head_dim,
    void *stream
) {
    if (!d_q || !d_k_cache || !d_v_cache || !d_out || n_q_heads == 0 || n_kv_heads == 0
        || seq_len == 0 || head_dim == 0 || head_dim > 512u || (n_q_heads % n_kv_heads) != 0) {
        return 1;
    }
    gqa_attention_f32_kernel<<<(unsigned int)n_q_heads, 128, 0, (cudaStream_t)stream>>>(
        d_q, d_k_cache, d_v_cache, d_out, n_q_heads, n_kv_heads, seq_len, head_dim
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

int32_t moelith_cuda_argmax_f32_dev(
    const float *d_logits,
    uint32_t *d_out_idx,
    size_t n,
    void *stream
) {
    if (!d_logits || !d_out_idx || n == 0) return 1;
    argmax_f32_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(d_logits, d_out_idx, n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

} // extern "C"
