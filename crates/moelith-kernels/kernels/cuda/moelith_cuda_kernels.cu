#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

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

} // extern "C"
