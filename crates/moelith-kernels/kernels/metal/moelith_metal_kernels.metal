// Moelith Apple Silicon Metal Shading Language (MSL) Micro-Kernels (RFC-0005 & RFC-0006)
// Executed on unified-memory WarmExpertBank peers (M1/M2/M3/M4) behind lookahead routing.

#include <metal_stdlib>
using namespace metal;

kernel void moelith_metal_rms_norm_f32(
    device const float *x      [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device float *out          [[buffer(2)]],
    constant float &eps        [[buffer(3)]],
    constant uint &n           [[buffer(4)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    threadgroup float shared_sum[256];
    float local = 0.0f;
    for (uint i = tid; i < n; i += tg_size) {
        float v = x[i];
        local += v * v;
    }
    shared_sum[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_rms = rsqrt(shared_sum[0] / float(n) + eps);
    for (uint i = tid; i < n; i += tg_size) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

kernel void moelith_metal_silu_mul_f32(
    device const float *gate [[buffer(0)]],
    device const float *up   [[buffer(1)]],
    device float *out        [[buffer(2)]],
    constant uint &n         [[buffer(3)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (gid < n) {
        float g = gate[gid];
        float sig = 1.0f / (1.0f + exp(-g));
        out[gid] = g * sig * up[gid];
    }
}

// RFC-0005 Fused BS2+2 GEMV on Apple Silicon unified memory (exact parity with C11 & CUDA).
kernel void moelith_metal_bs2_fused_gemv(
    device const uchar *base_blocks  [[buffer(0)]],
    device const uchar *delta_blocks [[buffer(1)]],
    device const float *x            [[buffer(2)]],
    device float *out                [[buffer(3)]],
    constant uint &rows              [[buffer(4)]],
    constant uint &cols              [[buffer(5)]],
    uint r                           [[thread_position_in_grid]]
) {
    if (r >= rows) {
        return;
    }
    uint bpr = cols / 32u;
    device const uchar *base_row  = base_blocks  + r * (bpr * 10u);
    device const uchar *delta_row = delta_blocks + r * (bpr * 8u);

    float acc = 0.0f;
    for (uint b = 0; b < bpr; ++b) {
        device const uchar *bblk = base_row  + b * 10u;
        device const uchar *dblk = delta_row + b * 8u;
        half sh = as_type<half>(ushort(bblk[0]) | (ushort(bblk[1]) << 8));
        float scale = float(sh);
        device const uchar *bq = bblk + 2u;
        device const float *xb = x + b * 32u;

        float bdot = 0.0f;
        for (uint j = 0; j < 8u; ++j) {
            uchar bb = bq[j];
            uchar db = dblk[j];
            for (uint sub = 0; sub < 4u; ++sub) {
                int c_base  = int((bb >> (2u * sub)) & 3u);
                int c_delta = int((db >> (2u * sub)) & 3u);
                float w = float(c_base * 4 + c_delta) - 7.5f;
                bdot += w * xb[j * 4u + sub];
            }
        }
        acc += scale * bdot;
    }
    out[r] = acc;
}
