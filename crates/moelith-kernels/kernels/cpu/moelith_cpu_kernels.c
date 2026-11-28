#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "../iq3s_grid.h"

static const uint32_t K_IQ3S_GRID[512] = {
    MOELITH_IQ3S_GRID_INIT
};

const uint32_t *moelith_iq3s_grid_ptr(void) {
    return K_IQ3S_GRID;
}

/* IEEE-754 binary16 -> binary32 conversion (bit-exact, no libm dependency). */
static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }

    float out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

int32_t moelith_cpu_rms_norm_f32(
    const float *x,
    const float *weight,
    float eps,
    float *out,
    size_t n
) {
    if (!x || !weight || !out || n == 0) {
        return 1;
    }
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double v = (double)x[i];
        sum_sq += v * v;
    }
    double inv_rms = 1.0 / sqrt(sum_sq / (double)n + (double)eps);
    for (size_t i = 0; i < n; ++i) {
        out[i] = (float)((double)x[i] * inv_rms * (double)weight[i]);
    }
    return 0;
}

int32_t moelith_cpu_silu_mul_f32(
    const float *gate,
    const float *up,
    float *out,
    size_t n
) {
    if (!gate || !up || !out || n == 0) {
        return 1;
    }
    for (size_t i = 0; i < n; ++i) {
        double g = (double)gate[i];
        double sig = 1.0 / (1.0 + exp(-g));
        out[i] = (float)(g * sig * (double)up[i]);
    }
    return 0;
}

/* NeoX half-split rotary positional embedding (in-place on heads x head_dim). */
int32_t moelith_cpu_rope_f32(
    float *vec,
    size_t n_heads,
    size_t head_dim,
    uint32_t pos,
    float freq_base
) {
    if (!vec || n_heads == 0 || head_dim == 0 || (head_dim % 2u) != 0 || freq_base <= 0.0f) {
        return 1;
    }
    size_t half = head_dim / 2u;
    for (size_t h = 0; h < n_heads; ++h) {
        float *head = vec + h * head_dim;
        for (size_t i = 0; i < half; ++i) {
            double freq = pow((double)freq_base, -2.0 * (double)i / (double)head_dim);
            double angle = (double)pos * freq;
            double c = cos(angle);
            double s = sin(angle);
            double x0 = (double)head[i];
            double x1 = (double)head[i + half];
            head[i]        = (float)(x0 * c - x1 * s);
            head[i + half] = (float)(x0 * s + x1 * c);
        }
    }
    return 0;
}

int32_t moelith_cpu_gemv_f32(
    const float *weights,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    if (!weights || !x || !out || rows == 0 || cols == 0) {
        return 1;
    }
    for (size_t r = 0; r < rows; ++r) {
        const float *row = weights + r * cols;
        double acc = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            acc += (double)row[c] * (double)x[c];
        }
        out[r] = (float)acc;
    }
    return 0;
}

/* Exact GGML Q8_0 block (34 bytes per 32 elements: fp16 scale d + 32 x int8 qs). */
int32_t moelith_cpu_dequant_q8_0_gemv(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    if (!blocks || !x || !out || rows == 0 || cols == 0 || (cols % 32u) != 0) {
        return 1;
    }
    size_t blocks_per_row = cols / 32u;
    size_t row_stride = blocks_per_row * 34u;

    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *row_ptr = blocks + r * row_stride;
        double acc = 0.0;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const uint8_t *blk = row_ptr + b * 34u;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            double d = (double)fp16_to_f32(d_bits);
            const int8_t *qs = (const int8_t *)(blk + 2u);
            const float *xb = x + b * 32u;
            double block_dot = 0.0;
            for (size_t i = 0; i < 32u; ++i) {
                block_dot += (double)qs[i] * (double)xb[i];
            }
            acc += d * block_dot;
        }
        out[r] = (float)acc;
    }
    return 0;
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/* Exact GGML Q4_K super-block (144 bytes per 256 elements: d, dmin, scales[12], qs[128]). */
int32_t moelith_cpu_dequant_q4_k_gemv(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    if (!blocks || !x || !out || rows == 0 || cols == 0 || (cols % 256u) != 0) {
        return 1;
    }
    size_t blocks_per_row = cols / 256u;
    size_t row_stride = blocks_per_row * 144u;

    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *row_ptr = blocks + r * row_stride;
        double acc = 0.0;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const uint8_t *blk = row_ptr + b * 144u;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            uint16_t dmin_bits = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
            double d = (double)fp16_to_f32(d_bits);
            double dmin = (double)fp16_to_f32(dmin_bits);
            const uint8_t *scales = blk + 4u;
            const uint8_t *qs = blk + 16u;
            const float *xb = x + b * 256u;

            int is = 0;
            size_t x_off = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(is, scales, &sc1, &m1);
                get_scale_min_k4(is + 1, scales, &sc2, &m2);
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
    return 0;
}

/* Single-token Grouped-Query Attention (GQA) decode over FP32 KV cache. */
int32_t moelith_cpu_gqa_attention_f32(
    const float *q,
    const float *k_cache,
    const float *v_cache,
    float *out,
    size_t n_q_heads,
    size_t n_kv_heads,
    size_t seq_len,
    size_t head_dim
) {
    if (!q || !k_cache || !v_cache || !out || n_q_heads == 0 || n_kv_heads == 0
        || seq_len == 0 || head_dim == 0 || (n_q_heads % n_kv_heads) != 0) {
        return 1;
    }
    size_t group_size = n_q_heads / n_kv_heads;
    double scale = 1.0 / sqrt((double)head_dim);

    for (size_t qh = 0; qh < n_q_heads; ++qh) {
        size_t kvh = qh / group_size;
        const float *q_head = q + qh * head_dim;
        float *o_head = out + qh * head_dim;

        double max_score = -1e300;
        for (size_t t = 0; t < seq_len; ++t) {
            const float *k_vec = k_cache + (t * n_kv_heads + kvh) * head_dim;
            double dot = 0.0;
            for (size_t d = 0; d < head_dim; ++d) {
                dot += (double)q_head[d] * (double)k_vec[d];
            }
            double sc = dot * scale;
            if (sc > max_score) {
                max_score = sc;
            }
        }

        for (size_t d = 0; d < head_dim; ++d) {
            o_head[d] = 0.0f;
        }
        double denom = 0.0;
        for (size_t t = 0; t < seq_len; ++t) {
            const float *k_vec = k_cache + (t * n_kv_heads + kvh) * head_dim;
            const float *v_vec = v_cache + (t * n_kv_heads + kvh) * head_dim;
            double dot = 0.0;
            for (size_t d = 0; d < head_dim; ++d) {
                dot += (double)q_head[d] * (double)k_vec[d];
            }
            double w = exp(dot * scale - max_score);
            denom += w;
            for (size_t d = 0; d < head_dim; ++d) {
                o_head[d] += (float)(w * (double)v_vec[d]);
            }
        }
        double inv_denom = 1.0 / denom;
        for (size_t d = 0; d < head_dim; ++d) {
            o_head[d] = (float)((double)o_head[d] * inv_denom);
        }
    }
    return 0;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

int32_t moelith_cpu_gemv_f16(
    const uint16_t *weights,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    if (!weights || !x || !out || rows == 0 || cols == 0) {
        return 1;
    }
    for (size_t r = 0; r < rows; ++r) {
        const uint16_t *row = weights + r * cols;
        double acc = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            acc += (double)fp16_to_f32(row[c]) * (double)x[c];
        }
        out[r] = (float)acc;
    }
    return 0;
}

int32_t moelith_cpu_gemv_bf16(
    const uint16_t *weights,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    if (!weights || !x || !out || rows == 0 || cols == 0) {
        return 1;
    }
    for (size_t r = 0; r < rows; ++r) {
        const uint16_t *row = weights + r * cols;
        double acc = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            acc += (double)bf16_to_f32(row[c]) * (double)x[c];
        }
        out[r] = (float)acc;
    }
    return 0;
}

/* Exact GGML Q4_0 block (18 bytes per 32 elements: fp16 d + 16 packed nibbles). */
int32_t moelith_cpu_dequant_q4_0_gemv(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    if (!blocks || !x || !out || rows == 0 || cols == 0 || (cols % 32u) != 0) {
        return 1;
    }
    size_t bpr = cols / 32u;
    size_t row_stride = bpr * 18u;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *row_ptr = blocks + r * row_stride;
        double acc = 0.0;
        for (size_t b = 0; b < bpr; ++b) {
            const uint8_t *blk = row_ptr + b * 18u;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            double d = (double)fp16_to_f32(d_bits);
            const uint8_t *qs = blk + 2u;
            const float *xb = x + b * 32u;
            double block_dot = 0.0;
            for (size_t j = 0; j < 16u; ++j) {
                int v0 = (int)(qs[j] & 0x0Fu) - 8;
                int v1 = (int)(qs[j] >> 4) - 8;
                block_dot += (double)v0 * (double)xb[j] + (double)v1 * (double)xb[j + 16u];
            }
            acc += d * block_dot;
        }
        out[r] = (float)acc;
    }
    return 0;
}

/* Exact GGML Q6_K super-block (210 bytes per 256 elements: ql[128], qh[64], scales[16], fp16 d). */
int32_t moelith_cpu_dequant_q6_k_gemv(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    if (!blocks || !x || !out || rows == 0 || cols == 0 || (cols % 256u) != 0) {
        return 1;
    }
    size_t bpr = cols / 256u;
    size_t row_stride = bpr * 210u;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *row_ptr = blocks + r * row_stride;
        double acc = 0.0;
        for (size_t b = 0; b < bpr; ++b) {
            const uint8_t *blk = row_ptr + b * 210u;
            const uint8_t *ql = blk;
            const uint8_t *qh = blk + 128u;
            const int8_t *sc = (const int8_t *)(blk + 192u);
            uint16_t d_bits = (uint16_t)blk[208] | ((uint16_t)blk[209] << 8);
            double d = (double)fp16_to_f32(d_bits);
            const float *xb = x + b * 256u;

            for (size_t n = 0; n < 256u; n += 128u) {
                const uint8_t *ql_n = ql + (n / 2u);
                const uint8_t *qh_n = qh + (n / 4u);
                const int8_t *sc_n = sc + (n / 16u);
                const float *xn = xb + n;
                for (size_t l = 0; l < 32u; ++l) {
                    size_t is = l / 16u;
                    int q1 = (int)((ql_n[l] & 0x0Fu) | (((qh_n[l] >> 0) & 3u) << 4)) - 32;
                    int q2 = (int)((ql_n[l + 32u] & 0x0Fu) | (((qh_n[l] >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((ql_n[l] >> 4) | (((qh_n[l] >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((ql_n[l + 32u] >> 4) | (((qh_n[l] >> 6) & 3u) << 4)) - 32;
                    acc += d * (double)sc_n[is + 0] * (double)q1 * (double)xn[l + 0];
                    acc += d * (double)sc_n[is + 2] * (double)q2 * (double)xn[l + 32u];
                    acc += d * (double)sc_n[is + 4] * (double)q3 * (double)xn[l + 64u];
                    acc += d * (double)sc_n[is + 6] * (double)q4 * (double)xn[l + 96u];
                }
            }
        }
        out[r] = (float)acc;
    }
    return 0;
}

/* Exact GGML Q5_K super-block (176 bytes per 256 elements: d, dmin, scales[12], qh[32], qs[128]). */
int32_t moelith_cpu_dequant_q5_k_gemv(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    if (!blocks || !x || !out || rows == 0 || cols == 0 || (cols % 256u) != 0) {
        return 1;
    }
    size_t bpr = cols / 256u;
    size_t row_stride = bpr * 176u;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *row_ptr = blocks + r * row_stride;
        double acc = 0.0;
        for (size_t b = 0; b < bpr; ++b) {
            const uint8_t *blk = row_ptr + b * 176u;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            uint16_t dmin_bits = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
            double d = (double)fp16_to_f32(d_bits);
            double dmin = (double)fp16_to_f32(dmin_bits);
            const uint8_t *scales = blk + 4u;
            const uint8_t *qh = blk + 16u;
            const uint8_t *qs = blk + 48u;
            const float *xb = x + b * 256u;

            int is = 0;
            uint8_t u1 = 1u;
            uint8_t u2 = 2u;
            size_t x_off = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(is, scales, &sc1, &m1);
                get_scale_min_k4(is + 1, scales, &sc2, &m2);
                double d1 = d * (double)sc1;
                double min1 = dmin * (double)m1;
                double d2 = d * (double)sc2;
                double min2 = dmin * (double)m2;
                const uint8_t *ql = qs + (j / 2);

                for (size_t l = 0; l < 32u; ++l) {
                    int v0 = (int)(ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                    int v1 = (int)(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                    acc += (d1 * (double)v0 - min1) * (double)xb[x_off + l];
                    acc += (d2 * (double)v1 - min2) * (double)xb[x_off + 32u + l];
                }
                x_off += 64u;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        out[r] = (float)acc;
    }
    return 0;
}

static const int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

/* Exact GGML IQ4_NL block (18 bytes per 32 elements: fp16 d + qs[16]). */
int32_t moelith_cpu_dequant_iq4_nl_gemv(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    if (!blocks || !x || !out || rows == 0 || cols == 0 || (cols % 32u) != 0) {
        return 1;
    }
    size_t bpr = cols / 32u;
    size_t row_stride = bpr * 18u;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *row_ptr = blocks + r * row_stride;
        double acc = 0.0;
        for (size_t b = 0; b < bpr; ++b) {
            const uint8_t *blk = row_ptr + b * 18u;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            double d = (double)fp16_to_f32(d_bits);
            const uint8_t *qs = blk + 2u;
            const float *xb = x + b * 32u;
            double block_dot = 0.0;
            for (size_t j = 0; j < 16u; ++j) {
                block_dot += (double)KVALUES_IQ4NL[qs[j] & 0x0Fu] * (double)xb[j];
                block_dot += (double)KVALUES_IQ4NL[qs[j] >> 4] * (double)xb[j + 16u];
            }
            acc += d * block_dot;
        }
        out[r] = (float)acc;
    }
    return 0;
}

/* Exact GGML IQ4_XS super-block (136 bytes per 256 elements: fp16 d, u16 scales_h, u8 scales_l[4], qs[128]). */
int32_t moelith_cpu_dequant_iq4_xs_gemv(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    if (!blocks || !x || !out || rows == 0 || cols == 0 || (cols % 256u) != 0) {
        return 1;
    }
    size_t bpr = cols / 256u;
    size_t row_stride = bpr * 136u;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *row_ptr = blocks + r * row_stride;
        double acc = 0.0;
        for (size_t b = 0; b < bpr; ++b) {
            const uint8_t *blk = row_ptr + b * 136u;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            uint16_t scales_h = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
            const uint8_t *scales_l = blk + 4u;
            const uint8_t *qs = blk + 8u;
            double d = (double)fp16_to_f32(d_bits);
            const float *xb = x + b * 256u;

            for (size_t ib = 0; ib < 8u; ++ib) {
                int ls = (int)(((scales_l[ib / 2u] >> (4u * (ib % 2u))) & 0x0Fu)
                             | (((scales_h >> (2u * ib)) & 3u) << 4));
                double dl = d * (double)(ls - 32);
                const uint8_t *q = qs + ib * 16u;
                const float *xib = xb + ib * 32u;
                double sub_dot = 0.0;
                for (size_t j = 0; j < 16u; ++j) {
                    sub_dot += (double)KVALUES_IQ4NL[q[j] & 0x0Fu] * (double)xib[j];
                    sub_dot += (double)KVALUES_IQ4NL[q[j] >> 4] * (double)xib[j + 16u];
                }
                acc += dl * sub_dot;
            }
        }
        out[r] = (float)acc;
    }
    return 0;
}

/* Exact GGML IQ3_S super-block (110 bytes per 256 elements: fp16 d, qs[64], qh[8], signs[32], scales[4]). */
int32_t moelith_cpu_dequant_iq3_s_gemv(
    const uint8_t *blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    if (!blocks || !x || !out || rows == 0 || cols == 0 || (cols % 256u) != 0) {
        return 1;
    }
    size_t bpr = cols / 256u;
    size_t row_stride = bpr * 110u;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *row_ptr = blocks + r * row_stride;
        double acc = 0.0;
        for (size_t b = 0; b < bpr; ++b) {
            const uint8_t *blk = row_ptr + b * 110u;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            double d = (double)fp16_to_f32(d_bits);
            const uint8_t *qs = blk + 2u;
            const uint8_t *qh = blk + 66u;
            const uint8_t *signs = blk + 74u;
            const uint8_t *scales = blk + 106u;
            const float *xb = x + b * 256u;

            for (size_t ib32 = 0; ib32 < 8u; ++ib32) {
                uint32_t sc = (uint32_t)((scales[ib32 / 2u] >> (4u * (ib32 % 2u))) & 0x0Fu);
                double dl = d * (double)(1u + 2u * sc);
                uint8_t qh_b = qh[ib32];
                for (size_t l = 0; l < 4u; ++l) {
                    uint32_t idx1 = (uint32_t)qs[8u * ib32 + 2u * l]
                                  | (((uint32_t)(qh_b >> (2u * l)) & 1u) << 8);
                    uint32_t idx2 = (uint32_t)qs[8u * ib32 + 2u * l + 1u]
                                  | (((uint32_t)(qh_b >> (2u * l + 1u)) & 1u) << 8);
                    uint32_t g1 = K_IQ3S_GRID[idx1];
                    uint32_t g2 = K_IQ3S_GRID[idx2];
                    uint8_t sb = signs[4u * ib32 + l];
                    const float *x8 = xb + 32u * ib32 + 8u * l;
                    for (size_t j = 0; j < 4u; ++j) {
                        double b1 = (double)((g1 >> (8u * j)) & 0xFFu);
                        double b2 = (double)((g2 >> (8u * j)) & 0xFFu);
                        double s1 = (sb & (1u << j)) ? -dl : dl;
                        double s2 = (sb & (1u << (j + 4u))) ? -dl : dl;
                        acc += (s1 * b1) * (double)x8[j];
                        acc += (s2 * b2) * (double)x8[j + 4u];
                    }
                }
            }
        }
        out[r] = (float)acc;
    }
    return 0;
}

/* Batched FP32 GEMM: out[k, r] = dot(weights[r, :], x[k, :]) for k in 0..batch_k. */
int32_t moelith_cpu_gemm_f32(
    const float *weights,
    const float *x,
    float *out,
    size_t rows,
    size_t cols,
    size_t batch_k
) {
    if (!weights || !x || !out || rows == 0 || cols == 0 || batch_k == 0) {
        return 1;
    }
    for (size_t r = 0; r < rows; ++r) {
        const float *w_row = weights + r * cols;
        for (size_t k = 0; k < batch_k; ++k) {
            const float *xk = x + k * cols;
            double acc = 0.0;
            for (size_t c = 0; c < cols; ++c) {
                acc += (double)w_row[c] * (double)xk[c];
            }
            out[k * rows + r] = (float)acc;
        }
    }
    return 0;
}

/* Batched Q4_K dequantize-once GEMM: amortizes Q4_K weight dequantization over `batch_k` tokens. */
int32_t moelith_cpu_dequant_q4_k_gemm(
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
    size_t bpr = cols / 256u;
    size_t row_stride = bpr * 144u;
    double stack_acc[64];
    double *row_acc = (batch_k <= 64u) ? stack_acc : (double *)malloc(batch_k * sizeof(double));
    if (!row_acc) {
        return 2;
    }
    double deq[256];
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *row_ptr = blocks + r * row_stride;
        for (size_t k = 0; k < batch_k; ++k) {
            row_acc[k] = 0.0;
        }
        for (size_t b = 0; b < bpr; ++b) {
            const uint8_t *blk = row_ptr + b * 144u;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            uint16_t dmin_bits = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
            double d = (double)fp16_to_f32(d_bits);
            double dmin = (double)fp16_to_f32(dmin_bits);
            const uint8_t *scales = blk + 4u;
            const uint8_t *qs = blk + 16u;

            int is = 0;
            size_t off = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(is, scales, &sc1, &m1);
                get_scale_min_k4(is + 1, scales, &sc2, &m2);
                double d1 = d * (double)sc1;
                double min1 = dmin * (double)m1;
                double d2 = d * (double)sc2;
                double min2 = dmin * (double)m2;
                const uint8_t *q = qs + (j / 2);
                for (size_t l = 0; l < 32u; ++l) {
                    deq[off + l] = d1 * (double)(q[l] & 0x0Fu) - min1;
                    deq[off + 32u + l] = d2 * (double)(q[l] >> 4) - min2;
                }
                off += 64u;
                is += 2;
            }

            size_t col_base = b * 256u;
            for (size_t k = 0; k < batch_k; ++k) {
                const float *xk = x + k * cols + col_base;
                double acc = row_acc[k];
                for (size_t i = 0; i < 256u; ++i) {
                    acc += deq[i] * (double)xk[i];
                }
                row_acc[k] = acc;
            }
        }
        for (size_t k = 0; k < batch_k; ++k) {
            out[k * rows + r] = (float)row_acc[k];
        }
    }
    if (batch_k > 64u) {
        free(row_acc);
    }
    return 0;
}

/* RFC-0005 BS2_BASE-only GEMV (10 bytes per 32 elements: fp16 scale + 8B packed 2-bit MSB codes). */
int32_t moelith_cpu_bs2_base_gemv(
    const uint8_t *base_blocks,
    const float *x,
    float *out,
    size_t rows,
    size_t cols
) {
    if (!base_blocks || !x || !out || rows == 0 || cols == 0 || (cols % 32u) != 0) {
        return 1;
    }
    size_t bpr = cols / 32u;
    size_t row_stride = bpr * 10u;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *row_ptr = base_blocks + r * row_stride;
        double acc = 0.0;
        for (size_t b = 0; b < bpr; ++b) {
            const uint8_t *blk = row_ptr + b * 10u;
            uint16_t s_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            double scale = (double)fp16_to_f32(s_bits);
            const uint8_t *bq = blk + 2u;
            const float *xb = x + b * 32u;
            double bdot = 0.0;
            for (size_t j = 0; j < 8u; ++j) {
                uint8_t byte = bq[j];
                for (size_t sub = 0; sub < 4u; ++sub) {
                    int c_base = (int)((byte >> (2u * sub)) & 3u);
                    double w = 4.0 * (double)c_base - 6.0;
                    bdot += w * (double)xb[j * 4u + sub];
                }
            }
            acc += scale * bdot;
        }
        out[r] = (float)acc;
    }
    return 0;
}

/* RFC-0005 Fused BS2+2 GEMV: exact 4-bit reconstruction from BS2_BASE (10B) + BS2_DELTA (8B). */
int32_t moelith_cpu_bs2_fused_gemv(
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
    size_t base_stride = bpr * 10u;
    size_t delta_stride = bpr * 8u;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *base_row = base_blocks + r * base_stride;
        const uint8_t *delta_row = delta_blocks + r * delta_stride;
        double acc = 0.0;
        for (size_t b = 0; b < bpr; ++b) {
            const uint8_t *bblk = base_row + b * 10u;
            const uint8_t *dblk = delta_row + b * 8u;
            uint16_t s_bits = (uint16_t)bblk[0] | ((uint16_t)bblk[1] << 8);
            double scale = (double)fp16_to_f32(s_bits);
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
    return 0;
}
