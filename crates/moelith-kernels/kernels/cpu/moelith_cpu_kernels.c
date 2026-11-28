#include <math.h>
#include <stddef.h>
#include <stdint.h>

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
