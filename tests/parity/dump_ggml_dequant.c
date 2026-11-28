/*
 * Moelith Ground-Truth GGML Dequantization Oracle (v0.6.1).
 *
 * Links directly against the pinned system libggml-base.so (llama.cpp commit
 * b1b770d90d, build 12359) and calls ggml_get_type_traits(type)->to_float()
 * to produce ground-truth dequantized floats for all 11 audited GGML types:
 *   F32(0), F16(1), Q4_0(2), Q8_0(8), Q4_K(12), Q5_K(13), Q6_K(14),
 *   IQ4_NL(20), IQ3_S(21), IQ4_XS(23), BF16(30).
 *
 * Modes:
 *   dump_ggml_dequant --extract-iq3s-grid
 *     Probes ggml_get_type_traits(GGML_TYPE_IQ3_S)->to_float to extract the
 *     exact 512-entry iq3s_grid[] table from libggml-base.so.
 *
 *   dump_ggml_dequant --gen-golden <output.bin>
 *     Generates valid finite-scale blocks (plus explicit zero-scale and
 *     extreme-scale edge-case blocks) for all 11 types, runs libggml's
 *     to_float(), and writes an MLTGLD01 binary fixture for CI tests.
 */

#include <ggml.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;

static uint32_t xorshift32(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return (uint32_t)(x >> 32);
}

static uint8_t rand_u8(void) {
    return (uint8_t)(xorshift32() & 0xFFu);
}

/* Converts a finite float in [-65504, 65504] to IEEE-754 binary16 bits. */
static uint16_t f32_to_fp16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        return (uint16_t)sign;
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static uint16_t rand_finite_fp16(int kind) {
    if (kind == 0) {
        /* Zero scale edge case */
        return 0x0000u;
    }
    if (kind == 1) {
        /* Extreme finite scale edge case (large positive or negative, safe from f32 overflow) */
        return (xorshift32() & 1u) ? f32_to_fp16(256.0f) : f32_to_fp16(-256.0f);
    }
    /* Typical finite scale in [-2.0, -0.02] U [0.02, 2.0] */
    float mag = 0.02f + ((float)(xorshift32() & 0xFFFFu) / 65535.0f) * 1.98f;
    if (xorshift32() & 1u) mag = -mag;
    return f32_to_fp16(mag);
}

static void write_u16_le(uint8_t *dst, uint16_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)(v >> 8);
}

static void write_u32_le(FILE *f, uint32_t v) {
    uint8_t b[4] = {
        (uint8_t)(v & 0xFFu),
        (uint8_t)((v >> 8) & 0xFFu),
        (uint8_t)((v >> 16) & 0xFFu),
        (uint8_t)((v >> 24) & 0xFFu),
    };
    fwrite(b, 1, 4, f);
}

/*
 * Populates a single valid block for `ggml_type` with finite scales.
 * `edge_kind`: 0 = zero scale, 1 = extreme finite scale, >=2 = normal finite scale.
 */
static void fill_valid_block(enum ggml_type t, uint8_t *blk, size_t block_bytes, int edge_kind) {
    for (size_t i = 0; i < block_bytes; ++i) {
        blk[i] = rand_u8();
    }
    switch (t) {
        case GGML_TYPE_F32: {
            float v = (edge_kind == 0) ? 0.0f
                    : (edge_kind == 1) ? -512.25f
                    : (((float)(int32_t)(xorshift32() % 2001u) - 1000.0f) * 0.01f);
            memcpy(blk, &v, 4);
            break;
        }
        case GGML_TYPE_F16: {
            write_u16_le(blk, rand_finite_fp16(edge_kind));
            break;
        }
        case GGML_TYPE_BF16: {
            float v = (edge_kind == 0) ? 0.0f
                    : (edge_kind == 1) ? 512.0f
                    : (((float)(int32_t)(xorshift32() % 2001u) - 1000.0f) * 0.01f);
            uint32_t bits;
            memcpy(&bits, &v, 4);
            write_u16_le(blk, (uint16_t)(bits >> 16));
            break;
        }
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL: {
            /* fp16 scale at offset 0 */
            write_u16_le(blk, rand_finite_fp16(edge_kind));
            break;
        }
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K: {
            /* fp16 d at offset 0, fp16 dmin at offset 2 */
            write_u16_le(blk, rand_finite_fp16(edge_kind));
            write_u16_le(blk + 2, rand_finite_fp16(edge_kind));
            break;
        }
        case GGML_TYPE_Q6_K: {
            /* fp16 d at offset 208 */
            write_u16_le(blk + 208, rand_finite_fp16(edge_kind));
            break;
        }
        case GGML_TYPE_IQ3_S: {
            /* fp16 d at offset 0 */
            write_u16_le(blk, rand_finite_fp16(edge_kind));
            break;
        }
        case GGML_TYPE_IQ4_XS: {
            /* fp16 d at offset 0 */
            write_u16_le(blk, rand_finite_fp16(edge_kind));
            break;
        }
        default:
            break;
    }
}

static int extract_iq3s_grid(void) {
    const struct ggml_type_traits *tr = ggml_get_type_traits(GGML_TYPE_IQ3_S);
    if (!tr || !tr->to_float || tr->blck_size != 256 || tr->type_size != 110) {
        fprintf(stderr, "ERROR: unexpected GGML_TYPE_IQ3_S traits\n");
        return 1;
    }

    uint32_t grid[512];
    uint8_t blk[110];
    float out[256];

    for (uint32_t chunk = 0; chunk < 8; ++chunk) {
        memset(blk, 0, sizeof(blk));
        /* d = 1.0 (0x3c00), signs = 0 (positive), scales = 0 (dl = d*(1+2*0) = 1.0) */
        write_u16_le(blk, 0x3C00u);
        uint8_t *qs = blk + 2;
        uint8_t *qh = blk + 66;

        /*
         * In GGML block_iq3_s:
         * 8 sub-blocks of 32 elements (each has 8 groups of 4 elements).
         * For ib32 in 0..8, l in 0..4:
         *   group 2*l   uses qs[8*ib32 + 2*l]   and qh[ib32] bit (2*l)
         *   group 2*l+1 uses qs[8*ib32 + 2*l+1] and qh[ib32] bit (2*l+1)
         */
        for (uint32_t g = 0; g < 64; ++g) {
            uint32_t idx = chunk * 64u + g;
            qs[g] = (uint8_t)(idx & 0xFFu);
            if (idx & 0x100u) {
                qh[g / 8u] |= (uint8_t)(1u << (g % 8u));
            }
        }

        tr->to_float(blk, out, 256);

        for (uint32_t g = 0; g < 64; ++g) {
            uint32_t idx = chunk * 64u + g;
            uint32_t packed = 0;
            for (uint32_t k = 0; k < 4; ++k) {
                float v = out[g * 4u + k];
                int iv = (int)lrintf(v);
                if (fabsf(v - (float)iv) > 1e-5f || iv < 0 || iv > 255) {
                    fprintf(stderr, "ERROR: non-byte grid entry at idx=%u k=%u: %f\n", idx, k, v);
                    return 2;
                }
                packed |= ((uint32_t)(uint8_t)iv) << (8u * k);
            }
            grid[idx] = packed;
        }
    }

    printf("/* Extracted from pinned libggml-base.so (llama.cpp b1b770d90d, build 12359, MIT) */\n");
    printf("static const uint32_t k_iq3s_grid[512] = {\n");
    for (int i = 0; i < 512; i += 8) {
        printf("   ");
        for (int j = 0; j < 8; ++j) {
            printf(" 0x%08Xu,", grid[i + j]);
        }
        printf("\n");
    }
    printf("};\n");
    return 0;
}

static int gen_golden(const char *out_path) {
    const enum ggml_type types[] = {
        GGML_TYPE_F32,
        GGML_TYPE_F16,
        GGML_TYPE_Q4_0,
        GGML_TYPE_Q8_0,
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q5_K,
        GGML_TYPE_Q6_K,
        GGML_TYPE_IQ4_NL,
        GGML_TYPE_IQ3_S,
        GGML_TYPE_IQ4_XS,
        GGML_TYPE_BF16,
    };
    const uint32_t n_types = (uint32_t)(sizeof(types) / sizeof(types[0]));

    FILE *f = fopen(out_path, "wb");
    if (!f) {
        perror("fopen");
        return 1;
    }
    fwrite("MLTGLD01", 1, 8, f);
    write_u32_le(f, n_types);

    for (uint32_t ti = 0; ti < n_types; ++ti) {
        enum ggml_type t = types[ti];
        const struct ggml_type_traits *tr = ggml_get_type_traits(t);
        if (!tr) {
            fprintf(stderr, "ERROR: missing traits for ggml_type %d\n", (int)t);
            fclose(f);
            return 2;
        }
        /*
         * Emit 4 rows of 256 elements per type:
         *   Row 0: normal finite scales
         *   Row 1: normal finite scales
         *   Row 2: zero-scale edge case (all blocks scale = 0)
         *   Row 3: extreme finite-scale edge case
         */
        const uint32_t rows = 4;
        const uint32_t cols = 256;
        const uint32_t bpr = cols / (uint32_t)tr->blck_size;
        const uint32_t row_bytes = bpr * (uint32_t)tr->type_size;
        const uint32_t raw_bytes = rows * row_bytes;

        uint8_t *raw = (uint8_t *)malloc(raw_bytes);
        float *expected = (float *)malloc((size_t)rows * cols * sizeof(float));
        if (!raw || !expected) {
            fprintf(stderr, "OOM\n");
            free(raw);
            free(expected);
            fclose(f);
            return 3;
        }

        for (uint32_t r = 0; r < rows; ++r) {
            int edge_kind = (r == 2) ? 0 : (r == 3) ? 1 : 2;
            uint8_t *row_ptr = raw + (size_t)r * row_bytes;
            for (uint32_t b = 0; b < bpr; ++b) {
                fill_valid_block(t, row_ptr + (size_t)b * tr->type_size, tr->type_size, edge_kind);
            }
            if (t == GGML_TYPE_F32) {
                memcpy(expected + (size_t)r * cols, row_ptr, cols * sizeof(float));
            } else {
                if (!tr->to_float) {
                    fprintf(stderr, "ERROR: null to_float for ggml_type %d\n", (int)t);
                    free(raw);
                    free(expected);
                    fclose(f);
                    return 4;
                }
                tr->to_float(row_ptr, expected + (size_t)r * cols, (int64_t)cols);
            }
            /* Sanity-check zero NaN/Inf in generated ground truth */
            for (uint32_t c = 0; c < cols; ++c) {
                float v = expected[(size_t)r * cols + c];
                if (!isfinite(v)) {
                    fprintf(stderr, "ERROR: non-finite oracle output type=%d row=%u col=%u\n",
                            (int)t, r, c);
                    free(raw);
                    free(expected);
                    fclose(f);
                    return 5;
                }
            }
        }

        write_u32_le(f, (uint32_t)t);
        write_u32_le(f, rows);
        write_u32_le(f, cols);
        write_u32_le(f, raw_bytes);
        fwrite(raw, 1, raw_bytes, f);
        fwrite(expected, sizeof(float), (size_t)rows * cols, f);

        free(raw);
        free(expected);
    }

    fclose(f);
    printf("Wrote %u-type MLTGLD01 golden fixture to %s\n", n_types, out_path);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--extract-iq3s-grid") == 0) {
        return extract_iq3s_grid();
    }
    if (argc == 3 && strcmp(argv[1], "--gen-golden") == 0) {
        return gen_golden(argv[2]);
    }
    fprintf(stderr, "Usage: %s --extract-iq3s-grid | --gen-golden <out.bin>\n", argv[0]);
    return 1;
}
