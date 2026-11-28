/*
 * Tiny reference logit dumper linking directly against system libllama.so.
 * Guarantees 100% identical llama.cpp commit between llama-tokenize and raw logits.
 *
 * Build: cc -O2 tests/parity/dump_llama_logits.c -lllama -o /tmp/moelith_dump_llama_logits
 * Usage: dump_llama_logits <model.gguf> <tok1,tok2,...> <out.bin> [n_gpu_layers]
 *
 * Output binary format (MLTLOG01, little-endian):
 *   [0..8]   "MLTLOG01"
 *   [8..12]  u32 n_pos
 *   [12..16] u32 vocab_size
 *   [16..16+4*n_pos] u32 token_ids[n_pos]
 *   [..]     f32 logits[n_pos][vocab_size]
 */

#include <llama.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int parse_tokens(const char *csv, llama_token **out_tokens, int32_t *out_n) {
    int32_t cap = 64;
    int32_t n = 0;
    llama_token *arr = (llama_token *)malloc((size_t)cap * sizeof(llama_token));
    if (!arr) return -1;

    const char *p = csv;
    while (*p != '\0') {
        char *end = NULL;
        long val = strtol(p, &end, 10);
        if (end == p) {
            if (*p == ',' || *p == ' ') {
                p++;
                continue;
            }
            free(arr);
            return -2;
        }
        if (n >= cap) {
            cap *= 2;
            llama_token *next = (llama_token *)realloc(arr, (size_t)cap * sizeof(llama_token));
            if (!next) {
                free(arr);
                return -1;
            }
            arr = next;
        }
        arr[n++] = (llama_token)val;
        p = end;
        if (*p == ',') p++;
    }
    *out_tokens = arr;
    *out_n = n;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <model.gguf> <tok1,tok2,...> <out.bin> [n_gpu_layers]\n", argv[0]);
        return 2;
    }

    const char *model_path = argv[1];
    const char *tok_csv = argv[2];
    const char *out_path = argv[3];
    int32_t n_gpu_layers = (argc >= 5) ? atoi(argv[4]) : 0;

    llama_token *tokens = NULL;
    int32_t n_tokens = 0;
    if (parse_tokens(tok_csv, &tokens, &n_tokens) != 0 || n_tokens <= 0) {
        fprintf(stderr, "error: invalid token csv '%s'\n", tok_csv);
        return 2;
    }

    llama_backend_init();

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    struct llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "error: failed to load model '%s'\n", model_path);
        free(tokens);
        llama_backend_free();
        return 1;
    }

    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int32_t n_vocab = llama_vocab_n_tokens(vocab);

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t)(n_tokens + 64);
    if (cparams.n_ctx < 512) cparams.n_ctx = 512;
    cparams.n_batch = (uint32_t)n_tokens;
    cparams.n_ubatch = (uint32_t)n_tokens;
    cparams.n_threads = 8;
    cparams.n_threads_batch = 8;

    struct llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "error: failed to create llama_context\n");
        llama_model_free(model);
        free(tokens);
        llama_backend_free();
        return 1;
    }

    struct llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    batch.n_tokens = n_tokens;
    for (int32_t i = 0; i < n_tokens; i++) {
        batch.token[i] = tokens[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1; /* Request logits for every position (teacher-forced). */
    }

    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "error: llama_decode failed\n");
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        free(tokens);
        llama_backend_free();
        return 1;
    }

    FILE *fp = fopen(out_path, "wb");
    if (!fp) {
        perror("fopen");
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        free(tokens);
        llama_backend_free();
        return 1;
    }

    const char magic[8] = {'M', 'L', 'T', 'L', 'O', 'G', '0', '1'};
    uint32_t hdr[2] = {(uint32_t)n_tokens, (uint32_t)n_vocab};
    fwrite(magic, 1, 8, fp);
    fwrite(hdr, sizeof(uint32_t), 2, fp);
    for (int32_t i = 0; i < n_tokens; i++) {
        uint32_t tid = (uint32_t)tokens[i];
        fwrite(&tid, sizeof(uint32_t), 1, fp);
    }
    for (int32_t i = 0; i < n_tokens; i++) {
        const float *logits = llama_get_logits_ith(ctx, i);
        if (!logits) {
            fprintf(stderr, "error: llama_get_logits_ith(%d) returned NULL\n", i);
            fclose(fp);
            llama_batch_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            free(tokens);
            llama_backend_free();
            return 1;
        }
        fwrite(logits, sizeof(float), (size_t)n_vocab, fp);
    }

    fclose(fp);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    free(tokens);
    llama_backend_free();
    return 0;
}
