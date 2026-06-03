/*
 * test_ops.c — Unit tests for CPU ops against reference outputs.
 *
 * Validates: gelu, layernorm, conv1d, conv1d_depthwise, linear, softmax,
 *            attention, rope, text processing.
 *
 * Build:  clang -O2 -std=c11 -o test_ops test_ops.c engine.c text.c \
 *         -framework Accelerate -lm -DACCELERATE_NEW_LAPACK
 * Run:    ./test_ops [weights_dir]
 */

#include "engine.h"
#include "text.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_passed = 0;
static int g_failed = 0;

#define ASSERT_CLOSE(name, actual, expected, n, atol) do { \
    float max_diff = 0; \
    for (int _i = 0; _i < (n); _i++) { \
        float d = fabsf((actual)[_i] - (expected)[_i]); \
        if (d > max_diff) max_diff = d; \
    } \
    if (max_diff <= (atol)) { \
        printf("  PASS: %-30s (max_diff=%.6f)\n", (name), max_diff); \
        g_passed++; \
    } else { \
        printf("  FAIL: %-30s (max_diff=%.6f > %.6f)\n", (name), max_diff, (float)(atol)); \
        g_failed++; \
    } \
} while(0)

/* ─── Reference implementations (numpy-equivalent) ───────────── */

static void ref_gelu(float *out, const float *in, int n) {
    for (int i = 0; i < n; i++) {
        float x = in[i];
        float t = tanhf(0.7978845608f * (x + 0.044715f * x * x * x));
        out[i] = 0.5f * x * (1.0f + t);
    }
}

/* ─── Tests ───────────────────────────────────────────────────── */

static void test_gelu(void) {
    printf("\n--- GELU ---\n");
    int n = 2048;
    float *in = malloc(n * sizeof(float));
    float *out_ref = malloc(n * sizeof(float));
    float *out_c = malloc(n * sizeof(float));

    srand(42);
    for (int i = 0; i < n; i++) in[i] = ((float)rand() / RAND_MAX - 0.5f) * 6.0f;

    ref_gelu(out_ref, in, n);
    st_gelu(out_c, in, n);

    ASSERT_CLOSE("gelu_2048", out_c, out_ref, n, 1e-6f);

    /* Edge cases */
    float edge_in[] = { 0.0f, 1.0f, -1.0f, 5.0f, -5.0f, 0.001f };
    float edge_ref[6], edge_c[6];
    ref_gelu(edge_ref, edge_in, 6);
    st_gelu(edge_c, edge_in, 6);
    ASSERT_CLOSE("gelu_edge", edge_c, edge_ref, 6, 1e-6f);

    free(in); free(out_ref); free(out_c);
}

static void test_layernorm(void) {
    printf("\n--- LayerNorm ---\n");
    int n = 16, dim = 256;
    float *in = malloc(n * dim * sizeof(float));
    float *weight = malloc(dim * sizeof(float));
    float *bias = malloc(dim * sizeof(float));
    float *out_ref = malloc(n * dim * sizeof(float));
    float *out_c = malloc(n * dim * sizeof(float));

    srand(42);
    for (int i = 0; i < n * dim; i++) in[i] = ((float)rand() / RAND_MAX - 0.5f) * 4.0f;
    for (int i = 0; i < dim; i++) {
        weight[i] = ((float)rand() / RAND_MAX) * 2.0f;
        bias[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
    }

    /* Reference */
    for (int i = 0; i < n; i++) {
        float *x = in + i * dim;
        float *y = out_ref + i * dim;
        float mean = 0;
        for (int j = 0; j < dim; j++) mean += x[j];
        mean /= dim;
        float var = 0;
        for (int j = 0; j < dim; j++) { float d = x[j] - mean; var += d * d; }
        var /= dim;
        float inv_std = 1.0f / sqrtf(var + 1e-5f);
        for (int j = 0; j < dim; j++)
            y[j] = (x[j] - mean) * inv_std * weight[j] + bias[j];
    }

    st_layernorm(out_c, in, weight, bias, n, dim);
    ASSERT_CLOSE("layernorm_16x256", out_c, out_ref, n * dim, 1e-4f);

    free(in); free(weight); free(bias); free(out_ref); free(out_c);
}

static void test_conv1d_depthwise(void) {
    printf("\n--- Conv1D Depthwise ---\n");
    int C = 64, L = 100, K = 5;
    float *in = malloc(C * L * sizeof(float));
    float *weight = malloc(C * 1 * K * sizeof(float));
    float *bias = malloc(C * sizeof(float));
    float *out_ref = malloc(C * L * sizeof(float));
    float *out_c = malloc(C * L * sizeof(float));

    srand(42);
    for (int i = 0; i < C * L; i++) in[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (int i = 0; i < C * K; i++) weight[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.5f;
    for (int i = 0; i < C; i++) bias[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;

    /* Reference: depthwise conv with same padding */
    int pad = (K - 1) / 2;
    for (int c = 0; c < C; c++) {
        for (int t = 0; t < L; t++) {
            float sum = bias[c];
            for (int k = 0; k < K; k++) {
                int in_t = t - pad + k;
                if (in_t >= 0 && in_t < L) {
                    sum += in[c * L + in_t] * weight[c * K + k];
                }
            }
            out_ref[c * L + t] = sum;
        }
    }

    st_conv1d(out_c, in, weight, bias, C, C, L, K, 1, C);
    ASSERT_CLOSE("conv1d_dw_64x100_k5", out_c, out_ref, C * L, 1e-4f);

    free(in); free(weight); free(bias); free(out_ref); free(out_c);
}

static void test_conv1d_grouped(void) {
    printf("\n--- Conv1D Grouped ---\n");
    int in_ch = 4, out_ch = 8, L = 20, K = 3, groups = 2;
    int in_pg = in_ch / groups;  /* 2 */
    int out_pg = out_ch / groups;  /* 4 */
    float *in = malloc(in_ch * L * sizeof(float));
    float *weight = malloc(out_ch * in_pg * K * sizeof(float));
    float *bias = malloc(out_ch * sizeof(float));
    float *out_ref = malloc(out_ch * L * sizeof(float));
    float *out_c = malloc(out_ch * L * sizeof(float));

    srand(42);
    for (int i = 0; i < in_ch * L; i++) in[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (int i = 0; i < out_ch * in_pg * K; i++) weight[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.5f;
    for (int i = 0; i < out_ch; i++) bias[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;

    /* Reference */
    int pad = (K - 1) / 2;
    for (int oc = 0; oc < out_ch; oc++) {
        int g = oc / out_pg;
        for (int t = 0; t < L; t++) {
            float sum = bias[oc];
            for (int ic = 0; ic < in_pg; ic++) {
                int in_c = g * in_pg + ic;
                for (int k = 0; k < K; k++) {
                    int in_t = t - pad + k;
                    if (in_t >= 0 && in_t < L) {
                        sum += in[in_c * L + in_t] * weight[oc * (in_pg * K) + ic * K + k];
                    }
                }
            }
            out_ref[oc * L + t] = sum;
        }
    }

    st_conv1d(out_c, in, weight, bias, in_ch, out_ch, L, K, 1, groups);
    ASSERT_CLOSE("conv1d_g2_4→8_L20_k3", out_c, out_ref, out_ch * L, 1e-4f);

    free(in); free(weight); free(bias); free(out_ref); free(out_c);
}

static void test_linear(void) {
    printf("\n--- Linear ---\n");
    int B = 1, In = 256, Out = 512;
    float *in = malloc(B * In * sizeof(float));
    float *weight = malloc(Out * In * sizeof(float));
    float *bias = malloc(Out * sizeof(float));
    float *out_ref = malloc(B * Out * sizeof(float));
    float *out_c = malloc(B * Out * sizeof(float));

    srand(42);
    for (int i = 0; i < B * In; i++) in[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (int i = 0; i < Out * In; i++) weight[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
    for (int i = 0; i < Out; i++) bias[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.01f;

    /* Reference: out = in @ W^T + bias */
    for (int b = 0; b < B; b++) {
        for (int o = 0; o < Out; o++) {
            float sum = bias[o];
            for (int j = 0; j < In; j++)
                sum += in[b * In + j] * weight[o * In + j];
            out_ref[b * Out + o] = sum;
        }
    }

    st_linear(out_c, in, weight, bias, B, In, Out);
    ASSERT_CLOSE("linear_1x256→512", out_c, out_ref, B * Out, 1e-3f);

    /* Larger batch */
    B = 32;
    float *in2 = malloc(B * In * sizeof(float));
    float *out_ref2 = malloc(B * Out * sizeof(float));
    float *out_c2 = malloc(B * Out * sizeof(float));
    for (int i = 0; i < B * In; i++) in2[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (int b = 0; b < B; b++)
        for (int o = 0; o < Out; o++) {
            float sum = bias[o];
            for (int j = 0; j < In; j++) sum += in2[b * In + j] * weight[o * In + j];
            out_ref2[b * Out + o] = sum;
        }
    st_linear(out_c2, in2, weight, bias, B, In, Out);
    ASSERT_CLOSE("linear_32x256→512", out_c2, out_ref2, B * Out, 1e-2f);

    free(in); free(weight); free(bias); free(out_ref); free(out_c);
    free(in2); free(out_ref2); free(out_c2);
}

static void test_softmax(void) {
    printf("\n--- Softmax ---\n");
    int rows = 8, cols = 64;
    float *in = malloc(rows * cols * sizeof(float));
    float *out_ref = malloc(rows * cols * sizeof(float));
    float *out_c = malloc(rows * cols * sizeof(float));

    srand(42);
    for (int i = 0; i < rows * cols; i++) in[i] = ((float)rand() / RAND_MAX - 0.5f) * 10.0f;

    for (int r = 0; r < rows; r++) {
        float mx = in[r * cols];
        for (int j = 1; j < cols; j++) if (in[r * cols + j] > mx) mx = in[r * cols + j];
        float sum = 0;
        for (int j = 0; j < cols; j++) {
            out_ref[r * cols + j] = expf(in[r * cols + j] - mx);
            sum += out_ref[r * cols + j];
        }
        for (int j = 0; j < cols; j++) out_ref[r * cols + j] /= sum;
    }

    st_softmax(out_c, in, rows, cols);
    ASSERT_CLOSE("softmax_8x64", out_c, out_ref, rows * cols, 1e-5f);

    free(in); free(out_ref); free(out_c);
}

static void test_attention(void) {
    printf("\n--- Attention ---\n");
    int nh = 4, hd = 64, sq = 10, skv = 10;
    int qkv_size = nh * sq * hd;  /* Q and out */
    int kv_size = nh * skv * hd;

    float *q = malloc(qkv_size * sizeof(float));
    float *k = malloc(kv_size * sizeof(float));
    float *v = malloc(kv_size * sizeof(float));
    float *out_ref = malloc(qkv_size * sizeof(float));
    float *out_c = malloc(qkv_size * sizeof(float));

    srand(42);
    for (int i = 0; i < qkv_size; i++) q[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (int i = 0; i < kv_size; i++) k[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (int i = 0; i < kv_size; i++) v[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    /* Reference attention */
    float scale = 1.0f / sqrtf((float)hd);
    for (int h = 0; h < nh; h++) {
        float *qh = q + h * sq * hd;
        float *kh = k + h * skv * hd;
        float *vh = v + h * skv * hd;
        float *oh = out_ref + h * sq * hd;

        float *scores = malloc(sq * skv * sizeof(float));
        for (int i = 0; i < sq; i++) {
            for (int j = 0; j < skv; j++) {
                float dot = 0;
                for (int d = 0; d < hd; d++)
                    dot += qh[i * hd + d] * kh[j * hd + d];
                scores[i * skv + j] = dot * scale;
            }
        }
        /* Softmax */
        for (int i = 0; i < sq; i++) {
            float mx = scores[i * skv];
            for (int j = 1; j < skv; j++) if (scores[i * skv + j] > mx) mx = scores[i * skv + j];
            float sum = 0;
            for (int j = 0; j < skv; j++) {
                scores[i * skv + j] = expf(scores[i * skv + j] - mx);
                sum += scores[i * skv + j];
            }
            for (int j = 0; j < skv; j++) scores[i * skv + j] /= sum;
        }
        /* scores @ V */
        for (int i = 0; i < sq; i++) {
            for (int d = 0; d < hd; d++) {
                float sum = 0;
                for (int j = 0; j < skv; j++)
                    sum += scores[i * skv + j] * vh[j * hd + d];
                oh[i * hd + d] = sum;
            }
        }
        free(scores);
    }

    st_attention_forward(out_c, q, k, v, nh, hd, sq, skv);
    ASSERT_CLOSE("attention_4h_64d_10x10", out_c, out_ref, qkv_size, 1e-4f);

    free(q); free(k); free(v); free(out_ref); free(out_c);
}

static void test_rope(void) {
    printf("\n--- Rotary PE ---\n");
    int nh = 2, hd = 8, sl = 4;
    int total = nh * sl * hd;
    float *q = malloc(total * sizeof(float));
    float *k = malloc(total * sizeof(float));
    float *q_ref = malloc(total * sizeof(float));
    float *k_ref = malloc(total * sizeof(float));
    float base = 10000.0f, scale = 10.0f;

    srand(42);
    for (int i = 0; i < total; i++) {
        q[i] = q_ref[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
        k[i] = k_ref[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    }

    /* Reference */
    for (int pos = 0; pos < sl; pos++) {
        for (int h = 0; h < nh; h++) {
            float *qh = q_ref + h * sl * hd + pos * hd;
            float *kh = k_ref + h * sl * hd + pos * hd;
            for (int d = 0; d < hd; d += 2) {
                float freq = scale / powf(base, (float)d / (float)hd);
                float theta = (float)pos * freq;
                float cos_t = cosf(theta), sin_t = sinf(theta);
                float q0 = qh[d], q1 = qh[d+1];
                qh[d]   = q0 * cos_t - q1 * sin_t;
                qh[d+1] = q0 * sin_t + q1 * cos_t;
                float k0 = kh[d], k1 = kh[d+1];
                kh[d]   = k0 * cos_t - k1 * sin_t;
                kh[d+1] = k0 * sin_t + k1 * cos_t;
            }
        }
    }

    st_rope(q, k, nh, hd, sl, base, scale);

    ASSERT_CLOSE("rope_q_2h_8d_4sl", q, q_ref, total, 1e-5f);
    ASSERT_CLOSE("rope_k_2h_8d_4sl", k, k_ref, total, 1e-5f);

    free(q); free(k); free(q_ref); free(k_ref);
}

static void test_text_processing(void) {
    printf("\n--- Text Processing ---\n");

    /* Test indexer loading */
    char indexer_path[512];
    const char *home = getenv("HOME");
    snprintf(indexer_path, sizeof(indexer_path),
             "%s/.cache/supertonic3/onnx/unicode_indexer.json", home);

    int vocab_size;
    int *indexer = st_text_load_indexer(indexer_path, &vocab_size);
    if (!indexer) {
        printf("  SKIP: unicode_indexer.json not found\n");
        return;
    }

    if (vocab_size == 8321) {
        printf("  PASS: indexer loaded (vocab=%d)\n", vocab_size);
        g_passed++;
    } else {
        printf("  FAIL: indexer vocab=%d, expected 8321\n", vocab_size);
        g_failed++;
    }

    /* Test preprocessing */
    char *out;

    out = st_text_preprocess("Hello, world!", "en");
    if (strstr(out, "<en>") && strstr(out, "Hello") && strstr(out, "</en>")) {
        printf("  PASS: preprocess basic (\"%.40s\")\n", out);
        g_passed++;
    } else {
        printf("  FAIL: preprocess basic (\"%.40s\")\n", out);
        g_failed++;
    }
    free(out);

    out = st_text_preprocess("No ending", "en");
    if (strstr(out, "No ending.")) {
        printf("  PASS: preprocess adds period\n");
        g_passed++;
    } else {
        printf("  FAIL: preprocess period (\"%.40s\")\n", out);
        g_failed++;
    }
    free(out);

    out = st_text_preprocess("Multiple   spaces   here", "en");
    if (!strstr(out, "  ")) {
        printf("  PASS: preprocess collapses spaces\n");
        g_passed++;
    } else {
        printf("  FAIL: preprocess spaces (\"%.40s\")\n", out);
        g_failed++;
    }
    free(out);

    /* Test tokenization */
    out = st_text_preprocess("Hello.", "en");
    int tok_len;
    int64_t *ids = st_text_tokenize(out, indexer, &tok_len);
    if (tok_len > 0 && ids[0] >= 0) {
        printf("  PASS: tokenize (%d tokens)\n", tok_len);
        g_passed++;
    } else {
        printf("  FAIL: tokenize\n");
        g_failed++;
    }
    free(ids);
    free(out);
    free(indexer);
}

/* ─── Op Benchmarks ───────────────────────────────────────────── */

static void bench_ops(void) {
    printf("\n=== Op Performance Benchmarks ===\n");
    int n_iter = 100;
    struct timespec t0, t1;

    /* Sizes matching Supertonic's actual dimensions */
    int dim_512 = 512, dim_2048 = 2048, L = 50;

    /* GELU: 512 * 50 elements */
    {
        int n = dim_512 * L;
        float *in = malloc(n * sizeof(float));
        float *out = malloc(n * sizeof(float));
        for (int i = 0; i < n; i++) in[i] = (float)rand() / RAND_MAX;

        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < n_iter; i++) st_gelu(out, in, n);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double us = ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3) / n_iter;
        printf("  gelu (%d):          %7.1f µs\n", n, us);
        free(in); free(out);
    }

    /* LayerNorm: [L, 512] */
    {
        float *in = malloc(L * dim_512 * sizeof(float));
        float *out = malloc(L * dim_512 * sizeof(float));
        float *w = malloc(dim_512 * sizeof(float));
        float *b = malloc(dim_512 * sizeof(float));
        for (int i = 0; i < L * dim_512; i++) in[i] = (float)rand() / RAND_MAX;
        for (int i = 0; i < dim_512; i++) { w[i] = 1.0f; b[i] = 0.0f; }

        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < n_iter; i++) st_layernorm(out, in, w, b, L, dim_512);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double us = ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3) / n_iter;
        printf("  layernorm (%dx%d): %7.1f µs\n", L, dim_512, us);
        free(in); free(out); free(w); free(b);
    }

    /* Conv1D depthwise: [512, L] kernel=5 */
    {
        float *in = malloc(dim_512 * L * sizeof(float));
        float *out = malloc(dim_512 * L * sizeof(float));
        float *w = malloc(dim_512 * 5 * sizeof(float));
        float *b = malloc(dim_512 * sizeof(float));
        for (int i = 0; i < dim_512 * L; i++) in[i] = (float)rand() / RAND_MAX;
        for (int i = 0; i < dim_512 * 5; i++) w[i] = (float)rand() / RAND_MAX * 0.1f;
        for (int i = 0; i < dim_512; i++) b[i] = 0.0f;

        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < n_iter; i++)
            st_conv1d(out, in, w, b, dim_512, dim_512, L, 5, 1, dim_512);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double us = ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3) / n_iter;
        printf("  conv1d_dw (%dx%d k5): %7.1f µs\n", dim_512, L, us);
        free(in); free(out); free(w); free(b);
    }

    /* Linear: [1, 512] → [1, 2048] */
    {
        float *in = malloc(dim_512 * sizeof(float));
        float *out = malloc(dim_2048 * sizeof(float));
        float *w = malloc(dim_2048 * dim_512 * sizeof(float));
        float *b = malloc(dim_2048 * sizeof(float));
        for (int i = 0; i < dim_512; i++) in[i] = (float)rand() / RAND_MAX;
        for (int i = 0; i < dim_2048 * dim_512; i++) w[i] = (float)rand() / RAND_MAX * 0.01f;
        for (int i = 0; i < dim_2048; i++) b[i] = 0.0f;

        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < n_iter; i++)
            st_linear(out, in, w, b, 1, dim_512, dim_2048);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double us = ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3) / n_iter;
        printf("  linear (%d→%d):    %7.1f µs\n", dim_512, dim_2048, us);
        free(in); free(out); free(w); free(b);
    }

    /* Attention: 8 heads, 64 dim, 50 seq */
    {
        int nh = 8, hd = 64, sl = L;
        int sz = nh * sl * hd;
        float *q = malloc(sz * sizeof(float));
        float *k = malloc(sz * sizeof(float));
        float *v = malloc(sz * sizeof(float));
        float *out = malloc(sz * sizeof(float));
        for (int i = 0; i < sz; i++) {
            q[i] = (float)rand() / RAND_MAX;
            k[i] = (float)rand() / RAND_MAX;
            v[i] = (float)rand() / RAND_MAX;
        }

        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < n_iter; i++)
            st_attention_forward(out, q, k, v, nh, hd, sl, sl);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double us = ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3) / n_iter;
        printf("  attention (%dh %dd %dsl): %7.1f µs\n", nh, hd, sl, us);
        free(q); free(k); free(v); free(out);
    }
}

/* ─── Main ────────────────────────────────────────────────────── */

int main(void) {
    printf("=== Supertonic Engine Op Tests ===\n");

    test_gelu();
    test_layernorm();
    test_conv1d_depthwise();
    test_conv1d_grouped();
    test_linear();
    test_softmax();
    test_attention();
    test_rope();
    test_text_processing();

    printf("\n========================================\n");
    printf("  Results: %d passed, %d failed\n", g_passed, g_failed);
    printf("========================================\n");

    bench_ops();

    return g_failed > 0 ? 1 : 0;
}
