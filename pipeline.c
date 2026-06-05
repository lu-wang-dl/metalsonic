/*
 * pipeline.c — Supertonic TTS inference pipeline.
 *
 * Orchestrates the 5-stage pipeline:
 *   1. Text processing (CPU)
 *   2. Duration prediction (GPU)
 *   3. Text encoding (GPU)
 *   4. Flow-matching denoising (GPU, iterated N steps)
 *   5. Vocoder (GPU)
 *
 * Each stage is a self-contained function that can run on CPU (for validation)
 * or GPU (for production). The st_synthesize() entry point ties them together.
 */

#include "engine.h"
#include "text.h"
#include "metal.h"
#include "supertonic.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <Accelerate/Accelerate.h>

/* ─── NaN/Inf debug helper (compile with -DST_DEBUG to enable) ── */
#ifdef ST_DEBUG
static int check_nan(const float *data, int n, const char *label) {
    int nans = 0, infs = 0;
    float mn = data[0], mx = data[0];
    for (int i = 0; i < n; i++) {
        if (isnan(data[i])) nans++;
        else if (isinf(data[i])) infs++;
        else { if (data[i] < mn) mn = data[i]; if (data[i] > mx) mx = data[i]; }
    }
    if (nans > 0 || infs > 0)
        fprintf(stderr, "  NaN CHECK: %s has %d NaN + %d Inf / %d total (range [%.4g, %.4g])\n",
                label, nans, infs, n, mn, mx);
    else
        fprintf(stderr, "  NaN CHECK: %s OK %d elems range [%.4g, %.4g]\n", label, n, mn, mx);
    return nans + infs;
}
#else
#define check_nan(data, n, label) (0)
#endif

/* Free a tensor that was allocated by st_metal_alloc().
 * st_metal_alloc sets t->data = [buf contents] which points into the
 * Metal shared buffer — we must NOT call free() on it. Null it out
 * before calling st_tensor_free which only frees t->data. */
static void st_metal_tensor_free(st_tensor *t) {
    if (!t) return;
    if (t->metal_buf) t->data = NULL;
    st_tensor_free(t);
}

/* ─── Voice Style Loading ─────────────────────────────────────── */

typedef struct {
    st_tensor *style_ttl;   /* [1, 50, 256] */
    st_tensor *style_dp;    /* [1, 8, 16] */
} st_voice_style;

/*
 * Load voice style from a JSON file.
 * Format: {"style_ttl": [[...]], "style_dp": [[...]]}
 * For simplicity, we parse the flat float arrays from the JSON.
 */
static st_voice_style *load_voice_style(const char *model_dir, const char *voice) {
    char path[2048];
    snprintf(path, sizeof(path), "%s/%s.json", model_dir, voice);
    fprintf(stderr, "  Loading voice style: %s\n", path);

    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "Cannot open voice style: %s\n", path);
        return NULL;
    }

    /* Read entire file */
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *json = malloc(len + 1);
    fread(json, 1, len, f);
    json[len] = '\0';
    fclose(f);
    fprintf(stderr, "  Voice JSON: %ld bytes\n", len);

    st_voice_style *vs = calloc(1, sizeof(st_voice_style));

    /* Parse style_ttl: [1, 50, 256] = 12800 floats */
    int64_t ttl_shape[] = { 1, 50, 256 };
    vs->style_ttl = st_tensor_alloc(3, ttl_shape);

    /* Parse style_dp: [1, 8, 16] = 128 floats */
    int64_t dp_shape[] = { 1, 8, 16 };
    vs->style_dp = st_tensor_alloc(3, dp_shape);

    /* Simple JSON float extraction — find "style_ttl" then read 12800 floats,
     * then find "style_dp" and read 128 floats.
     * This is a minimal parser for the specific Supertonic style JSON format. */
    char *p;

    /* Parse floats from JSON — format is {"style_ttl": {"data": [[[...]]]} }
     * Just find the key, skip to first digit/minus, and read N floats. */
    p = strstr(json, "\"style_ttl\"");
    if (p) {
        fprintf(stderr, "  Parsing style_ttl...\n");
        while (*p && (*p < '0' || *p > '9') && *p != '-') p++;
        for (int i = 0; i < 12800 && *p; i++) {
            vs->style_ttl->data[i] = strtof(p, &p);
            while (*p && (*p == ',' || *p == ' ' || *p == '\n' || *p == '\r' ||
                          *p == '[' || *p == ']')) p++;
        }
        fprintf(stderr, "  Parsed style_ttl OK\n");
    }

    p = strstr(json, "\"style_dp\"");
    if (p) {
        fprintf(stderr, "  Parsing style_dp...\n");
        while (*p && (*p < '0' || *p > '9') && *p != '-') p++;
        for (int i = 0; i < 128 && *p; i++) {
            vs->style_dp->data[i] = strtof(p, &p);
            while (*p && (*p == ',' || *p == ' ' || *p == '\n' || *p == '\r' ||
                          *p == '[' || *p == ']')) p++;
        }
        fprintf(stderr, "  Parsed style_dp OK\n");
    }

    free(json);
    fprintf(stderr, "  Voice style loaded\n");
    return vs;
}

static void free_voice_style(st_voice_style *vs) {
    if (!vs) return;
    st_tensor_free(vs->style_ttl);
    st_tensor_free(vs->style_dp);
    free(vs);
}

/* ─── ConvNeXt Block Forward ──────────────────────────────────── */

/*
 * ConvNeXt block (CPU path):
 *   residual = x
 *   x = depthwise_conv1d(x)        # [C, L] → [C, L], groups=C
 *   x = transpose → layernorm → transpose
 *   x = pointwise_up(x)            # C → intermediate
 *   x = gelu(x)
 *   x = pointwise_down(x)          # intermediate → C
 *   x = x + residual
 */
static void convnext_forward(float *out, const float *in,
                             const st_convnext_block *blk,
                             int channels, int intermediate, int length,
                             int kernel, int dilation) {
    int CL = channels * length;
    float *tmp1 = malloc(CL * sizeof(float));
    float *tmp2 = malloc(intermediate * length * sizeof(float));
    float *tmp3 = malloc(CL * sizeof(float));

    /* Depthwise conv1d: groups=channels */
    st_conv1d(tmp1, in, blk->dw_weight->data, blk->dw_bias ? blk->dw_bias->data : NULL,
              channels, channels, length, kernel, dilation, channels);

    /* LayerNorm: need to transpose [C, L] → [L, C], norm, transpose back.
     * We do this in-place by normalizing along the channel dimension per timestep. */
    float *transposed = malloc(length * channels * sizeof(float));
    for (int t = 0; t < length; t++)
        for (int c = 0; c < channels; c++)
            transposed[t * channels + c] = tmp1[c * length + t];

    st_layernorm(transposed, transposed,
                 blk->ln_weight ? blk->ln_weight->data : NULL,
                 blk->ln_bias ? blk->ln_bias->data : NULL,
                 length, channels);

    /* Transpose back [L, C] → [C, L] */
    for (int t = 0; t < length; t++)
        for (int c = 0; c < channels; c++)
            tmp1[c * length + t] = transposed[t * channels + c];
    free(transposed);

    /* Pointwise up: [C, L] → [intermediate, L] via 1x1 conv (= linear per timestep) */
    /* Treat as matrix mul: [intermediate, C] @ [C, L] → [intermediate, L] */
    for (int t = 0; t < length; t++) {
        float col[2048];  /* intermediate <= 2048 */
        for (int c = 0; c < channels; c++) col[c] = tmp1[c * length + t];
        st_linear(tmp2 + t, col, blk->pw_up_weight->data,
                  blk->pw_up_bias ? blk->pw_up_bias->data : NULL,
                  1, channels, intermediate);
        /* Scatter result back to column-major */
        /* Actually, st_linear writes [1, intermediate] at tmp2 + t, but we need
         * [intermediate, L] layout. Fix: compute one column at a time properly. */
    }

    /* Simpler approach: do the full matmul properly */
    /* [intermediate, L] = W[intermediate, C] @ in[C, L] */
    {
        float *pw_in = tmp1;   /* [C, L] */
        /* tmp2 = [intermediate, L] */
        /* For each output row o: tmp2[o*L..(o+1)*L] = sum_c W[o,c] * pw_in[c*L..c*L+L] */
        memset(tmp2, 0, intermediate * length * sizeof(float));
        for (int o = 0; o < intermediate; o++) {
            float b = blk->pw_up_bias ? blk->pw_up_bias->data[o] : 0.0f;
            for (int t = 0; t < length; t++) tmp2[o * length + t] = b;
            for (int c = 0; c < channels; c++) {
                float w = blk->pw_up_weight->data[o * channels + c];
                for (int t = 0; t < length; t++) {
                    tmp2[o * length + t] += w * pw_in[c * length + t];
                }
            }
        }
    }

    /* GELU */
    st_gelu(tmp2, tmp2, intermediate * length);

    /* Pointwise down: [intermediate, L] → [C, L] */
    {
        memset(tmp3, 0, CL * sizeof(float));
        for (int o = 0; o < channels; o++) {
            float b = blk->pw_dn_bias ? blk->pw_dn_bias->data[o] : 0.0f;
            for (int t = 0; t < length; t++) tmp3[o * length + t] = b;
            for (int c = 0; c < intermediate; c++) {
                float w = blk->pw_dn_weight->data[o * intermediate + c];
                for (int t = 0; t < length; t++) {
                    tmp3[o * length + t] += w * tmp2[c * length + t];
                }
            }
        }
    }

    /* Residual add */
    for (int i = 0; i < CL; i++) {
        out[i] = in[i] + tmp3[i];
    }

    free(tmp1);
    free(tmp2);
    free(tmp3);
}

/* ─── Flow Matching Schedule ──────────────────────────────────── */

/*
 * Supertonic uses a linear flow-matching schedule:
 *   t(step) = 1 - step / total_steps
 *   sigma(t) = sig_min + t * (1 - sig_min)
 *
 * The denoiser predicts the velocity field, and we step via:
 *   x_{step+1} = x_step + dt * v_theta(x_step, t_step)
 */
static float flow_sigma(float t, float sig_min) {
    return sig_min + t * (1.0f - sig_min);
}

/* ─── Pipeline Stages ─────────────────────────────────────────── */

/* Stage 1: Text processing (always CPU) */
static void stage_text(st_ctx *ctx, const char *text, const char *lang,
                       int64_t **out_ids, float **out_mask, int *out_len) {
    char *processed = st_text_preprocess(text, lang);
    *out_ids = st_text_tokenize(processed, ctx->unicode_index, out_len);
    *out_mask = st_text_mask(*out_len);
    free(processed);
}

/* Forward declarations for text encoder helpers used by duration predictor */
static void te_apply_mask(float *x, const float *mask, int channels, int T);
static void te_convnext(float *out, const float *in, const st_convnext_block *blk,
                         int channels, int intermediate, int T,
                         int kernel, int dilation, const float *mask);
static void te_conv1d_k1(float *out, const float *in,
                          const float *weight, const float *bias,
                          int in_ch, int out_ch, int T);
static void te_layernorm(float *x, const float *weight, const float *bias,
                          int channels, int T);
static void te_ffn(float *x, int dim, int intermediate, int T,
                    const float *w1, const float *b1,
                    const float *w2, const float *b2,
                    const float *mask);

/* ─── Duration Predictor Self-Attention ────────────────────────── */

/*
 * Duration predictor self-attention with relative position bias.
 * x: [dim, T] channel-major. Modified in-place (residual connection).
 * 2 heads, head_dim=32, window_size=9 for relative position bias.
 */
static void dp_self_attn(float *x, int dim, int T,
                          const st_te_self_attn *sa, const float *mask) {
    if (!sa->conv_q_w || !sa->conv_k_w || !sa->conv_v_w || !sa->conv_o_w) return;

    int n_heads = 2;
    int head_dim = 32;
    int window_half = 4; /* window_size=9, half=4 */

    /* Save residual */
    float *residual = malloc(dim * T * sizeof(float));
    memcpy(residual, x, dim * T * sizeof(float));

    /* Apply mask to input */
    float *x_masked = malloc(dim * T * sizeof(float));
    memcpy(x_masked, x, dim * T * sizeof(float));
    if (mask) te_apply_mask(x_masked, mask, dim, T);

    /* Q, K, V projections: conv1d k=1 on [64, T] -> [64, T] */
    float *Q_raw = malloc(dim * T * sizeof(float));
    float *K_raw = malloc(dim * T * sizeof(float));
    float *V_raw = malloc(dim * T * sizeof(float));
    te_conv1d_k1(Q_raw, x_masked, sa->conv_q_w->data, sa->conv_q_b->data, dim, dim, T);
    te_conv1d_k1(K_raw, x_masked, sa->conv_k_w->data, sa->conv_k_b->data, dim, dim, T);
    te_conv1d_k1(V_raw, x_masked, sa->conv_v_w->data, sa->conv_v_b->data, dim, dim, T);
    free(x_masked);

    /* Reshape Q,V: [dim, T] -> [n_heads, head_dim, T] -> transpose to [n_heads, T, head_dim] */
    float *Q = malloc(n_heads * T * head_dim * sizeof(float));
    float *V = malloc(n_heads * T * head_dim * sizeof(float));
    for (int h = 0; h < n_heads; h++)
        for (int t = 0; t < T; t++)
            for (int d = 0; d < head_dim; d++) {
                Q[h * T * head_dim + t * head_dim + d] = Q_raw[(h * head_dim + d) * T + t];
                V[h * T * head_dim + t * head_dim + d] = V_raw[(h * head_dim + d) * T + t];
            }

    /* K stays as [n_heads, head_dim, T] = K_raw is [dim, T] = [n_heads*head_dim, T] */
    float *K = K_raw;

    float scale = 1.0f / sqrtf((float)head_dim);

    /* Compute scores: Q @ K = [n_heads, T, T] and add relative position K bias */
    float *scores = malloc(n_heads * T * T * sizeof(float));

    for (int h = 0; h < n_heads; h++) {
        const float *qh = Q + h * T * head_dim;       /* [T, head_dim] */
        const float *kh = K + h * head_dim * T;       /* [head_dim, T] */

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    T, T, head_dim,
                    scale, qh, head_dim, kh, T,
                    0.0f, scores + h * T * T, T);

        /* Add relative position K bias (only within window) */
        if (sa->emb_rel_k) {
            const float *emb_k = sa->emb_rel_k->data; /* [1, 9, 32] -> [9, 32] */
            for (int q = 0; q < T; q++) {
                const float *q_vec = qh + q * head_dim;
                /* Only apply bias for positions within the window */
                int k_start = q - window_half;
                int k_end = q + window_half;
                if (k_start < 0) k_start = 0;
                if (k_end >= T) k_end = T - 1;
                for (int k_pos = k_start; k_pos <= k_end; k_pos++) {
                    int rel = k_pos - q;
                    int idx = rel + window_half; /* 0..8 */
                    const float *emb_vec = emb_k + idx * head_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; d++)
                        dot += q_vec[d] * emb_vec[d];
                    scores[h * T * T + q * T + k_pos] += dot * scale;
                }
            }
        }

        /* Apply mask: set scores to -inf where mask==0 */
        if (mask) {
            for (int q = 0; q < T; q++) {
                for (int k_pos = 0; k_pos < T; k_pos++) {
                    if (mask[k_pos] == 0.0f) {
                        scores[h * T * T + q * T + k_pos] = -1e9f;
                    }
                }
            }
        }
    }

    /* Softmax over key dimension */
    st_softmax(scores, scores, n_heads * T, T);

    /* Attention output: attn @ V = [n_heads, T, T] @ [n_heads, T, head_dim] = [n_heads, T, head_dim] */
    float *attn_out = malloc(n_heads * T * head_dim * sizeof(float));
    for (int h = 0; h < n_heads; h++) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    T, head_dim, T,
                    1.0f, scores + h * T * T, T,
                    V + h * T * head_dim, head_dim,
                    0.0f, attn_out + h * T * head_dim, head_dim);
    }

    /* Add relative position V bias (only within window) */
    if (sa->emb_rel_v) {
        const float *emb_v = sa->emb_rel_v->data; /* [9, 32] */
        for (int h = 0; h < n_heads; h++) {
            for (int q = 0; q < T; q++) {
                float *out_vec = attn_out + h * T * head_dim + q * head_dim;
                int k_start = q - window_half;
                int k_end = q + window_half;
                if (k_start < 0) k_start = 0;
                if (k_end >= T) k_end = T - 1;
                for (int k_pos = k_start; k_pos <= k_end; k_pos++) {
                    float w = scores[h * T * T + q * T + k_pos];
                    if (w == 0.0f) continue;
                    int rel = k_pos - q;
                    int idx = rel + window_half;
                    const float *emb_vec = emb_v + idx * head_dim;
                    for (int d = 0; d < head_dim; d++)
                        out_vec[d] += w * emb_vec[d];
                }
            }
        }
    }

    free(scores);
    free(Q);
    free(V);
    free(K_raw);

    /* Reshape: [n_heads, T, head_dim] -> [n_heads, head_dim, T] -> [dim, T] */
    float *out_reshaped = malloc(dim * T * sizeof(float));
    for (int h = 0; h < n_heads; h++)
        for (int t = 0; t < T; t++)
            for (int d = 0; d < head_dim; d++)
                out_reshaped[(h * head_dim + d) * T + t] =
                    attn_out[h * T * head_dim + t * head_dim + d];
    free(attn_out);

    /* Output projection: conv1d k=1 */
    float *proj = malloc(dim * T * sizeof(float));
    te_conv1d_k1(proj, out_reshaped, sa->conv_o_w->data, sa->conv_o_b->data, dim, dim, T);
    free(out_reshaped);

    /* Residual add */
    for (int i = 0; i < dim * T; i++)
        x[i] = residual[i] + proj[i];

    free(residual);
    free(proj);
    free(Q_raw);
}

/* Stage 2: Duration prediction (CPU reference path) */
static float stage_duration_cpu(st_ctx *ctx, const int64_t *text_ids, const float *text_mask,
                                int text_len, const st_voice_style *style, float speed) {
    const st_duration_predictor *dp = &ctx->dp;

    /* Fallback to heuristic if weights aren't loaded */
    if (!dp->char_emb || !dp->sentence_token || !dp->mlp_w1) {
        float dur = (float)text_len * 0.07f / speed;
        return dur;
    }

    int dim = 64;
    int intermediate = 256;
    int kernel = 5;
    int T = text_len;
    int T1 = T + 1; /* after prepending sentence token */

    /* ── Step 1: Char Embedding ── */
    /* Gather: char_emb[vocab_size, 64] indexed by text_ids -> [T, 64] then transpose to [64, T] */
    float *x = malloc(dim * T * sizeof(float));
    for (int t = 0; t < T; t++) {
        int64_t idx = text_ids[t];
        const float *row = dp->char_emb->data + idx * dim;
        for (int c = 0; c < dim; c++)
            x[c * T + t] = row[c];
    }

    /* Multiply by text_mask */
    te_apply_mask(x, text_mask, dim, T);

    /* ── Step 2: Sentence Token Prepend ── */
    /* sentence_token [1, 64, 1] -> expand to [64, 1] */
    /* Concat: [64, 1] | [64, T] -> [64, T+1] */
    float *x_ext = malloc(dim * T1 * sizeof(float));
    for (int c = 0; c < dim; c++) {
        x_ext[c * T1 + 0] = dp->sentence_token->data[c]; /* sentence_token[0, c, 0] */
        memcpy(&x_ext[c * T1 + 1], &x[c * T], T * sizeof(float));
    }
    free(x);

    /* Extended mask: [1, 1, T+1] = concat(1.0, text_mask) */
    float *mask_ext = malloc(T1 * sizeof(float));
    mask_ext[0] = 1.0f;
    memcpy(&mask_ext[1], text_mask, T * sizeof(float));

    /* ── Step 3: 6× ConvNeXt Blocks (dim=64, intermediate=256, kernel=5) ── */
    float *buf = malloc(dim * T1 * sizeof(float));
    for (int i = 0; i < 6; i++) {
        te_convnext(buf, x_ext, &dp->enc_blocks[i], dim, intermediate, T1,
                    kernel, /*dilation=*/1, mask_ext);
        /* Swap: buf becomes input for next iteration */
        float *tmp = x_ext;
        x_ext = buf;
        buf = tmp;
    }

    /* Save convnext output for skip connection (step 5) */
    float *conv_out = malloc(dim * T1 * sizeof(float));
    memcpy(conv_out, x_ext, dim * T1 * sizeof(float));

    /* ── Step 4: 2× Attention Encoder Layers ── */
    for (int i = 0; i < 2; i++) {
        /* 4a. x_masked = x * mask (handled inside dp_self_attn) */

        /* 4b. Self-attention with relative position bias */
        dp_self_attn(x_ext, dim, T1, &dp->attn_layers[i], mask_ext);

        /* 4c. norm_layers_1: LayerNorm */
        te_layernorm(x_ext, dp->attn_ln_w[i]->data, dp->attn_ln_b[i]->data, dim, T1);

        /* 4d. FFN: conv1d(256,64) -> ReLU -> conv1d(64,256) with mask and residual */
        te_ffn(x_ext, dim, intermediate, T1,
               dp->attn_ff_w1[i]->data, dp->attn_ff_b1[i]->data,
               dp->attn_ff_w2[i]->data, dp->attn_ff_b2[i]->data,
               mask_ext);

        /* 4e. norm_layers_2: LayerNorm */
        te_layernorm(x_ext, dp->attn_ff_ln_w[i]->data, dp->attn_ff_ln_b[i]->data, dim, T1);
    }

    /* ── Step 5: Skip Connection ── */
    /* x = attn_output + convnext_output */
    for (int i = 0; i < dim * T1; i++)
        x_ext[i] += conv_out[i];
    free(conv_out);

    /* ── Step 6: Sentence Token Extraction + proj_out ── */
    /* Slice x[:, 0:1] -> [64, 1] (sentence token position) */
    float *sent = malloc(dim * sizeof(float));
    for (int c = 0; c < dim; c++)
        sent[c] = x_ext[c * T1 + 0];

    /* proj_out Conv1x1 [64, 64, 1] (no bias) - operates on [64, 1] */
    float *proj = malloc(dim * sizeof(float));
    /* This is a 1x1 conv on a length-1 signal, equivalent to matrix-vector multiply */
    cblas_sgemv(CblasRowMajor, CblasNoTrans, dim, dim,
                1.0f, dp->proj_out_weight->data, dim,
                sent, 1, 0.0f, proj, 1);

    /* Multiply by mask slice for position 0 (always 1.0, no-op) */
    /* proj is now [64] = text_repr */

    free(sent);
    free(x_ext);
    free(buf);
    free(mask_ext);

    /* ── Step 7: Style Injection & MLP ── */
    /* style_dp [1, 8, 16] -> flatten to [128] */
    const float *style_flat = style->style_dp->data; /* already contiguous [128] */

    /* Concat: [text_repr[64], style_flat[128]] -> [192] */
    float concat_vec[192];
    memcpy(concat_vec, proj, dim * sizeof(float));
    memcpy(concat_vec + dim, style_flat, 128 * sizeof(float));
    free(proj);

    /* Gemm: [1, 192] @ mlp_w1[128, 192]^T + mlp_b1 -> [1, 128] */
    float mlp_h[128];
    st_linear(mlp_h, concat_vec, dp->mlp_w1->data, dp->mlp_b1->data,
              1, 192, 128);

    /* PReLU: y = x > 0 ? x : alpha * x */
    float alpha = dp->prelu_weight->data[0];
    for (int i = 0; i < 128; i++) {
        if (mlp_h[i] < 0.0f)
            mlp_h[i] *= alpha;
    }

    /* Gemm: [1, 128] @ mlp_w2[1, 128]^T + mlp_b2 -> [1] */
    float mlp_out;
    st_linear(&mlp_out, mlp_h, dp->mlp_w2->data, dp->mlp_b2->data,
              1, 128, 1);

    /* duration = exp(result) / speed */
    float duration = expf(mlp_out) / speed;
    return duration;
}

/* ─── Text Encoder Helpers ─────────────────────────────────────── */

/*
 * Apply text_mask [T] to x [C, T] channel-major: x[c][t] *= mask[t]
 */
static void te_apply_mask(float *x, const float *mask, int channels, int T) {
    for (int c = 0; c < channels; c++)
        for (int t = 0; t < T; t++)
            x[c * T + t] *= mask[t];
}

/*
 * ConvNeXt block with dilation and mask support for text encoder.
 * x is [C, T] channel-major. Modified in-place via out.
 */
static void te_convnext(float *out, const float *in, const st_convnext_block *blk,
                         int channels, int intermediate, int T,
                         int kernel, int dilation, const float *mask) {
    int CL = channels * T;
    int IL = intermediate * T;
    float *dw_out = malloc(CL * sizeof(float));
    float *pw_up  = malloc(IL * sizeof(float));
    float *pw_dn  = malloc(CL * sizeof(float));

    /* Depthwise conv1d: groups=channels, SYMMETRIC ("same") edge padding.
     * ONNX DP and text encoder use symmetric pad: left=(kernel-1)/2, right=(kernel-1)/2
     * NOT causal (kernel-1 on left). */
    {
        int pad_left = ((kernel - 1) * dilation) / 2;
        int pad_right = ((kernel - 1) * dilation) - pad_left;
        int padded_T = pad_left + T + pad_right;
        float *padded = malloc((size_t)channels * padded_T * sizeof(float));

        for (int ch = 0; ch < channels; ch++) {
            const float *src = in + ch * T;
            float *dst = padded + ch * padded_T;
            /* Edge-replicate left */
            for (int i = 0; i < pad_left; i++) dst[i] = src[0];
            /* Copy data */
            memcpy(dst + pad_left, src, T * sizeof(float));
            /* Edge-replicate right */
            for (int i = 0; i < pad_right; i++) dst[pad_left + T + i] = src[T - 1];
        }

        /* Now run depthwise conv with NO padding on the padded signal.
         * Each channel: cross-correlation kernel[k] * padded[t+k] for k in [0, kernel*dilation).
         * Since we have dilation support, use the naive loop for generality. */
        const float *w = blk->dw_weight->data;
        const float *bias = blk->dw_bias ? blk->dw_bias->data : NULL;
        for (int ch = 0; ch < channels; ch++) {
            float b = bias ? bias[ch] : 0.0f;
            const float *p = padded + ch * padded_T;
            const float *kw = w + ch * kernel;
            for (int t = 0; t < T; t++) {
                float sum = b;
                for (int k = 0; k < kernel; k++)
                    sum += p[t + k * dilation] * kw[k];
                dw_out[ch * T + t] = sum;
            }
        }
        free(padded);
    }

    /* Apply mask after depthwise conv */
    if (mask) te_apply_mask(dw_out, mask, channels, T);

    /* LayerNorm: transpose [C, T] -> [T, C], norm, transpose back */
    float *transposed = malloc(CL * sizeof(float));
    for (int t = 0; t < T; t++)
        for (int c = 0; c < channels; c++)
            transposed[t * channels + c] = dw_out[c * T + t];

    st_layernorm(transposed, transposed,
                 blk->ln_weight ? blk->ln_weight->data : NULL,
                 blk->ln_bias ? blk->ln_bias->data : NULL,
                 T, channels);

    for (int t = 0; t < T; t++)
        for (int c = 0; c < channels; c++)
            dw_out[c * T + t] = transposed[t * channels + c];
    free(transposed);

    /* Pointwise up: [C, T] -> [intermediate, T] */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                intermediate, T, channels,
                1.0f, blk->pw_up_weight->data, channels, dw_out, T,
                0.0f, pw_up, T);
    if (blk->pw_up_bias) {
        for (int o = 0; o < intermediate; o++) {
            float b = blk->pw_up_bias->data[o];
            for (int t = 0; t < T; t++)
                pw_up[o * T + t] += b;
        }
    }

    /* GELU */
    st_gelu(pw_up, pw_up, IL);

    /* Pointwise down: [intermediate, T] -> [C, T] */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                channels, T, intermediate,
                1.0f, blk->pw_dn_weight->data, intermediate, pw_up, T,
                0.0f, pw_dn, T);
    if (blk->pw_dn_bias) {
        for (int o = 0; o < channels; o++) {
            float b = blk->pw_dn_bias->data[o];
            for (int t = 0; t < T; t++)
                pw_dn[o * T + t] += b;
        }
    }

    /* Gamma scaling + residual add */
    if (blk->gamma) {
        for (int c = 0; c < channels; c++) {
            float g = blk->gamma->data[c];
            for (int t = 0; t < T; t++)
                out[c * T + t] = in[c * T + t] + g * pw_dn[c * T + t];
        }
    } else {
        for (int i = 0; i < CL; i++)
            out[i] = in[i] + pw_dn[i];
    }

    /* Apply mask after residual */
    if (mask) te_apply_mask(out, mask, channels, T);

    free(dw_out);
    free(pw_up);
    free(pw_dn);
}

/*
 * Conv1d k=1 pointwise projection on channel-major data.
 * in: [in_ch, T], weight: [out_ch, in_ch, 1] or [out_ch, in_ch], bias: [out_ch]
 * out: [out_ch, T]
 */
static void te_conv1d_k1(float *out, const float *in,
                          const float *weight, const float *bias,
                          int in_ch, int out_ch, int T) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                out_ch, T, in_ch,
                1.0f, weight, in_ch, in, T,
                0.0f, out, T);
    if (bias) {
        for (int o = 0; o < out_ch; o++) {
            float b = bias[o];
            for (int t = 0; t < T; t++)
                out[o * T + t] += b;
        }
    }
}

/*
 * Text encoder self-attention with relative position bias.
 * x: [256, T] channel-major. Modified in-place (residual connection).
 * 4 heads, head_dim=64, window_size=9 for relative position bias.
 */
static void te_self_attn(float *x, int dim, int T,
                          const st_te_self_attn *sa, const float *mask) {
    if (!sa->conv_q_w || !sa->conv_k_w || !sa->conv_v_w || !sa->conv_o_w) return;

    int n_heads = 4;
    int head_dim = 64;
    int window_half = 4; /* window_size=9, half=4 */

    /* Save residual */
    float *residual = malloc(dim * T * sizeof(float));
    memcpy(residual, x, dim * T * sizeof(float));

    /* Apply mask to input */
    float *x_masked = malloc(dim * T * sizeof(float));
    memcpy(x_masked, x, dim * T * sizeof(float));
    if (mask) te_apply_mask(x_masked, mask, dim, T);

    /* Q, K, V projections: conv1d k=1 on [256, T] -> [256, T] */
    float *Q_raw = malloc(dim * T * sizeof(float));
    float *K_raw = malloc(dim * T * sizeof(float));
    float *V_raw = malloc(dim * T * sizeof(float));
    te_conv1d_k1(Q_raw, x_masked, sa->conv_q_w->data, sa->conv_q_b->data, dim, dim, T);
    te_conv1d_k1(K_raw, x_masked, sa->conv_k_w->data, sa->conv_k_b->data, dim, dim, T);
    te_conv1d_k1(V_raw, x_masked, sa->conv_v_w->data, sa->conv_v_b->data, dim, dim, T);
    free(x_masked);

    /* Reshape Q: [256, T] -> [4, 64, T] -> transpose to [4, T, 64] */
    float *Q = malloc(n_heads * T * head_dim * sizeof(float));
    float *V = malloc(n_heads * T * head_dim * sizeof(float));
    for (int h = 0; h < n_heads; h++)
        for (int t = 0; t < T; t++)
            for (int d = 0; d < head_dim; d++) {
                Q[h * T * head_dim + t * head_dim + d] = Q_raw[(h * head_dim + d) * T + t];
                V[h * T * head_dim + t * head_dim + d] = V_raw[(h * head_dim + d) * T + t];
            }

    /* K stays as [4, 64, T] for Q @ K = [4, T, 64] @ [4, 64, T] = [4, T, T] */
    /* But we need K in [4, 64, T] layout = K_raw is already [256, T] = [4*64, T] */
    float *K = K_raw; /* [4, 64, T] already in correct layout */

    float scale = 1.0f / sqrtf((float)head_dim);

    /* Compute scores: Q @ K = [4, T, T] and add relative position K bias */
    float *scores = malloc(n_heads * T * T * sizeof(float));

    for (int h = 0; h < n_heads; h++) {
        const float *qh = Q + h * T * head_dim;       /* [T, head_dim] */
        const float *kh = K + h * head_dim * T;       /* [head_dim, T] */

        /* scores[h] = (Q[h] * scale) @ K[h] = [T, head_dim] @ [head_dim, T] = [T, T] */
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    T, T, head_dim,
                    scale, qh, head_dim, kh, T,
                    0.0f, scores + h * T * T, T);

        /* Add relative position K bias (only within window) */
        if (sa->emb_rel_k) {
            const float *emb_k = sa->emb_rel_k->data; /* [1, 9, 64] -> [9, 64] */
            for (int q = 0; q < T; q++) {
                const float *q_vec = qh + q * head_dim; /* [head_dim] */
                int k_start = q - window_half;
                int k_end = q + window_half;
                if (k_start < 0) k_start = 0;
                if (k_end >= T) k_end = T - 1;
                for (int k_pos = k_start; k_pos <= k_end; k_pos++) {
                    int rel = k_pos - q;
                    int idx = rel + window_half; /* 0..8 */
                    const float *emb_vec = emb_k + idx * head_dim; /* [head_dim] */
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; d++)
                        dot += q_vec[d] * emb_vec[d];
                    scores[h * T * T + q * T + k_pos] += dot * scale;
                }
            }
        }

        /* Apply mask: set scores to -inf where mask==0 */
        if (mask) {
            for (int q = 0; q < T; q++) {
                for (int k_pos = 0; k_pos < T; k_pos++) {
                    if (mask[k_pos] == 0.0f) {
                        scores[h * T * T + q * T + k_pos] = -1e9f;
                    }
                }
            }
        }
    }

    /* Softmax over key dimension */
    st_softmax(scores, scores, n_heads * T, T);

    /* Attention output: attn @ V = [4, T, T] @ [4, T, 64] = [4, T, 64] */
    float *attn_out = malloc(n_heads * T * head_dim * sizeof(float));
    for (int h = 0; h < n_heads; h++) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    T, head_dim, T,
                    1.0f, scores + h * T * T, T,
                    V + h * T * head_dim, head_dim,
                    0.0f, attn_out + h * T * head_dim, head_dim);
    }

    /* Add relative position V bias: out += attn_weights @ rel_v_matrix (only within window) */
    if (sa->emb_rel_v) {
        const float *emb_v = sa->emb_rel_v->data; /* [9, 64] */
        for (int h = 0; h < n_heads; h++) {
            for (int q = 0; q < T; q++) {
                float *out_vec = attn_out + h * T * head_dim + q * head_dim;
                int k_start = q - window_half;
                int k_end = q + window_half;
                if (k_start < 0) k_start = 0;
                if (k_end >= T) k_end = T - 1;
                for (int k_pos = k_start; k_pos <= k_end; k_pos++) {
                    float w = scores[h * T * T + q * T + k_pos];
                    if (w == 0.0f) continue;
                    int rel = k_pos - q;
                    int idx = rel + window_half;
                    const float *emb_vec = emb_v + idx * head_dim;
                    for (int d = 0; d < head_dim; d++)
                        out_vec[d] += w * emb_vec[d];
                }
            }
        }
    }

    free(scores);
    free(Q);
    free(V);
    free(K_raw); /* K was aliased to K_raw */

    /* Reshape: [4, T, 64] -> transpose -> [4, 64, T] -> reshape -> [256, T] */
    float *out_reshaped = malloc(dim * T * sizeof(float));
    for (int h = 0; h < n_heads; h++)
        for (int t = 0; t < T; t++)
            for (int d = 0; d < head_dim; d++)
                out_reshaped[(h * head_dim + d) * T + t] =
                    attn_out[h * T * head_dim + t * head_dim + d];
    free(attn_out);

    /* Output projection: conv1d k=1 */
    float *proj = malloc(dim * T * sizeof(float));
    te_conv1d_k1(proj, out_reshaped, sa->conv_o_w->data, sa->conv_o_b->data, dim, dim, T);
    free(out_reshaped);

    /* Residual add */
    for (int i = 0; i < dim * T; i++)
        x[i] = residual[i] + proj[i];

    free(residual);
    free(proj);
    free(Q_raw);
}

/*
 * Text encoder LayerNorm on channel-major [C, T] data.
 * Transposes to [T, C], applies layernorm, transposes back.
 */
static void te_layernorm(float *x, const float *weight, const float *bias,
                          int channels, int T) {
    float *transposed = malloc(channels * T * sizeof(float));
    for (int t = 0; t < T; t++)
        for (int c = 0; c < channels; c++)
            transposed[t * channels + c] = x[c * T + t];

    st_layernorm(transposed, transposed, weight, bias, T, channels);

    for (int t = 0; t < T; t++)
        for (int c = 0; c < channels; c++)
            x[c * T + t] = transposed[t * channels + c];
    free(transposed);
}

/*
 * Text encoder FFN with ReLU (not GELU!).
 * x: [256, T] channel-major. Modified in-place (residual connection).
 */
static void te_ffn(float *x, int dim, int intermediate, int T,
                    const float *w1, const float *b1,
                    const float *w2, const float *b2,
                    const float *mask) {
    float *residual = malloc(dim * T * sizeof(float));
    memcpy(residual, x, dim * T * sizeof(float));

    /* Apply mask */
    float *x_masked = malloc(dim * T * sizeof(float));
    memcpy(x_masked, x, dim * T * sizeof(float));
    if (mask) te_apply_mask(x_masked, mask, dim, T);

    /* h = conv1d(x, w1, b1, k=1) -> [intermediate, T] */
    float *h = malloc(intermediate * T * sizeof(float));
    te_conv1d_k1(h, x_masked, w1, b1, dim, intermediate, T);
    free(x_masked);

    /* ReLU (not GELU!) */
    for (int i = 0; i < intermediate * T; i++)
        if (h[i] < 0.0f) h[i] = 0.0f;

    /* Apply mask to intermediate */
    if (mask) te_apply_mask(h, mask, intermediate, T);

    /* h = conv1d(h, w2, b2, k=1) -> [dim, T] */
    float *out = malloc(dim * T * sizeof(float));
    te_conv1d_k1(out, h, w2, b2, intermediate, dim, T);
    free(h);

    /* Apply mask */
    if (mask) te_apply_mask(out, mask, dim, T);

    /* Residual add */
    for (int i = 0; i < dim * T; i++)
        x[i] = residual[i] + out[i];

    free(residual);
    free(out);
}

/*
 * Text encoder cross-attention with tanh-keys (speech-prompted style).
 * text_enc: [T, 256] row-major. Modified in-place (residual connection).
 * style_key: [50, 256] (learned parameter), style_ttl: [50, 256] (voice style input).
 * 2 heads, head_dim=128.
 */
static void te_cross_attn_style(float *text_enc, int dim, int T,
                                 const float *style_key_data, const float *style_ttl_data,
                                 int S, /* style sequence length = 50 */
                                 const st_te_cross_attn *ca, const float *mask) {
    if (!ca->wq_w || !ca->wk_w || !ca->wv_w || !ca->wo_w) return;

    int n_heads = 2;
    int head_dim = 128;

    /* Q = text_enc @ W_query^T + bias: [T, 256] @ [256, 256] -> [T, 256] */
    float *Q_flat = malloc(T * dim * sizeof(float));
    st_linear(Q_flat, text_enc, ca->wq_w->data,
              ca->wq_b ? ca->wq_b->data : NULL, T, dim, dim);

    /* K = style_key @ W_key^T + bias: [S, 256] @ [256, 256] -> [S, 256] */
    float *K_flat = malloc(S * dim * sizeof(float));
    st_linear(K_flat, style_key_data, ca->wk_w->data,
              ca->wk_b ? ca->wk_b->data : NULL, S, dim, dim);

    /* V = style_ttl @ W_value^T + bias: [S, 256] @ [256, 256] -> [S, 256] */
    float *V_flat = malloc(S * dim * sizeof(float));
    st_linear(V_flat, style_ttl_data, ca->wv_w->data,
              ca->wv_b ? ca->wv_b->data : NULL, S, dim, dim);

    /* Split Q into 2 heads: [T, 256] -> [2, T, 128] */
    float *Q = malloc(n_heads * T * head_dim * sizeof(float));
    for (int t = 0; t < T; t++)
        for (int h = 0; h < n_heads; h++)
            for (int d = 0; d < head_dim; d++)
                Q[h * T * head_dim + t * head_dim + d] = Q_flat[t * dim + h * head_dim + d];
    free(Q_flat);

    /* Split K into 2 heads: [S, 256] -> [2, S, 128] then transpose to [2, 128, S] */
    float *K_t = malloc(n_heads * head_dim * S * sizeof(float));
    for (int s = 0; s < S; s++)
        for (int h = 0; h < n_heads; h++)
            for (int d = 0; d < head_dim; d++)
                K_t[h * head_dim * S + d * S + s] = K_flat[s * dim + h * head_dim + d];
    free(K_flat);

    /* K_tanh = tanh(K_t) */
    for (int i = 0; i < n_heads * head_dim * S; i++)
        K_t[i] = tanhf(K_t[i]);

    /* Split V into 2 heads: [S, 256] -> [2, S, 128] */
    float *V = malloc(n_heads * S * head_dim * sizeof(float));
    for (int s = 0; s < S; s++)
        for (int h = 0; h < n_heads; h++)
            for (int d = 0; d < head_dim; d++)
                V[h * S * head_dim + s * head_dim + d] = V_flat[s * dim + h * head_dim + d];
    free(V_flat);

    float scale = 1.0f / sqrtf((float)head_dim);

    /* scores = Q @ K_tanh / sqrt(128): [2, T, 128] @ [2, 128, S] -> [2, T, S] */
    float *scores = malloc(n_heads * T * S * sizeof(float));
    for (int h = 0; h < n_heads; h++) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    T, S, head_dim,
                    scale, Q + h * T * head_dim, head_dim,
                    K_t + h * head_dim * S, S,
                    0.0f, scores + h * T * S, S);
    }
    free(K_t);
    free(Q);

    /* Softmax over style dimension */
    st_softmax(scores, scores, n_heads * T, S);

    /* Apply mask: zero out attention for padded text positions */
    if (mask) {
        for (int h = 0; h < n_heads; h++)
            for (int t = 0; t < T; t++)
                if (mask[t] == 0.0f)
                    for (int s = 0; s < S; s++)
                        scores[h * T * S + t * S + s] = 0.0f;
    }

    /* out = attn @ V: [2, T, S] @ [2, S, 128] -> [2, T, 128] */
    float *attn_out = malloc(n_heads * T * head_dim * sizeof(float));
    for (int h = 0; h < n_heads; h++) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    T, head_dim, S,
                    1.0f, scores + h * T * S, S,
                    V + h * S * head_dim, head_dim,
                    0.0f, attn_out + h * T * head_dim, head_dim);
    }
    free(scores);
    free(V);

    /* Merge heads: [2, T, 128] -> [T, 256] */
    float *merged = malloc(T * dim * sizeof(float));
    for (int t = 0; t < T; t++)
        for (int h = 0; h < n_heads; h++)
            for (int d = 0; d < head_dim; d++)
                merged[t * dim + h * head_dim + d] =
                    attn_out[h * T * head_dim + t * head_dim + d];
    free(attn_out);

    /* Output projection: [T, 256] @ W_out^T + bias -> [T, 256] */
    float *proj = malloc(T * dim * sizeof(float));
    st_linear(proj, merged, ca->wo_w->data,
              ca->wo_b ? ca->wo_b->data : NULL, T, dim, dim);
    free(merged);

    /* Apply mask */
    if (mask) {
        for (int t = 0; t < T; t++)
            if (mask[t] == 0.0f)
                for (int d = 0; d < dim; d++)
                    proj[t * dim + d] = 0.0f;
    }

    /* Residual add */
    for (int i = 0; i < T * dim; i++)
        text_enc[i] += proj[i];

    free(proj);
}

/* Stage 3: Text encoding (CPU reference path) */
static st_tensor *stage_text_encode_cpu(st_ctx *ctx, const int64_t *text_ids,
                                        const float *text_mask, int text_len,
                                        const st_voice_style *style) {
    int dim = 256;
    int intermediate = 1024;
    int kernel = 5;
    int T = text_len;

    fprintf(stderr, "  Text encoder: dim=%d, T=%d\n", dim, T);

    /* ── Stage A: Character embedding -> [256, T] ── */
    float *x = calloc(dim * T, sizeof(float));
    if (ctx->te.char_emb) {
        for (int t = 0; t < T; t++) {
            int idx = (int)text_ids[t];
            if (idx >= 0 && idx < ctx->te.char_emb->shape[0]) {
                for (int d = 0; d < dim; d++)
                    x[d * T + t] = ctx->te.char_emb->data[idx * dim + d];
            }
        }
    }
    /* Apply mask */
    te_apply_mask(x, text_mask, dim, T);

    /* ── Stage B: 6 ConvNeXt blocks ── */
    float *x2 = malloc(dim * T * sizeof(float));
    for (int i = 0; i < 6; i++) {
        if (!ctx->te.enc_blocks[i].dw_weight) continue;
        int dil = ctx->te.enc_dilations[i];
        te_convnext(x2, x, &ctx->te.enc_blocks[i], dim, intermediate, T, kernel, dil, text_mask);
        float *tmp = x; x = x2; x2 = tmp;
    }
    free(x2);

    /* Save convnext output for skip connection */
    float *convnext_out = malloc(dim * T * sizeof(float));
    memcpy(convnext_out, x, dim * T * sizeof(float));

    /* ── Stage C: 4 Transformer layers ── */
    for (int layer = 0; layer < 4; layer++) {
        /* Self-attention with relative position bias */
        te_self_attn(x, dim, T, &ctx->te.sa_layers[layer], text_mask);

        /* LayerNorm (norm_layers_1) */
        if (ctx->te.norm1_w[layer])
            te_layernorm(x, ctx->te.norm1_w[layer]->data,
                         ctx->te.norm1_b[layer] ? ctx->te.norm1_b[layer]->data : NULL,
                         dim, T);

        /* FFN with ReLU */
        if (ctx->te.ffn_w1[layer])
            te_ffn(x, dim, intermediate, T,
                   ctx->te.ffn_w1[layer]->data,
                   ctx->te.ffn_b1[layer] ? ctx->te.ffn_b1[layer]->data : NULL,
                   ctx->te.ffn_w2[layer]->data,
                   ctx->te.ffn_b2[layer] ? ctx->te.ffn_b2[layer]->data : NULL,
                   text_mask);

        /* LayerNorm (norm_layers_2) */
        if (ctx->te.norm2_w[layer])
            te_layernorm(x, ctx->te.norm2_w[layer]->data,
                         ctx->te.norm2_b[layer] ? ctx->te.norm2_b[layer]->data : NULL,
                         dim, T);
    }

    /* Skip connection: x = x * mask + convnext_out */
    te_apply_mask(x, text_mask, dim, T);
    for (int i = 0; i < dim * T; i++)
        x[i] += convnext_out[i];
    te_apply_mask(x, text_mask, dim, T);
    free(convnext_out);

    /* ── Stage D: 2 Cross-Attention layers (speech-prompted) ── */
    /* Transpose x from [256, T] to [T, 256] for row-major per timestep */
    float *x_row = malloc(T * dim * sizeof(float));
    for (int t = 0; t < T; t++)
        for (int d = 0; d < dim; d++)
            x_row[t * dim + d] = x[d * T + t];

    /* Prepare style data: style_key [50, 256] and style_ttl [50, 256] */
    int S = 50; /* style sequence length */
    float *style_key_data = ctx->te.style_key ? ctx->te.style_key->data : NULL;
    float *style_ttl_data = style && style->style_ttl ? style->style_ttl->data : NULL;

    if (style_key_data && style_ttl_data) {
        /* 2 cross-attention layers */
        for (int layer = 0; layer < 2; layer++) {
            te_cross_attn_style(x_row, dim, T,
                                style_key_data, style_ttl_data, S,
                                &ctx->te.ca_layers[layer], text_mask);
        }

        /* Final LayerNorm */
        if (ctx->te.final_norm_w) {
            st_layernorm(x_row, x_row,
                         ctx->te.final_norm_w->data,
                         ctx->te.final_norm_b ? ctx->te.final_norm_b->data : NULL,
                         T, dim);
        }
    }

    /* Transpose back [T, 256] -> [256, T] */
    for (int t = 0; t < T; t++)
        for (int d = 0; d < dim; d++)
            x[d * T + t] = x_row[t * dim + d];
    free(x_row);

    /* Apply final mask */
    te_apply_mask(x, text_mask, dim, T);

    /* Return tensor [1, 256, T] */
    int64_t shape[] = { 1, dim, T };
    st_tensor *emb = st_tensor_alloc(3, shape);
    memcpy(emb->data, x, dim * T * sizeof(float));
    free(x);

    check_nan(emb->data, dim * T, "text_encoder_output");
    return emb;
}

/* Forward declaration for convnext_forward_v2 (defined below, after vocoder section) */
static void convnext_forward_v2(float *out, const float *in,
                                const st_convnext_block *blk,
                                int channels, int intermediate, int length,
                                int kernel);

/* ─── Denoiser Helpers (CPU, BLAS-accelerated) ────────────────── */

/*
 * Sinusoidal time embedding: t_scalar → [64] (32 sin + 32 cos interleaved)
 * Then MLP: linear(64→256) → GELU → linear(256→64) → time_emb [64]
 */
static void denoise_time_embed(float *time_emb, float t,
                                const st_vector_estimator *ve) {
    /* ONNX layout: angle = t * 1000 * exp(-log(10000) * i / 31), with the
     * 64-dim sinusoidal embedding stored as [sin(0..31), cos(0..31)]
     * (concatenated, not interleaved). */
    float sinusoidal[64];
    for (int i = 0; i < 32; i++) {
        float freq = expf(-logf(10000.0f) * (float)i / 31.0f);
        float angle = t * 1000.0f * freq;
        sinusoidal[i]      = sinf(angle);
        sinusoidal[32 + i] = cosf(angle);
    }

    /* MLP layer 0: [64] → [256] + bias, then GELU */
    float mlp0[256];
    if (ve->time_mlp0_w && ve->time_mlp0_b) {
        st_linear(mlp0, sinusoidal, ve->time_mlp0_w->data, ve->time_mlp0_b->data,
                  1, 64, 256);
        st_gelu(mlp0, mlp0, 256);
    } else {
        memset(mlp0, 0, sizeof(mlp0));
    }

    /* MLP layer 2: [256] → [64] + bias */
    if (ve->time_mlp2_w && ve->time_mlp2_b) {
        st_linear(time_emb, mlp0, ve->time_mlp2_w->data, ve->time_mlp2_b->data,
                  1, 256, 64);
    } else {
        memset(time_emb, 0, 64 * sizeof(float));
    }
}

/*
 * GQA-aware attention on CPU.
 * Q layout: [n_heads_q, seq_q, head_dim]
 * K layout: [n_heads_kv, seq_kv, head_dim]
 * V layout: [n_heads_kv, seq_kv, head_dim]
 * Out: [n_heads_q, seq_q, head_dim]
 *
 * For GQA: each KV head serves (n_heads_q / n_heads_kv) query heads.
 */
static void cpu_gqa_attention(float *out,
                              const float *Q, const float *K, const float *V,
                              int n_heads_q, int n_heads_kv, int head_dim,
                              int seq_q, int seq_kv) {
    float scale = 1.0f / sqrtf((float)head_dim);
    int kv_group = n_heads_q / n_heads_kv;
    float *scores = malloc(seq_q * seq_kv * sizeof(float));

    for (int hq = 0; hq < n_heads_q; hq++) {
        int hkv = hq / kv_group;
        const float *qh = Q + hq * seq_q * head_dim;
        const float *kh = K + hkv * seq_kv * head_dim;
        const float *vh = V + hkv * seq_kv * head_dim;
        float *oh = out + hq * seq_q * head_dim;

        /* scores = Q @ K^T * scale: [seq_q, seq_kv] */
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    seq_q, seq_kv, head_dim,
                    scale, qh, head_dim, kh, head_dim,
                    0.0f, scores, seq_kv);

        /* softmax each row */
        st_softmax(scores, scores, seq_q, seq_kv);

        /* out = scores @ V: [seq_q, head_dim] */
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    seq_q, head_dim, seq_kv,
                    1.0f, scores, seq_kv, vh, head_dim,
                    0.0f, oh, head_dim);
    }
    free(scores);
}

/*
 * Apply RoPE using precomputed theta [32] and increments [1000].
 * The ONNX model stores theta as frequencies and increments as position offsets.
 * RoPE angle for position s, dim d: angle = increments[s] * theta[d]
 * Applied to pairs (x[2d], x[2d+1]).
 *
 * x layout: [n_heads, seq, head_dim] — modified in-place.
 */
static void apply_rope_with_theta(float *x, int n_heads, int head_dim, int seq,
                                   const float *theta, const float *increments) {
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        for (int s = 0; s < seq; s++) {
            float pos = (increments && s < 1000) ? increments[s] : (float)s;
            float *xhs = x + h * seq * head_dim + s * head_dim;
            for (int d = 0; d < half; d++) {
                float angle = pos * theta[d];
                float cos_a = cosf(angle);
                float sin_a = sinf(angle);
                float x0 = xhs[2 * d];
                float x1 = xhs[2 * d + 1];
                xhs[2 * d]     = x0 * cos_a - x1 * sin_a;
                xhs[2 * d + 1] = x0 * sin_a + x1 * cos_a;
            }
        }
    }
}

/*
 * Self-attention forward pass for one denoiser super-block.
 * h is [512, L] (channel-major). Modified in-place (residual connection).
 *
 * GQA: 8 query heads, 4 KV heads, head_dim=64.
 * The actual K,V projection dim is determined by the weight shape.
 */
static void denoise_self_attn(float *h, int dim, int L,
                               const st_self_attn *sa) {
    if (!sa->wq_w || !sa->wk_w || !sa->wv_w || !sa->wo_w) return;

    int n_heads_q = 8;
    int head_dim = 64;
    /* Determine KV projection dimension from weight shape */
    int kv_dim = (int)sa->wk_w->shape[0];  /* [kv_dim, 512] */
    int n_heads_kv = kv_dim / head_dim;

    /* Determine bias sizes from actual tensor shapes */
    int qb_size = sa->wq_b ? (int)sa->wq_b->numel : 0;
    int kb_size = sa->wk_b ? (int)sa->wk_b->numel : 0;
    int vb_size = sa->wv_b ? (int)sa->wv_b->numel : 0;

    /* Transpose h: [512, L] → h_t [L, 512] */
    float *h_t = malloc(L * dim * sizeof(float));
    for (int t = 0; t < L; t++)
        for (int c = 0; c < dim; c++)
            h_t[t * dim + c] = h[c * L + t];

    /* LayerNorm: [L, 512] → h_norm [L, 512] */
    float *h_norm = malloc(L * dim * sizeof(float));
    st_layernorm(h_norm, h_t, sa->norm_w ? sa->norm_w->data : NULL,
                 sa->norm_b ? sa->norm_b->data : NULL, L, dim);

    /* Q = h_norm @ Wq^T + bq: [L, 512] @ [512, 512]^T → [L, 512] */
    float *Q_flat = malloc(L * n_heads_q * head_dim * sizeof(float));
    st_linear(Q_flat, h_norm, sa->wq_w->data,
              (qb_size == n_heads_q * head_dim) ? sa->wq_b->data : NULL,
              L, dim, n_heads_q * head_dim);
    /* If bias is larger than expected, add only the first n elements */
    if (sa->wq_b && qb_size > n_heads_q * head_dim) {
        for (int t = 0; t < L; t++)
            for (int d = 0; d < n_heads_q * head_dim; d++)
                Q_flat[t * n_heads_q * head_dim + d] += sa->wq_b->data[d];
    }

    /* K = h_norm @ Wk^T + bk: [L, 512] @ [512, kv_dim]^T → [L, kv_dim] */
    float *K_flat = malloc(L * kv_dim * sizeof(float));
    st_linear(K_flat, h_norm, sa->wk_w->data,
              (kb_size == kv_dim) ? sa->wk_b->data : NULL,
              L, dim, kv_dim);
    if (sa->wk_b && kb_size != kv_dim && kb_size > 0) {
        /* Bias shape mismatch — use min of actual bias size and kv_dim */
        int bk = kb_size < kv_dim ? kb_size : kv_dim;
        for (int t = 0; t < L; t++)
            for (int d = 0; d < bk; d++)
                K_flat[t * kv_dim + d] += sa->wk_b->data[d];
    }

    /* V = h_norm @ Wv^T + bv: [L, 512] @ [512, kv_dim]^T → [L, kv_dim] */
    float *V_flat = malloc(L * kv_dim * sizeof(float));
    st_linear(V_flat, h_norm, sa->wv_w->data,
              (vb_size == kv_dim) ? sa->wv_b->data : NULL,
              L, dim, kv_dim);
    if (sa->wv_b && vb_size != kv_dim && vb_size > 0) {
        int bv = vb_size < kv_dim ? vb_size : kv_dim;
        for (int t = 0; t < L; t++)
            for (int d = 0; d < bv; d++)
                V_flat[t * kv_dim + d] += sa->wv_b->data[d];
    }

    free(h_norm);

    /* Reshape Q from [L, n_heads_q * head_dim] → [n_heads_q, L, head_dim] */
    float *Q = malloc(n_heads_q * L * head_dim * sizeof(float));
    for (int t = 0; t < L; t++)
        for (int hq = 0; hq < n_heads_q; hq++)
            for (int d = 0; d < head_dim; d++)
                Q[hq * L * head_dim + t * head_dim + d] =
                    Q_flat[t * n_heads_q * head_dim + hq * head_dim + d];
    free(Q_flat);

    /* Reshape K from [L, n_heads_kv * head_dim] → [n_heads_kv, L, head_dim] */
    float *K = malloc(n_heads_kv * L * head_dim * sizeof(float));
    for (int t = 0; t < L; t++)
        for (int hk = 0; hk < n_heads_kv; hk++)
            for (int d = 0; d < head_dim; d++)
                K[hk * L * head_dim + t * head_dim + d] =
                    K_flat[t * kv_dim + hk * head_dim + d];
    free(K_flat);

    /* Reshape V from [L, n_heads_kv * head_dim] → [n_heads_kv, L, head_dim] */
    float *V = malloc(n_heads_kv * L * head_dim * sizeof(float));
    for (int t = 0; t < L; t++)
        for (int hk = 0; hk < n_heads_kv; hk++)
            for (int d = 0; d < head_dim; d++)
                V[hk * L * head_dim + t * head_dim + d] =
                    V_flat[t * kv_dim + hk * head_dim + d];
    free(V_flat);

    /* Apply RoPE to Q and K */
    if (sa->theta) {
        const float *theta_data = sa->theta->data;
        const float *inc_data = sa->increments ? sa->increments->data : NULL;
        apply_rope_with_theta(Q, n_heads_q, head_dim, L, theta_data, inc_data);
        apply_rope_with_theta(K, n_heads_kv, head_dim, L, theta_data, inc_data);
    }

    /* GQA attention: Q [n_heads_q, L, 64], K [n_heads_kv, L, 64], V [n_heads_kv, L, 64] */
    float *attn_out = malloc(n_heads_q * L * head_dim * sizeof(float));
    cpu_gqa_attention(attn_out, Q, K, V, n_heads_q, n_heads_kv, head_dim, L, L);
    free(Q); free(K); free(V);

    /* Reshape attn_out from [n_heads_q, L, head_dim] → [L, n_heads_q * head_dim] */
    float *attn_flat = malloc(L * dim * sizeof(float));
    for (int t = 0; t < L; t++)
        for (int hq = 0; hq < n_heads_q; hq++)
            for (int d = 0; d < head_dim; d++)
                attn_flat[t * dim + hq * head_dim + d] =
                    attn_out[hq * L * head_dim + t * head_dim + d];
    free(attn_out);

    /* Output projection: [L, 512] @ Wo^T + bo → [L, 512] */
    float *proj_out = malloc(L * dim * sizeof(float));
    st_linear(proj_out, attn_flat, sa->wo_w->data,
              sa->wo_b ? sa->wo_b->data : NULL, L, dim, dim);
    free(attn_flat);

    /* Residual: h_t = h_t + proj_out */
    for (int i = 0; i < L * dim; i++)
        h_t[i] += proj_out[i];
    free(proj_out);

    /* Transpose back: [L, 512] → [512, L] */
    for (int t = 0; t < L; t++)
        for (int c = 0; c < dim; c++)
            h[c * L + t] = h_t[t * dim + c];
    free(h_t);
}

/*
 * Cross-attention K/V cache for denoiser.
 * text_emb is constant across all denoising steps, so K and V projections
 * can be precomputed once and reused. This saves 8 GEMM calls per step
 * (4 super-blocks x K + V).
 */
typedef struct {
    float *K[4];       /* cached K per super-block: [n_heads_kv, T, head_dim] */
    float *V[4];       /* cached V per super-block: [n_heads_kv, T, head_dim] */
    int n_heads_kv;    /* number of KV heads (4) */
    int T;             /* text sequence length */
    int head_dim;      /* head dimension (64) */
} st_xattn_kv_cache;

/* Precompute K and V for all 4 cross-attention blocks from text_emb.
 * text_emb: [text_dim, T] (channel-major), ve: vector estimator with 4 super-blocks. */
static void xattn_kv_cache_init(st_xattn_kv_cache *cache,
                                const float *text_emb, int text_dim, int T,
                                const st_vector_estimator *ve) {
    cache->T = T;
    cache->head_dim = 64;
    cache->n_heads_kv = 0;

    /* Transpose text_emb once: [256, T] -> text_t [T, 256] */
    float *text_t = malloc(T * text_dim * sizeof(float));
    for (int t = 0; t < T; t++)
        for (int c = 0; c < text_dim; c++)
            text_t[t * text_dim + c] = text_emb[c * T + t];

    for (int sb = 0; sb < 4; sb++) {
        const st_cross_attn *ca = &ve->blocks[sb].cross_attn;
        if (!ca->wk_w || !ca->wv_w) {
            cache->K[sb] = NULL;
            cache->V[sb] = NULL;
            continue;
        }

        int kv_out_dim = (int)ca->wk_w->shape[1];  /* 256 */
        int head_dim = 64;
        int n_heads_kv = kv_out_dim / head_dim;     /* 4 */
        cache->n_heads_kv = n_heads_kv;

        /* K = text_t @ Wk + bk: [T, 256] @ [256, 256] -> [T, 256] */
        float *K_flat = malloc(T * kv_out_dim * sizeof(float));
        st_linear_onnx(K_flat, text_t, ca->wk_w->data,
                       ca->wk_b ? ca->wk_b->data : NULL, T, text_dim, kv_out_dim);

        /* V = text_t @ Wv + bv: [T, 256] @ [256, 256] -> [T, 256] */
        float *V_flat = malloc(T * kv_out_dim * sizeof(float));
        st_linear_onnx(V_flat, text_t, ca->wv_w->data,
                       ca->wv_b ? ca->wv_b->data : NULL, T, text_dim, kv_out_dim);

        /* Reshape K: [T, n_heads_kv*head_dim] -> [n_heads_kv, T, head_dim] */
        cache->K[sb] = malloc(n_heads_kv * T * head_dim * sizeof(float));
        for (int t = 0; t < T; t++)
            for (int hk = 0; hk < n_heads_kv; hk++)
                for (int d = 0; d < head_dim; d++)
                    cache->K[sb][hk * T * head_dim + t * head_dim + d] =
                        K_flat[t * kv_out_dim + hk * head_dim + d];
        free(K_flat);

        /* Reshape V: [T, n_heads_kv*head_dim] -> [n_heads_kv, T, head_dim] */
        cache->V[sb] = malloc(n_heads_kv * T * head_dim * sizeof(float));
        for (int t = 0; t < T; t++)
            for (int hk = 0; hk < n_heads_kv; hk++)
                for (int d = 0; d < head_dim; d++)
                    cache->V[sb][hk * T * head_dim + t * head_dim + d] =
                        V_flat[t * kv_out_dim + hk * head_dim + d];
        free(V_flat);
    }

    free(text_t);
}

/* Free cached K/V buffers. */
static void xattn_kv_cache_free(st_xattn_kv_cache *cache) {
    for (int i = 0; i < 4; i++) {
        free(cache->K[i]);
        free(cache->V[i]);
        cache->K[i] = NULL;
        cache->V[i] = NULL;
    }
}

/* ─── GPU Cross-Attention K/V Cache ───────────────────────────── */

typedef struct {
    st_tensor *K[4];       /* cached K per super-block: [n_heads_kv, T, head_dim] on GPU */
    st_tensor *V[4];       /* cached V per super-block: [n_heads_kv, T, head_dim] on GPU */
    int n_heads_kv;
    int T;
    int head_dim;
} st_xattn_kv_cache_gpu;

/* Precompute K and V for all 4 cross-attention blocks on GPU.
 * text_emb_gpu: [text_dim, T] channel-major GPU tensor. */
static void xattn_kv_cache_gpu_init(st_xattn_kv_cache_gpu *cache,
                                     st_metal_ctx *metal,
                                     const st_tensor *text_emb_gpu,
                                     int text_dim, int T,
                                     const st_vector_estimator *ve) {
    cache->T = T;
    cache->head_dim = 64;
    cache->n_heads_kv = 0;

    /* Transpose text_emb: [256, T] -> [T, 256] */
    int64_t tt_shape[] = { T, text_dim };
    st_tensor *text_t = st_metal_pool_get(metal, 2, tt_shape);
    st_metal_transpose(metal, text_t, text_emb_gpu, text_dim, T);

    for (int sb = 0; sb < 4; sb++) {
        const st_cross_attn *ca = &ve->blocks[sb].cross_attn;
        if (!ca->wk_w || !ca->wv_w) {
            cache->K[sb] = NULL;
            cache->V[sb] = NULL;
            continue;
        }

        int kv_out_dim = (int)ca->wk_w->shape[1];  /* 256 */
        int head_dim = 64;
        int n_heads_kv = kv_out_dim / head_dim;     /* 4 */
        cache->n_heads_kv = n_heads_kv;

        /* K = text_t @ Wk + bk: [T, 256] @ [256, 256] -> [T, 256] (ONNX weight) */
        int64_t kf_shape[] = { T, kv_out_dim };
        st_tensor *K_flat = st_metal_pool_get(metal, 2, kf_shape);
        st_metal_linear_onnx(metal, K_flat, text_t, ca->wk_w, ca->wk_b,
                             T, text_dim, kv_out_dim);

        /* V = text_t @ Wv + bv */
        st_tensor *V_flat = st_metal_pool_get(metal, 2, kf_shape);
        st_metal_linear_onnx(metal, V_flat, text_t, ca->wv_w, ca->wv_b,
                             T, text_dim, kv_out_dim);

        /* Reshape K: [T, n_kv*hd] -> [n_kv, T, hd] */
        int64_t kv_shape[] = { n_heads_kv, T, head_dim };
        cache->K[sb] = st_metal_alloc(metal, 3, kv_shape);
        st_metal_reshape_heads(metal, cache->K[sb], K_flat, T, n_heads_kv, head_dim);
        st_metal_pool_release(metal, K_flat);

        /* Reshape V: [T, n_kv*hd] -> [n_kv, T, hd] */
        cache->V[sb] = st_metal_alloc(metal, 3, kv_shape);
        st_metal_reshape_heads(metal, cache->V[sb], V_flat, T, n_heads_kv, head_dim);
        st_metal_pool_release(metal, V_flat);
    }

    st_metal_pool_release(metal, text_t);
}

static void xattn_kv_cache_gpu_free(st_xattn_kv_cache_gpu *cache) {
    for (int i = 0; i < 4; i++) {
        if (cache->K[i]) { st_metal_tensor_free(cache->K[i]); cache->K[i] = NULL; }
        if (cache->V[i]) { st_metal_tensor_free(cache->V[i]); cache->V[i] = NULL; }
    }
}

/*
 * Cross-attention forward pass for one denoiser super-block.
 * h is [512, L] (channel-major). Modified in-place (residual connection).
 * text_emb is [256, T] (channel-major).
 *
 * If cached_K and cached_V are non-NULL, they are used directly (already in
 * [n_heads_kv, T, head_dim] layout) instead of recomputing K/V from text_emb.
 *
 * 4 heads, head_dim=64.
 * Q: h -> [L, 256], K: text -> [T, 256], V: text -> [T, 256], out -> [L, 512]
 */
#ifdef ST_DEBUG
static int _cross_attn_dbg = 0;
#else
#define _cross_attn_dbg 0
#endif

static void denoise_cross_attn(float *h, int dim, int L,
                                const float *text_emb, int text_dim, int T,
                                const st_cross_attn *ca,
                                const float *cached_K, const float *cached_V) {
    if (!ca->wq_w || !ca->wk_w || !ca->wv_w || !ca->wo_w) return;

    /* ONNX weights are [in_features, out_features]:
     *   wq_w[512, 256]: Q maps 512→256 (4 heads × 64)
     *   wk_w[256, 256]: K maps 256→256 (4 heads × 64)
     *   wv_w[256, 256]: V maps 256→256 (4 heads × 64)
     *   wo_w[256, 512]: O maps 256→512 */
    int q_in_dim  = (int)ca->wq_w->shape[0];   /* 512 */
    int q_out_dim = (int)ca->wq_w->shape[1];   /* 256 */
    int kv_out_dim = (int)ca->wk_w->shape[1];  /* 256 */
    int wo_in_dim  = (int)ca->wo_w->shape[0];  /* 256 */
    int wo_out_dim = (int)ca->wo_w->shape[1];  /* 512 */
    int head_dim = 64;
    int n_heads = q_out_dim / head_dim;         /* 4 */
    int n_heads_kv = kv_out_dim / head_dim;     /* 4 */

    /* Transpose h: [512, L] → h_t [L, 512] */
    float *h_t = malloc(L * dim * sizeof(float));
    for (int t = 0; t < L; t++)
        for (int c = 0; c < dim; c++)
            h_t[t * dim + c] = h[c * L + t];

    /* LayerNorm: [L, 512] → h_norm [L, 512] */
    float *h_norm = malloc(L * dim * sizeof(float));
    st_layernorm(h_norm, h_t, ca->norm_w ? ca->norm_w->data : NULL,
                 ca->norm_b ? ca->norm_b->data : NULL, L, dim);

    if (_cross_attn_dbg) {
        check_nan(h_norm, L * dim, "  xattn_h_norm");
        check_nan((float*)text_emb, text_dim * T, "  xattn_text_emb");
        fprintf(stderr, "  xattn dims: q_out=%d kv_out=%d n_heads=%d wo_out=%d "
                "wq[%lld,%lld] wk[%lld,%lld] wo[%lld,%lld]\n",
                q_out_dim, kv_out_dim, n_heads, wo_out_dim,
                ca->wq_w->shape[0], ca->wq_w->shape[1],
                ca->wk_w->shape[0], ca->wk_w->shape[1],
                ca->wo_w->shape[0], ca->wo_w->shape[1]);
    }

    /* Q = h_norm @ Wq + bq: [L, 512] @ [512, 256] -> [L, 256] */
    float *Q_flat = malloc(L * q_out_dim * sizeof(float));
    st_linear_onnx(Q_flat, h_norm, ca->wq_w->data,
                   ca->wq_b ? ca->wq_b->data : NULL, L, q_in_dim, q_out_dim);
    free(h_norm);

    /* Reshape Q: [L, n_heads*head_dim] -> [n_heads, L, head_dim] */
    float *Q = malloc(n_heads * L * head_dim * sizeof(float));
    for (int t = 0; t < L; t++)
        for (int nh = 0; nh < n_heads; nh++)
            for (int d = 0; d < head_dim; d++)
                Q[nh * L * head_dim + t * head_dim + d] =
                    Q_flat[t * q_out_dim + nh * head_dim + d];
    free(Q_flat);

    /* Use cached K/V if available, otherwise compute from text_emb */
    float *K, *V;
    int kv_owned = 0;  /* whether we allocated K/V and must free them */

    if (cached_K && cached_V) {
        /* Cached K/V are already in [n_heads_kv, T, head_dim] layout */
        K = (float *)cached_K;
        V = (float *)cached_V;
    } else {
        /* Fallback: compute K/V from text_emb (uncached path) */
        kv_owned = 1;

        /* Transpose text_emb: [256, T] -> text_t [T, 256] */
        float *text_t = malloc(T * text_dim * sizeof(float));
        for (int t = 0; t < T; t++)
            for (int c = 0; c < text_dim; c++)
                text_t[t * text_dim + c] = text_emb[c * T + t];

        /* K = text_t @ Wk + bk: [T, 256] @ [256, 256] -> [T, 256] */
        float *K_flat = malloc(T * kv_out_dim * sizeof(float));
        st_linear_onnx(K_flat, text_t, ca->wk_w->data,
                       ca->wk_b ? ca->wk_b->data : NULL, T, text_dim, kv_out_dim);

        /* V = text_t @ Wv + bv: [T, 256] @ [256, 256] -> [T, 256] */
        float *V_flat = malloc(T * kv_out_dim * sizeof(float));
        st_linear_onnx(V_flat, text_t, ca->wv_w->data,
                       ca->wv_b ? ca->wv_b->data : NULL, T, text_dim, kv_out_dim);
        free(text_t);

        /* Reshape K: [T, n_heads_kv*head_dim] -> [n_heads_kv, T, head_dim] */
        K = malloc(n_heads_kv * T * head_dim * sizeof(float));
        for (int t = 0; t < T; t++)
            for (int hk = 0; hk < n_heads_kv; hk++)
                for (int d = 0; d < head_dim; d++)
                    K[hk * T * head_dim + t * head_dim + d] =
                        K_flat[t * kv_out_dim + hk * head_dim + d];
        free(K_flat);

        /* Reshape V: [T, n_heads_kv*head_dim] -> [n_heads_kv, T, head_dim] */
        V = malloc(n_heads_kv * T * head_dim * sizeof(float));
        for (int t = 0; t < T; t++)
            for (int hk = 0; hk < n_heads_kv; hk++)
                for (int d = 0; d < head_dim; d++)
                    V[hk * T * head_dim + t * head_dim + d] =
                        V_flat[t * kv_out_dim + hk * head_dim + d];
        free(V_flat);
    }

    if (_cross_attn_dbg) {
        check_nan(Q, n_heads * L * head_dim, "  xattn_Q");
        check_nan(K, n_heads_kv * T * head_dim, "  xattn_K");
        check_nan(V, n_heads_kv * T * head_dim, "  xattn_V");
    }

    /* Standard multi-head attention (n_heads == n_heads_kv here) */
    float *attn_out = malloc(n_heads * L * head_dim * sizeof(float));
    if (n_heads == n_heads_kv) {
        st_attention_forward(attn_out, Q, K, V, n_heads, head_dim, L, T);
    } else {
        cpu_gqa_attention(attn_out, Q, K, V, n_heads, n_heads_kv, head_dim, L, T);
    }
    if (_cross_attn_dbg) check_nan(attn_out, n_heads * L * head_dim, "  xattn_attn_out");
    free(Q);
    if (kv_owned) { free(K); free(V); }

    /* Reshape attn_out: [n_heads, L, head_dim] → [L, q_out_dim] */
    float *attn_flat = malloc(L * q_out_dim * sizeof(float));
    for (int t = 0; t < L; t++)
        for (int nh = 0; nh < n_heads; nh++)
            for (int d = 0; d < head_dim; d++)
                attn_flat[t * q_out_dim + nh * head_dim + d] =
                    attn_out[nh * L * head_dim + t * head_dim + d];
    free(attn_out);

    /* Output projection: [L, 256] @ Wo + bo: [L, 256] @ [256, 512] → [L, 512] */
    float *proj_out = malloc(L * wo_out_dim * sizeof(float));
    st_linear_onnx(proj_out, attn_flat, ca->wo_w->data,
                   ca->wo_b ? ca->wo_b->data : NULL, L, wo_in_dim, wo_out_dim);
    free(attn_flat);

    if (_cross_attn_dbg) check_nan(proj_out, L * wo_out_dim, "  xattn_proj_out");

    /* Residual: h_t = h_t + proj_out — both [L, 512] */
    for (int i = 0; i < L * dim; i++)
        h_t[i] += proj_out[i];
    free(proj_out);

    /* Transpose back: [L, 512] → [512, L] */
    for (int t = 0; t < L; t++)
        for (int c = 0; c < dim; c++)
            h[c * L + t] = h_t[t * dim + c];
    free(h_t);
}

/*
 * One denoiser step: predict velocity from x_t, timestep, and text_emb.
 * x_t: [latent_dim, L] (144, L)
 * text_emb: [text_dim, T] (256, T)
 * velocity_out: [latent_dim, L] — preallocated by caller
 */
static void denoise_step(float *velocity_out, const float *x_t,
                          int latent_dim, int L,
                          const float *text_emb, int text_dim, int T,
                          float t_cur, st_vector_estimator *ve,
                          const st_xattn_kv_cache *kv_cache) {
    int dim = 512;
    int intermediate = 2048;

    /* Step 1: Time embedding */
    float time_emb[64];
    denoise_time_embed(time_emb, t_cur, ve);

    /* Step 2: proj_in — conv1d k=1: [144, L] → [512, L] (no bias) */
    float *h = malloc(dim * L * sizeof(float));
    if (ve->proj_in_w) {
        /* proj_in_w is [512, 144, 1] — treat as [512, 144] matmul over L */
        st_conv1d_causal(h, x_t, ve->proj_in_w->data, NULL,
                         latent_dim, dim, L, 1, 1, 1);
    } else {
        memset(h, 0, dim * L * sizeof(float));
    }

    float *h2 = malloc(dim * L * sizeof(float));

    /* Step 3: 4 super-blocks */
    for (int sb = 0; sb < 4; sb++) {
        st_denoiser_superblock *blk = &ve->blocks[sb];

        /* 4x ConvNeXt at conv0 */
        for (int i = 0; i < 4; i++) {
            if (!blk->conv0[i].dw_weight) continue;
            int kw = (int)blk->conv0[i].dw_weight->shape[2];
            int inter = blk->conv0[i].pw_up_weight ?
                        (int)blk->conv0[i].pw_up_weight->shape[0] : intermediate;
            convnext_forward_v2(h2, h, &blk->conv0[i], dim, inter, L, kw);
            float *tmp = h; h = h2; h2 = tmp;
        }

        /* Time conditioning: t_proj = time_emb @ time_proj_w + time_proj_b → [512]
         * time_proj_w is ONNX MatMul weight [64, 512] (in=64, out=512) */
        if (blk->time_proj_w && blk->time_proj_b) {
            float t_proj[512];
            st_linear_onnx(t_proj, time_emb, blk->time_proj_w->data,
                           blk->time_proj_b->data, 1, 64, 512);
            /* Broadcast add: h[c, t] += t_proj[c] for all t */
            for (int c = 0; c < dim; c++) {
                float tc = t_proj[c];
                for (int t = 0; t < L; t++)
                    h[c * L + t] += tc;
            }
        }

        /* 1x ConvNeXt at conv2 */
        if (blk->conv2[0].dw_weight) {
            int kw = (int)blk->conv2[0].dw_weight->shape[2];
            int inter = blk->conv2[0].pw_up_weight ?
                        (int)blk->conv2[0].pw_up_weight->shape[0] : intermediate;
            convnext_forward_v2(h2, h, &blk->conv2[0], dim, inter, L, kw);
            float *tmp = h; h = h2; h2 = tmp;
        }

        /* Self-attention with RoPE and GQA */
        denoise_self_attn(h, dim, L, &blk->self_attn);

        /* 1x ConvNeXt at conv4 */
        if (blk->conv4[0].dw_weight) {
            int kw = (int)blk->conv4[0].dw_weight->shape[2];
            int inter = blk->conv4[0].pw_up_weight ?
                        (int)blk->conv4[0].pw_up_weight->shape[0] : intermediate;
            convnext_forward_v2(h2, h, &blk->conv4[0], dim, inter, L, kw);
            float *tmp = h; h = h2; h2 = tmp;
        }

        /* Cross-attention (text conditioning) — use cached K/V if available */
        denoise_cross_attn(h, dim, L, text_emb, text_dim, T, &blk->cross_attn,
                           kv_cache ? kv_cache->K[sb] : NULL,
                           kv_cache ? kv_cache->V[sb] : NULL);
    }

    /* Step 4: Final 4x ConvNeXt */
    for (int i = 0; i < 4; i++) {
        if (!ve->final_conv[i].dw_weight) continue;
        int kw = (int)ve->final_conv[i].dw_weight->shape[2];
        int inter = ve->final_conv[i].pw_up_weight ?
                    (int)ve->final_conv[i].pw_up_weight->shape[0] : intermediate;
        convnext_forward_v2(h2, h, &ve->final_conv[i], dim, inter, L, kw);
        float *tmp = h; h = h2; h2 = tmp;
    }

    free(h2);

    /* Step 5: proj_out — conv1d k=1: [512, L] → [144, L] (no bias) */
    if (ve->proj_out_w) {
        st_conv1d_causal(velocity_out, h, ve->proj_out_w->data, NULL,
                         dim, latent_dim, L, 1, 1, 1);
    } else {
        memset(velocity_out, 0, latent_dim * L * sizeof(float));
    }

    free(h);
}

/* Stage 4: Flow-matching denoising (real forward pass) */
static st_tensor *stage_denoise_cpu(st_ctx *ctx, float duration,
                                    const st_tensor *text_emb, int text_len,
                                    const st_voice_style *style,
                                    int steps) {
    int latent_dim = ctx->latent_dim * ctx->chunk_compress;  /* 144 */
    int wav_samples = (int)(duration * ctx->sample_rate);
    int chunk_size = ctx->base_chunk_size * ctx->chunk_compress;  /* 3072 */
    int latent_len = (wav_samples + chunk_size - 1) / chunk_size;

    /* Sample noisy latent: x ~ N(0, 1) */
    int64_t xt_shape[] = { 1, latent_dim, latent_len };
    st_tensor *xt = st_tensor_randn(3, xt_shape);

    int text_dim = (int)text_emb->shape[1];  /* 256 */
    (void)style;
    (void)flow_sigma;

    fprintf(stderr, "  Denoising: %d steps, latent [%d, %d], text [%d, %d]\n",
            steps, latent_dim, latent_len, text_dim, text_len);

    float *velocity = malloc(latent_dim * latent_len * sizeof(float));

    /* Precompute cross-attention K/V cache (text_emb is constant across steps) */
    st_xattn_kv_cache kv_cache;
    xattn_kv_cache_init(&kv_cache, text_emb->data, text_dim, text_len, &ctx->ve);

    for (int step = 0; step < steps; step++) {
        /* Match ONNX: time encoder receives t = current_step/total_step (0 → (steps-1)/steps),
         * and the update is x_t += (1/total_step) * velocity (positive). */
        float t_cur = (float)step / (float)steps;
        float t_next = (float)(step + 1) / (float)steps;
        float dt = 1.0f / (float)steps;

        /* Compute velocity field */
        denoise_step(velocity,
                     xt->data + 0,  /* skip batch dim in data (contiguous) */
                     latent_dim, latent_len,
                     text_emb->data + 0,
                     text_dim, text_len,
                     t_cur, &ctx->ve, &kv_cache);

        /* Flow matching update: x_t = x_t + dt * velocity */
        for (int64_t i = 0; i < xt->numel; i++) {
            xt->data[i] += dt * velocity[i];
        }

        {
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "denoise_cpu_velocity_step%d", step);
            check_nan(velocity, latent_dim * latent_len, lbl);
            snprintf(lbl, sizeof(lbl), "denoise_cpu_xt_step%d", step);
            check_nan(xt->data, (int)xt->numel, lbl);
        }
        fprintf(stderr, "    step %d/%d  t=%.3f→%.3f\n", step + 1, steps, t_cur, t_next);
    }

    xattn_kv_cache_free(&kv_cache);
    free(velocity);
    return xt;
}

/* ConvNeXt forward with gamma residual scaling (for vocoder blocks). */
static void convnext_forward_v2(float *out, const float *in,
                                const st_convnext_block *blk,
                                int channels, int intermediate, int length,
                                int kernel) {
    int CL = channels * length;
    int IL = intermediate * length;
    float *dw_out = malloc(CL * sizeof(float));
    float *pw_up = malloc(IL * sizeof(float));
    float *pw_dn = malloc(CL * sizeof(float));

    /* Depthwise conv1d: groups=channels, dilation=1, causal edge padding */
    st_conv1d_causal(dw_out, in, blk->dw_weight->data, blk->dw_bias->data,
                     channels, channels, length, kernel, 1, channels);

    /* LayerNorm: transpose [C, L] → [L, C], norm, transpose back */
    float *transposed = malloc(CL * sizeof(float));
    for (int t = 0; t < length; t++)
        for (int c = 0; c < channels; c++)
            transposed[t * channels + c] = dw_out[c * length + t];

    st_layernorm(transposed, transposed,
                 blk->ln_weight->data, blk->ln_bias->data,
                 length, channels);

    for (int t = 0; t < length; t++)
        for (int c = 0; c < channels; c++)
            dw_out[c * length + t] = transposed[t * channels + c];
    free(transposed);

    /* Pointwise up: [C, L] → [intermediate, L] via 1x1 conv = matmul per-timestep.
     * Weight is [intermediate, channels, 1] = [intermediate, channels]. */
    memset(pw_up, 0, IL * sizeof(float));
    for (int o = 0; o < intermediate; o++) {
        float b = blk->pw_up_bias->data[o];
        for (int t = 0; t < length; t++) pw_up[o * length + t] = b;
        for (int c = 0; c < channels; c++) {
            float w = blk->pw_up_weight->data[o * channels + c];
            for (int t = 0; t < length; t++)
                pw_up[o * length + t] += w * dw_out[c * length + t];
        }
    }

    /* GELU */
    st_gelu(pw_up, pw_up, IL);

    /* Pointwise down: [intermediate, L] → [C, L] */
    memset(pw_dn, 0, CL * sizeof(float));
    for (int o = 0; o < channels; o++) {
        float b = blk->pw_dn_bias->data[o];
        for (int t = 0; t < length; t++) pw_dn[o * length + t] = b;
        for (int c = 0; c < intermediate; c++) {
            float w = blk->pw_dn_weight->data[o * intermediate + c];
            for (int t = 0; t < length; t++)
                pw_dn[o * length + t] += w * pw_up[c * length + t];
        }
    }

    /* Residual add with optional gamma scaling */
    if (blk->gamma) {
        for (int c = 0; c < channels; c++) {
            float g = blk->gamma->data[c];
            for (int t = 0; t < length; t++)
                out[c * length + t] = in[c * length + t] + g * pw_dn[c * length + t];
        }
    } else {
        for (int i = 0; i < CL; i++)
            out[i] = in[i] + pw_dn[i];
    }

    free(dw_out);
    free(pw_up);
    free(pw_dn);
}

/* PReLU activation: y = x if x > 0, else y = alpha * x */
static void prelu(float *out, const float *in, float alpha, int n) {
    for (int i = 0; i < n; i++)
        out[i] = in[i] > 0 ? in[i] : alpha * in[i];
}

/* Stage 5: Vocoder — latent → waveform */
static st_tensor *stage_vocoder_cpu(st_ctx *ctx, const st_tensor *latent) {
    int latent_ch = (int)latent->shape[1];   /* 144 */
    int latent_len = (int)latent->shape[2];  /* 28 */
    int decomp_ch = ctx->latent_dim;         /* 24 */
    int decomp_factor = ctx->chunk_compress;  /* 6 */
    int decomp_len = latent_len * decomp_factor; /* 168 */
    int dim = 512;
    int intermediate = 2048;

    fprintf(stderr, "  Vocoder: latent [%d, %d]", latent_ch, latent_len);

    /* Step 1: Divide by normalizer scale (ONNX: latent / scale) */
    float *x = malloc(latent_ch * latent_len * sizeof(float));
    float norm_scale = ctx->voc.normalizer_scale ?
                       ctx->voc.normalizer_scale->data[0] : 0.25f;
    for (int i = 0; i < latent_ch * latent_len; i++)
        x[i] = latent->data[i] / norm_scale;

    /* Step 2: Chunk decompress — reshape [144, 28] → [24, 6, 28] → transpose → [24, 28, 6] → [24, 168].
     * ONNX: Reshape [1,144,28] → [1,24,6,28], Transpose [0,1,3,2] → [1,24,28,6], Reshape → [1,24,168] */
    float *decomp = malloc(decomp_ch * decomp_len * sizeof(float));
    for (int c = 0; c < decomp_ch; c++) {
        for (int t = 0; t < latent_len; t++) {
            for (int f = 0; f < decomp_factor; f++) {
                decomp[c * decomp_len + t * decomp_factor + f] =
                    x[(c * decomp_factor + f) * latent_len + t];
            }
        }
    }
    free(x);

    /* Step 3: Denormalize AFTER decompress (ONNX: x * latent_std + latent_mean, per 24 channels) */
    if (ctx->voc.latent_mean && ctx->voc.latent_std) {
        for (int c = 0; c < decomp_ch; c++) {
            float mean = ctx->voc.latent_mean->data[c];
            float std  = ctx->voc.latent_std->data[c];
            for (int t = 0; t < decomp_len; t++)
                decomp[c * decomp_len + t] = decomp[c * decomp_len + t] * std + mean;
        }
    }

    /* Step 4: proj_in conv1d: [24, 168] → [512, 168], kernel=7, causal edge padding */
    float *h = malloc(dim * decomp_len * sizeof(float));
    if (ctx->voc.proj_in_w) {
        st_conv1d_causal(h, decomp, ctx->voc.proj_in_w->data,
                         ctx->voc.proj_in_b ? ctx->voc.proj_in_b->data : NULL,
                         decomp_ch, dim, decomp_len, 7, 1, 1);
    } else {
        memset(h, 0, dim * decomp_len * sizeof(float));
    }
    free(decomp);

    /* Step 5: 10x ConvNeXt decoder blocks */
    float *h2 = malloc(dim * decomp_len * sizeof(float));
    for (int i = 0; i < 10; i++) {
        if (!ctx->voc.dec_blocks[i].dw_weight) {
            fprintf(stderr, "\n  Warning: vocoder block %d weights missing\n", i);
            continue;
        }
        convnext_forward_v2(h2, h, &ctx->voc.dec_blocks[i],
                            dim, intermediate, decomp_len, 7);
        float *tmp = h; h = h2; h2 = tmp;
    }
    free(h2);

    /* Step 6: Final batchnorm */
    if (ctx->voc.final_bn_w) {
        float *bn_out = malloc(dim * decomp_len * sizeof(float));
        st_batchnorm(bn_out, h, ctx->voc.final_bn_w->data,
                     ctx->voc.final_bn_b->data,
                     ctx->voc.final_bn_mean->data,
                     ctx->voc.final_bn_var->data,
                     dim, decomp_len, 1e-5f);
        memcpy(h, bn_out, dim * decomp_len * sizeof(float));
        free(bn_out);
    }

    /* Step 7: Head — conv 512→2048 k=3, PReLU, conv 2048→512 k=1 */
    if (ctx->voc.head_w1) {
        float *head1 = malloc(intermediate * decomp_len * sizeof(float));
        st_conv1d_causal(head1, h, ctx->voc.head_w1->data, ctx->voc.head_b1->data,
                         dim, intermediate, decomp_len, 3, 1, 1);

        float alpha = ctx->voc.head_prelu_alpha ?
                      ctx->voc.head_prelu_alpha->data[0] : 0.01f;
        prelu(head1, head1, alpha, intermediate * decomp_len);

        /* conv 2048→512 k=1 (no bias) — k=1 means no padding needed */
        st_conv1d(h, head1, ctx->voc.head_w2->data, NULL,
                  intermediate, dim, decomp_len, 1, 1, 1);
        free(head1);
    }

    /* Step 8: Reshape [512, 168] → [86016] */
    int n_samples = dim * decomp_len;
    int64_t wav_shape[] = { 1, n_samples };
    st_tensor *wav = st_tensor_alloc(2, wav_shape);

    /* Flatten: the output is [512, 168] but we need time-first order
     * [t0_ch0..t0_ch511, t1_ch0..t1_ch511, ...] = transpose then flatten */
    for (int t = 0; t < decomp_len; t++) {
        for (int c = 0; c < dim; c++) {
            wav->data[t * dim + c] = h[c * decomp_len + t];
        }
    }
    free(h);

    fprintf(stderr, " → %d samples (%.2fs)\n",
            n_samples, (float)n_samples / ctx->sample_rate);

    return wav;
}

/* ─── GPU ConvNeXt Block Forward ──────────────────────────────── */

/*
 * ConvNeXt block on Metal GPU:
 *   residual = x
 *   x = depthwise_causal_conv1d(x)
 *   x = transpose → layernorm → transpose
 *   x = pointwise_up (k=1 causal conv)
 *   x = gelu(x)
 *   x = pointwise_down (k=1 causal conv)
 *   x = gamma * x  (optional)
 *   x = residual + x
 *
 * All weight tensors must already be uploaded to Metal (metal_buf set).
 * Scratch tensors are allocated as Metal shared-memory tensors.
 */
#ifdef ST_DEBUG
static int _convnext_gpu_dbg = 0;  /* set to 1 to enable per-substep NaN checks */
#else
#define _convnext_gpu_dbg 0
#endif

static void convnext_forward_gpu(st_metal_ctx *metal,
                                 st_tensor *out, const st_tensor *in,
                                 const st_convnext_block *blk,
                                 int channels, int intermediate, int length,
                                 int kernel) {
    int CL = channels * length;
    int IL = intermediate * length;

    /* Allocate GPU scratch buffers from pool */
    int64_t cl_shape[] = { channels, length };
    int64_t il_shape[] = { intermediate, length };
    int64_t lc_shape[] = { length, channels };

    st_tensor *dw_out = st_metal_pool_get(metal, 2, cl_shape);
    st_tensor *transposed = st_metal_pool_get(metal, 2, lc_shape);
    st_tensor *transposed2 = st_metal_pool_get(metal, 2, lc_shape);
    st_tensor *pw_up = st_metal_pool_get(metal, 2, il_shape);
    st_tensor *pw_dn = st_metal_pool_get(metal, 2, cl_shape);

    /* 1. Depthwise causal conv1d: groups=channels */
    st_metal_conv1d_causal(metal, dw_out, in,
                           blk->dw_weight, blk->dw_bias,
                           channels, channels, length, kernel, 1, channels);

    /* 2. LayerNorm: transpose [C, L] → [L, C], norm, transpose back.
     * All on GPU — no CPU sync needed. */

    if (_convnext_gpu_dbg) {
        st_metal_sync(metal);
        check_nan(dw_out->data, CL, "  cnx_dw_out");
    }

    /* GPU transpose [C, L] → [L, C] */
    st_metal_transpose(metal, transposed, dw_out, channels, length);

    if (_convnext_gpu_dbg) {
        st_metal_sync(metal);
        check_nan(transposed->data, CL, "  cnx_pre_ln");
    }

    /* LayerNorm on GPU: [L, C] normalized over C dimension */
    st_metal_layernorm(metal, transposed2, transposed,
                       blk->ln_weight, blk->ln_bias,
                       length, channels);

    if (_convnext_gpu_dbg) {
        st_metal_sync(metal);
        check_nan(transposed2->data, CL, "  cnx_post_ln");
    }

    /* GPU transpose back [L, C] → [C, L] */
    st_metal_transpose(metal, dw_out, transposed2, length, channels);

    /* 3. Pointwise up: [C, L] → [intermediate, L] via k=1 causal conv */
    st_metal_conv1d_causal(metal, pw_up, dw_out,
                           blk->pw_up_weight, blk->pw_up_bias,
                           channels, intermediate, length, 1, 1, 1);

    if (_convnext_gpu_dbg) {
        st_metal_sync(metal);
        check_nan(pw_up->data, IL, "  cnx_pre_gelu");
        /* Save pre-GELU values for comparison */
        float *pre_gelu_copy = malloc(IL * sizeof(float));
        memcpy(pre_gelu_copy, pw_up->data, IL * sizeof(float));

        /* Run GPU GELU */
        st_metal_gelu(metal, pw_up, pw_up, IL);
        st_metal_sync(metal);
        int gelu_nans = check_nan(pw_up->data, IL, "  cnx_post_gelu(GPU)");

        if (gelu_nans > 0) {
            /* Run CPU GELU on same input for comparison */
            float *cpu_gelu = malloc(IL * sizeof(float));
            st_gelu(cpu_gelu, pre_gelu_copy, IL);
            int cpu_nans = check_nan(cpu_gelu, IL, "  cnx_post_gelu(CPU)");

            /* Print first few NaN positions and their input values */
            int printed = 0;
            for (int i = 0; i < IL && printed < 10; i++) {
                if (isnan(pw_up->data[i]) && !isnan(cpu_gelu[i])) {
                    fprintf(stderr, "  GELU GPU-only NaN at [%d]: input=%.6g, gpu=NaN, cpu=%.6g\n",
                            i, pre_gelu_copy[i], cpu_gelu[i]);
                    printed++;
                } else if (isnan(pw_up->data[i]) && isnan(cpu_gelu[i])) {
                    fprintf(stderr, "  GELU both NaN at [%d]: input=%.6g\n", i, pre_gelu_copy[i]);
                    printed++;
                }
            }
            if (cpu_nans == 0) {
                fprintf(stderr, "  ==> GPU GELU produces NaN but CPU GELU doesn't! GPU kernel bug.\n");
                /* Use CPU results instead */
                memcpy(pw_up->data, cpu_gelu, IL * sizeof(float));
            }
            free(cpu_gelu);
        }
        free(pre_gelu_copy);
    } else {
        /* 4. GELU in-place */
        st_metal_gelu(metal, pw_up, pw_up, IL);
    }

    /* 5. Pointwise down: [intermediate, L] → [C, L] */
    st_metal_conv1d_causal(metal, pw_dn, pw_up,
                           blk->pw_dn_weight, blk->pw_dn_bias,
                           intermediate, channels, length, 1, 1, 1);

    /* 6. Optional gamma scaling */
    if (blk->gamma) {
        st_metal_scale_channels(metal, pw_dn, pw_dn, blk->gamma, channels, length);
    }

    if (_convnext_gpu_dbg) {
        st_metal_sync(metal);
        check_nan(pw_dn->data, CL, "  cnx_pw_dn");
    }

    /* 7. Residual add: out = in + pw_dn */
    st_metal_add(metal, out, in, pw_dn, CL);

    if (_convnext_gpu_dbg) {
        st_metal_sync(metal);
        check_nan(out->data, CL, "  cnx_out");
    }

    st_metal_pool_release(metal, dw_out);
    st_metal_pool_release(metal, transposed);
    st_metal_pool_release(metal, transposed2);
    st_metal_pool_release(metal, pw_up);
    st_metal_pool_release(metal, pw_dn);
}

/* ─── GPU Vocoder Pipeline ────────────────────────────────────── */

/*
 * Upload all vocoder weight tensors to Metal shared memory.
 * Safe to call multiple times (skips already-uploaded tensors).
 */
static void vocoder_upload_weights(st_metal_ctx *metal, st_vocoder *voc) {
    if (voc->latent_mean)  st_metal_upload(metal, voc->latent_mean);
    if (voc->latent_std)   st_metal_upload(metal, voc->latent_std);
    if (voc->proj_in_w)    st_metal_upload(metal, voc->proj_in_w);
    if (voc->proj_in_b)    st_metal_upload(metal, voc->proj_in_b);

    for (int i = 0; i < 10; i++) {
        st_convnext_block *blk = &voc->dec_blocks[i];
        if (blk->dw_weight)    st_metal_upload(metal, blk->dw_weight);
        if (blk->dw_bias)      st_metal_upload(metal, blk->dw_bias);
        if (blk->ln_weight)    st_metal_upload(metal, blk->ln_weight);
        if (blk->ln_bias)      st_metal_upload(metal, blk->ln_bias);
        if (blk->pw_up_weight) st_metal_upload(metal, blk->pw_up_weight);
        if (blk->pw_up_bias)   st_metal_upload(metal, blk->pw_up_bias);
        if (blk->pw_dn_weight) st_metal_upload(metal, blk->pw_dn_weight);
        if (blk->pw_dn_bias)   st_metal_upload(metal, blk->pw_dn_bias);
        if (blk->gamma)        st_metal_upload(metal, blk->gamma);
    }

    if (voc->final_bn_w)    st_metal_upload(metal, voc->final_bn_w);
    if (voc->final_bn_b)    st_metal_upload(metal, voc->final_bn_b);
    if (voc->final_bn_mean) st_metal_upload(metal, voc->final_bn_mean);
    if (voc->final_bn_var)  st_metal_upload(metal, voc->final_bn_var);

    if (voc->head_w1)           st_metal_upload(metal, voc->head_w1);
    if (voc->head_b1)           st_metal_upload(metal, voc->head_b1);
    if (voc->head_prelu_alpha)  st_metal_upload(metal, voc->head_prelu_alpha);
    if (voc->head_w2)           st_metal_upload(metal, voc->head_w2);
}

/* Stage 5 GPU: Vocoder — latent → waveform (Metal accelerated) */
static st_tensor *stage_vocoder_gpu(st_ctx *ctx, const st_tensor *latent) {
    st_metal_ctx *metal = (st_metal_ctx *)ctx->metal;
    int latent_ch = (int)latent->shape[1];    /* 144 */
    int latent_len = (int)latent->shape[2];   /* 28 */
    int decomp_ch = ctx->latent_dim;          /* 24 */
    int decomp_factor = ctx->chunk_compress;  /* 6 */
    int decomp_len = latent_len * decomp_factor; /* 168 */
    int dim = 512;
    int intermediate = 2048;

    fprintf(stderr, "  Vocoder (GPU): latent [%d, %d]", latent_ch, latent_len);

    /* Upload vocoder weights (idempotent) */
    vocoder_upload_weights(metal, &ctx->voc);

    /* Steps 1-3 run on CPU: divide by normalizer, chunk decompress, denormalize.
     * These are simple element-wise ops on small tensors. */

    /* Step 1: Divide by normalizer scale */
    float *x = malloc(latent_ch * latent_len * sizeof(float));
    float norm_scale = ctx->voc.normalizer_scale ?
                       ctx->voc.normalizer_scale->data[0] : 0.25f;
    for (int i = 0; i < latent_ch * latent_len; i++)
        x[i] = latent->data[i] / norm_scale;

    /* Step 2: Chunk decompress — reshape [144, 28] → [24, 168] */
    float *decomp_cpu = malloc(decomp_ch * decomp_len * sizeof(float));
    for (int c = 0; c < decomp_ch; c++) {
        for (int t = 0; t < latent_len; t++) {
            for (int f = 0; f < decomp_factor; f++) {
                decomp_cpu[c * decomp_len + t * decomp_factor + f] =
                    x[(c * decomp_factor + f) * latent_len + t];
            }
        }
    }
    free(x);

    /* Step 3: Denormalize */
    if (ctx->voc.latent_mean && ctx->voc.latent_std) {
        for (int c = 0; c < decomp_ch; c++) {
            float mean = ctx->voc.latent_mean->data[c];
            float std  = ctx->voc.latent_std->data[c];
            for (int t = 0; t < decomp_len; t++)
                decomp_cpu[c * decomp_len + t] = decomp_cpu[c * decomp_len + t] * std + mean;
        }
    }

    /* Create GPU tensor from decomp data */
    int64_t decomp_shape[] = { decomp_ch, decomp_len };
    st_tensor *decomp = st_tensor_from_data(decomp_cpu, 2, decomp_shape);
    st_metal_upload(metal, decomp);

    /* Step 4: proj_in conv1d: [24, L] → [512, L], kernel=7, causal */
    int64_t h_shape[] = { dim, decomp_len };
    st_tensor *h = st_metal_pool_get(metal, 2, h_shape);

    /* Batch all GPU dispatches into a single encoder to eliminate per-dispatch barriers */
    st_metal_batch_begin(metal);

    if (ctx->voc.proj_in_w) {
        st_metal_conv1d_causal(metal, h, decomp,
                               ctx->voc.proj_in_w, ctx->voc.proj_in_b,
                               decomp_ch, dim, decomp_len, 7, 1, 1);
    }
    st_tensor_free(decomp);

    /* Step 5: 10x ConvNeXt decoder blocks */
    st_tensor *h2 = st_metal_pool_get(metal, 2, h_shape);
    for (int i = 0; i < 10; i++) {
        if (!ctx->voc.dec_blocks[i].dw_weight) {
            fprintf(stderr, "\n  Warning: vocoder block %d weights missing\n", i);
            continue;
        }
        convnext_forward_gpu(metal, h2, h, &ctx->voc.dec_blocks[i],
                             dim, intermediate, decomp_len, 7);
        /* Swap h and h2 for ping-pong buffering */
        st_tensor *tmp = h; h = h2; h2 = tmp;
    }
    st_metal_pool_release(metal, h2);

    /* Step 6: Final batchnorm */
    if (ctx->voc.final_bn_w) {
        st_tensor *bn_out = st_metal_pool_get(metal, 2, h_shape);
        st_metal_batchnorm(metal, bn_out, h,
                           ctx->voc.final_bn_w, ctx->voc.final_bn_b,
                           ctx->voc.final_bn_mean, ctx->voc.final_bn_var,
                           dim, decomp_len, 1e-5f);
        st_metal_pool_release(metal, h);
        h = bn_out;
    }

    /* Step 7: Head — conv 512→2048 k=3, PReLU, conv 2048→512 k=1 */
    if (ctx->voc.head_w1) {
        int64_t head_shape[] = { intermediate, decomp_len };
        st_tensor *head1 = st_metal_pool_get(metal, 2, head_shape);

        st_metal_conv1d_causal(metal, head1, h,
                               ctx->voc.head_w1, ctx->voc.head_b1,
                               dim, intermediate, decomp_len, 3, 1, 1);

        st_metal_prelu(metal, head1, head1,
                       ctx->voc.head_prelu_alpha,
                       intermediate, decomp_len);

        /* conv 2048→512 k=1 — k=1 means causal and non-causal are identical */
        st_metal_conv1d(metal, h, head1,
                        ctx->voc.head_w2, NULL,
                        intermediate, dim, decomp_len, 1, 1, 1);
        st_metal_pool_release(metal, head1);
    }

    /* End batch and sync all GPU work before reading results */
    st_metal_batch_end(metal);
    st_metal_sync(metal);

    /* Step 8: Reshape [512, 168] → [86016] (transpose + flatten on CPU) */
    int n_samples = dim * decomp_len;
    int64_t wav_shape[] = { 1, n_samples };
    st_tensor *wav = st_tensor_alloc(2, wav_shape);

    for (int t = 0; t < decomp_len; t++) {
        for (int c = 0; c < dim; c++) {
            wav->data[t * dim + c] = h->data[c * decomp_len + t];
        }
    }
    st_metal_pool_release(metal, h);

    fprintf(stderr, " → %d samples (%.2fs)\n",
            n_samples, (float)n_samples / ctx->sample_rate);

    return wav;
}

/* ─── GPU Denoiser Pipeline ────────────────────────────────────── */

/*
 * Upload all denoiser weight tensors to Metal shared memory.
 * Safe to call multiple times (skips already-uploaded tensors).
 */
static void denoiser_upload_weights(st_metal_ctx *metal, st_vector_estimator *ve) {
    if (ve->proj_in_w)   st_metal_upload(metal, ve->proj_in_w);
    if (ve->proj_out_w)  st_metal_upload(metal, ve->proj_out_w);

    if (ve->time_mlp0_w) st_metal_upload(metal, ve->time_mlp0_w);
    if (ve->time_mlp0_b) st_metal_upload(metal, ve->time_mlp0_b);
    if (ve->time_mlp2_w) st_metal_upload(metal, ve->time_mlp2_w);
    if (ve->time_mlp2_b) st_metal_upload(metal, ve->time_mlp2_b);

    for (int sb = 0; sb < 4; sb++) {
        st_denoiser_superblock *blk = &ve->blocks[sb];

        /* 4x conv0 ConvNeXt blocks */
        for (int i = 0; i < 4; i++) {
            st_convnext_block *cn = &blk->conv0[i];
            if (cn->dw_weight)    st_metal_upload(metal, cn->dw_weight);
            if (cn->dw_bias)      st_metal_upload(metal, cn->dw_bias);
            if (cn->ln_weight)    st_metal_upload(metal, cn->ln_weight);
            if (cn->ln_bias)      st_metal_upload(metal, cn->ln_bias);
            if (cn->pw_up_weight) st_metal_upload(metal, cn->pw_up_weight);
            if (cn->pw_up_bias)   st_metal_upload(metal, cn->pw_up_bias);
            if (cn->pw_dn_weight) st_metal_upload(metal, cn->pw_dn_weight);
            if (cn->pw_dn_bias)   st_metal_upload(metal, cn->pw_dn_bias);
            if (cn->gamma)        st_metal_upload(metal, cn->gamma);
        }

        /* time projection */
        if (blk->time_proj_w) st_metal_upload(metal, blk->time_proj_w);
        if (blk->time_proj_b) st_metal_upload(metal, blk->time_proj_b);

        /* 1x conv2 ConvNeXt */
        {
            st_convnext_block *cn = &blk->conv2[0];
            if (cn->dw_weight)    st_metal_upload(metal, cn->dw_weight);
            if (cn->dw_bias)      st_metal_upload(metal, cn->dw_bias);
            if (cn->ln_weight)    st_metal_upload(metal, cn->ln_weight);
            if (cn->ln_bias)      st_metal_upload(metal, cn->ln_bias);
            if (cn->pw_up_weight) st_metal_upload(metal, cn->pw_up_weight);
            if (cn->pw_up_bias)   st_metal_upload(metal, cn->pw_up_bias);
            if (cn->pw_dn_weight) st_metal_upload(metal, cn->pw_dn_weight);
            if (cn->pw_dn_bias)   st_metal_upload(metal, cn->pw_dn_bias);
            if (cn->gamma)        st_metal_upload(metal, cn->gamma);
        }

        /* self-attention weights (including theta/increments for GPU RoPE) */
        if (blk->self_attn.wq_w)       st_metal_upload(metal, blk->self_attn.wq_w);
        if (blk->self_attn.wq_b)       st_metal_upload(metal, blk->self_attn.wq_b);
        if (blk->self_attn.wk_w)       st_metal_upload(metal, blk->self_attn.wk_w);
        if (blk->self_attn.wk_b)       st_metal_upload(metal, blk->self_attn.wk_b);
        if (blk->self_attn.wv_w)       st_metal_upload(metal, blk->self_attn.wv_w);
        if (blk->self_attn.wv_b)       st_metal_upload(metal, blk->self_attn.wv_b);
        if (blk->self_attn.wo_w)       st_metal_upload(metal, blk->self_attn.wo_w);
        if (blk->self_attn.wo_b)       st_metal_upload(metal, blk->self_attn.wo_b);
        if (blk->self_attn.norm_w)     st_metal_upload(metal, blk->self_attn.norm_w);
        if (blk->self_attn.norm_b)     st_metal_upload(metal, blk->self_attn.norm_b);
        if (blk->self_attn.theta)      st_metal_upload(metal, blk->self_attn.theta);
        if (blk->self_attn.increments) st_metal_upload(metal, blk->self_attn.increments);

        /* 1x conv4 ConvNeXt */
        {
            st_convnext_block *cn = &blk->conv4[0];
            if (cn->dw_weight)    st_metal_upload(metal, cn->dw_weight);
            if (cn->dw_bias)      st_metal_upload(metal, cn->dw_bias);
            if (cn->ln_weight)    st_metal_upload(metal, cn->ln_weight);
            if (cn->ln_bias)      st_metal_upload(metal, cn->ln_bias);
            if (cn->pw_up_weight) st_metal_upload(metal, cn->pw_up_weight);
            if (cn->pw_up_bias)   st_metal_upload(metal, cn->pw_up_bias);
            if (cn->pw_dn_weight) st_metal_upload(metal, cn->pw_dn_weight);
            if (cn->pw_dn_bias)   st_metal_upload(metal, cn->pw_dn_bias);
            if (cn->gamma)        st_metal_upload(metal, cn->gamma);
        }

        /* cross-attention weights */
        if (blk->cross_attn.wq_w)   st_metal_upload(metal, blk->cross_attn.wq_w);
        if (blk->cross_attn.wq_b)   st_metal_upload(metal, blk->cross_attn.wq_b);
        if (blk->cross_attn.wk_w)   st_metal_upload(metal, blk->cross_attn.wk_w);
        if (blk->cross_attn.wk_b)   st_metal_upload(metal, blk->cross_attn.wk_b);
        if (blk->cross_attn.wv_w)   st_metal_upload(metal, blk->cross_attn.wv_w);
        if (blk->cross_attn.wv_b)   st_metal_upload(metal, blk->cross_attn.wv_b);
        if (blk->cross_attn.wo_w)   st_metal_upload(metal, blk->cross_attn.wo_w);
        if (blk->cross_attn.wo_b)   st_metal_upload(metal, blk->cross_attn.wo_b);
        if (blk->cross_attn.norm_w) st_metal_upload(metal, blk->cross_attn.norm_w);
        if (blk->cross_attn.norm_b) st_metal_upload(metal, blk->cross_attn.norm_b);
    }

    /* 4x final ConvNeXt blocks */
    for (int i = 0; i < 4; i++) {
        st_convnext_block *cn = &ve->final_conv[i];
        if (cn->dw_weight)    st_metal_upload(metal, cn->dw_weight);
        if (cn->dw_bias)      st_metal_upload(metal, cn->dw_bias);
        if (cn->ln_weight)    st_metal_upload(metal, cn->ln_weight);
        if (cn->ln_bias)      st_metal_upload(metal, cn->ln_bias);
        if (cn->pw_up_weight) st_metal_upload(metal, cn->pw_up_weight);
        if (cn->pw_up_bias)   st_metal_upload(metal, cn->pw_up_bias);
        if (cn->pw_dn_weight) st_metal_upload(metal, cn->pw_dn_weight);
        if (cn->pw_dn_bias)   st_metal_upload(metal, cn->pw_dn_bias);
        if (cn->gamma)        st_metal_upload(metal, cn->gamma);
    }
}

/*
 * GPU self-attention for one denoiser super-block.
 * h: [512, L] GPU tensor (channel-major). Modified in-place (residual).
 * GQA: 8 query heads, 4 KV heads, head_dim=64, RoPE via precomputed theta/increments.
 *
 * Self-attn weights use PyTorch convention [out, in] -> st_metal_linear.
 */
static void denoise_self_attn_gpu(st_metal_ctx *metal,
                                   st_tensor *h, int dim, int L,
                                   const st_self_attn *sa) {
    if (!sa->wq_w || !sa->wk_w || !sa->wv_w || !sa->wo_w) return;

    int n_heads_q = 8;
    int head_dim = 64;
    int kv_dim = (int)sa->wk_w->shape[0];  /* 256 */
    int n_heads_kv = kv_dim / head_dim;     /* 4 */
    int kv_group = n_heads_q / n_heads_kv;  /* 2 */

    /* 1. Transpose h: [512, L] -> h_t [L, 512] */
    int64_t ht_shape[] = { L, dim };
    st_tensor *h_t = st_metal_pool_get(metal, 2, ht_shape);
    st_metal_transpose(metal, h_t, h, dim, L);

    /* 2. LayerNorm: [L, 512] -> h_norm [L, 512] */
    st_tensor *h_norm = st_metal_pool_get(metal, 2, ht_shape);
    st_metal_layernorm(metal, h_norm, h_t, sa->norm_w, sa->norm_b, L, dim);

    /* 3. Q/K/V projections (PyTorch convention: st_metal_linear) */
    int64_t q_flat_shape[] = { L, n_heads_q * head_dim };
    st_tensor *Q_flat = st_metal_pool_get(metal, 2, q_flat_shape);
    st_metal_linear(metal, Q_flat, h_norm, sa->wq_w,
                    (sa->wq_b && sa->wq_b->numel == n_heads_q * head_dim) ? sa->wq_b : NULL,
                    L, dim, n_heads_q * head_dim);

    int64_t k_flat_shape[] = { L, kv_dim };
    st_tensor *K_flat = st_metal_pool_get(metal, 2, k_flat_shape);
    st_metal_linear(metal, K_flat, h_norm, sa->wk_w,
                    (sa->wk_b && sa->wk_b->numel == kv_dim) ? sa->wk_b : NULL,
                    L, dim, kv_dim);

    st_tensor *V_flat = st_metal_pool_get(metal, 2, k_flat_shape);
    st_metal_linear(metal, V_flat, h_norm, sa->wv_w,
                    (sa->wv_b && sa->wv_b->numel == kv_dim) ? sa->wv_b : NULL,
                    L, dim, kv_dim);

    st_metal_pool_release(metal, h_norm);

    /* 4. Reshape Q: [L, 512] -> [8, L, 64] */
    int64_t q_shape[] = { n_heads_q, L, head_dim };
    st_tensor *Q = st_metal_pool_get(metal, 3, q_shape);
    st_metal_reshape_heads(metal, Q, Q_flat, L, n_heads_q, head_dim);
    st_metal_pool_release(metal, Q_flat);

    /* 5. Reshape K: [L, 256] -> [4, L, 64] */
    int64_t kv_shape[] = { n_heads_kv, L, head_dim };
    st_tensor *K = st_metal_pool_get(metal, 3, kv_shape);
    st_metal_reshape_heads(metal, K, K_flat, L, n_heads_kv, head_dim);
    st_metal_pool_release(metal, K_flat);

    /* 6. Reshape V: [L, 256] -> [4, L, 64] */
    st_tensor *V = st_metal_pool_get(metal, 3, kv_shape);
    st_metal_reshape_heads(metal, V, V_flat, L, n_heads_kv, head_dim);
    st_metal_pool_release(metal, V_flat);

    /* 7. Apply RoPE with precomputed theta/increments */
    if (sa->theta && sa->increments) {
        st_metal_rope_theta(metal, Q, sa->theta, sa->increments, n_heads_q, L, head_dim);
        st_metal_rope_theta(metal, K, sa->theta, sa->increments, n_heads_kv, L, head_dim);
    }

    /* 8. GQA attention: Q[8,L,64], K[4,L,64], V[4,L,64] -> out[8,L,64] */
    st_tensor *attn_out = st_metal_pool_get(metal, 3, q_shape);
    st_metal_attention_gqa(metal, attn_out, Q, K, V,
                           n_heads_q, head_dim, L, L,
                           kv_group, 0 /* no standard RoPE */, 0.0f, 0.0f);
    st_metal_pool_release(metal, Q);
    st_metal_pool_release(metal, K);
    st_metal_pool_release(metal, V);

    /* 9. Unreshape: [8, L, 64] -> [L, 512] */
    st_tensor *attn_flat = st_metal_pool_get(metal, 2, ht_shape);
    st_metal_unreshape_heads(metal, attn_flat, attn_out, L, n_heads_q, head_dim);
    st_metal_pool_release(metal, attn_out);

    /* 10. Output projection: [L, 512] @ Wo^T + bo -> [L, 512] */
    st_tensor *proj_out = st_metal_pool_get(metal, 2, ht_shape);
    st_metal_linear(metal, proj_out, attn_flat, sa->wo_w, sa->wo_b, L, dim, dim);
    st_metal_pool_release(metal, attn_flat);

    /* 11. Residual: h_t = h_t + proj_out */
    st_metal_add(metal, h_t, h_t, proj_out, L * dim);
    st_metal_pool_release(metal, proj_out);

    /* 12. Transpose back: [L, 512] -> [512, L] */
    st_metal_transpose(metal, h, h_t, L, dim);
    st_metal_pool_release(metal, h_t);
}

/*
 * GPU cross-attention for one denoiser super-block.
 * h: [512, L] GPU tensor (channel-major). Modified in-place (residual).
 * cached_K, cached_V: [n_heads_kv, T, head_dim] GPU tensors from cache.
 *
 * Cross-attn weights use ONNX convention [in, out] -> st_metal_linear_onnx.
 */
static void denoise_cross_attn_gpu(st_metal_ctx *metal,
                                    st_tensor *h, int dim, int L,
                                    const st_cross_attn *ca,
                                    const st_tensor *cached_K,
                                    const st_tensor *cached_V) {
    if (!ca->wq_w || !ca->wo_w || !cached_K || !cached_V) return;

    /* ONNX shapes: wq[512,256], wk[256,256], wv[256,256], wo[256,512] */
    int q_out_dim  = (int)ca->wq_w->shape[1];  /* 256 */
    int wo_in_dim  = (int)ca->wo_w->shape[0];  /* 256 */
    int wo_out_dim = (int)ca->wo_w->shape[1];  /* 512 */
    int head_dim = 64;
    int n_heads = q_out_dim / head_dim;         /* 4 */
    int T = (int)cached_K->shape[1];

    /* 1. Transpose h: [512, L] -> h_t [L, 512] */
    int64_t ht_shape[] = { L, dim };
    st_tensor *h_t = st_metal_pool_get(metal, 2, ht_shape);
    st_metal_transpose(metal, h_t, h, dim, L);

    /* 2. LayerNorm: [L, 512] -> h_norm [L, 512] */
    st_tensor *h_norm = st_metal_pool_get(metal, 2, ht_shape);
    st_metal_layernorm(metal, h_norm, h_t, ca->norm_w, ca->norm_b, L, dim);

    /* 3. Q projection (ONNX): [L, 512] @ [512, 256] -> [L, 256] */
    int64_t q_flat_shape[] = { L, q_out_dim };
    st_tensor *Q_flat = st_metal_pool_get(metal, 2, q_flat_shape);
    st_metal_linear_onnx(metal, Q_flat, h_norm, ca->wq_w, ca->wq_b, L, dim, q_out_dim);
    st_metal_pool_release(metal, h_norm);

    /* 4. Reshape Q: [L, 256] -> [4, L, 64] */
    int64_t q_shape[] = { n_heads, L, head_dim };
    st_tensor *Q = st_metal_pool_get(metal, 3, q_shape);
    st_metal_reshape_heads(metal, Q, Q_flat, L, n_heads, head_dim);
    st_metal_pool_release(metal, Q_flat);

    /* 5. Attention: Q[4,L,64], K_cached[4,T,64], V_cached[4,T,64] */
    st_tensor *attn_out = st_metal_pool_get(metal, 3, q_shape);
    st_metal_attention_gqa(metal, attn_out, Q, cached_K, cached_V,
                           n_heads, head_dim, L, T,
                           1 /* kv_group=1: standard MHA */,
                           0, 0.0f, 0.0f);
    st_metal_pool_release(metal, Q);

    /* 6. Unreshape: [4, L, 64] -> [L, 256] */
    int64_t af_shape[] = { L, q_out_dim };
    st_tensor *attn_flat = st_metal_pool_get(metal, 2, af_shape);
    st_metal_unreshape_heads(metal, attn_flat, attn_out, L, n_heads, head_dim);
    st_metal_pool_release(metal, attn_out);

    /* 7. Output projection (ONNX): [L, 256] @ [256, 512] -> [L, 512] */
    st_tensor *proj_out = st_metal_pool_get(metal, 2, ht_shape);
    st_metal_linear_onnx(metal, proj_out, attn_flat, ca->wo_w, ca->wo_b, L, wo_in_dim, wo_out_dim);
    st_metal_pool_release(metal, attn_flat);

    /* 8. Residual: h_t = h_t + proj_out */
    st_metal_add(metal, h_t, h_t, proj_out, L * dim);
    st_metal_pool_release(metal, proj_out);

    /* 9. Transpose back: [L, 512] -> [512, L] */
    st_metal_transpose(metal, h, h_t, L, dim);
    st_metal_pool_release(metal, h_t);
}

/*
 * One denoiser step on GPU: predict velocity from x_t, timestep, and text_emb.
 * x_t: [latent_dim, L] (144, L) — CPU tensor
 * text_emb: [text_dim, T] (256, T) — CPU tensor
 * velocity_out: st_tensor [latent_dim, L] — Metal-allocated GPU tensor
 *
 * All ops (ConvNeXt, attention, time conditioning) run on GPU.
 * No st_metal_sync needed between operations.
 */
static void denoise_step_gpu(st_metal_ctx *metal,
                              st_tensor *velocity_out, const float *x_t,
                              int latent_dim, int L,
                              float t_cur, st_vector_estimator *ve,
                              const st_xattn_kv_cache_gpu *kv_cache_gpu) {
    int dim = 512;
    int intermediate = 2048;

    /* Step 1: Time embedding (CPU — trivial compute) */
    float time_emb[64];
    denoise_time_embed(time_emb, t_cur, ve);

    /* Step 2: proj_in — conv1d k=1: [144, L] → [512, L] on GPU */
    int64_t h_shape[] = { dim, L };
    st_tensor *h = st_metal_pool_get(metal, 2, h_shape);

    /* Batch GPU dispatches: proj_in through first sync */
    st_metal_batch_begin(metal);

    if (ve->proj_in_w) {
        /* Create a temporary GPU tensor from x_t data */
        int64_t xt_shape[] = { latent_dim, L };
        st_tensor *xt_gpu = st_tensor_from_data((float *)x_t, 2, xt_shape);
        st_metal_upload(metal, xt_gpu);

        st_metal_conv1d_causal(metal, h, xt_gpu,
                               ve->proj_in_w, NULL,
                               latent_dim, dim, L, 1, 1, 1);
        /* xt_gpu borrows x_t pointer — null data before free to avoid freeing caller's buffer */
        xt_gpu->data = NULL;
        st_metal_tensor_free(xt_gpu);
    }

    st_tensor *h2 = st_metal_pool_get(metal, 2, h_shape);

    /* Step 3: 4 super-blocks */
    for (int sb = 0; sb < 4; sb++) {
        st_denoiser_superblock *blk = &ve->blocks[sb];

        /* 4x ConvNeXt at conv0 — GPU (batched) */
        for (int i = 0; i < 4; i++) {
            if (!blk->conv0[i].dw_weight) continue;
            int kw = (int)blk->conv0[i].dw_weight->shape[2];
            int inter = blk->conv0[i].pw_up_weight ?
                        (int)blk->conv0[i].pw_up_weight->shape[0] : intermediate;
            convnext_forward_gpu(metal, h2, h, &blk->conv0[i], dim, inter, L, kw);
            st_tensor *tmp = h; h = h2; h2 = tmp;
#ifdef ST_DEBUG
            if (sb <= 1) {
                st_metal_sync(metal);
                char lbl[64]; snprintf(lbl, sizeof(lbl), "gpu_sb%d_conv0_%d", sb, i);
                check_nan(h->data, dim * L, lbl);
                st_metal_batch_begin(metal);
            }
#endif
        }

        /* Time conditioning: compute t_proj on CPU, then broadcast-add on GPU.
         * No sync needed — time_emb is CPU data, time_proj_w/b are in shared
         * memory accessible from both CPU and GPU.
         * time_proj_w is ONNX MatMul weight [64, 512] */
        if (blk->time_proj_w && blk->time_proj_b) {
            float t_proj[512];
            st_linear_onnx(t_proj, time_emb, blk->time_proj_w->data,
                           blk->time_proj_b->data, 1, 64, 512);
            /* Upload t_proj to GPU and broadcast-add: h[c, t] += t_proj[c] */
            int64_t tp_shape[] = { dim };
            st_tensor *t_proj_gpu = st_metal_pool_get(metal, 1, tp_shape);
            memcpy(t_proj_gpu->data, t_proj, dim * sizeof(float));
            st_metal_bias_channels(metal, h, t_proj_gpu, dim, L);
            st_metal_pool_release(metal, t_proj_gpu);
        }
#ifdef ST_DEBUG
        if (sb <= 1) {
            char lbl[64]; snprintf(lbl, sizeof(lbl), "gpu_sb%d_after_time", sb);
            check_nan(h->data, dim * L, lbl);
        }
#endif

        /* 1x ConvNeXt at conv2 — GPU (continues batch) */
        if (blk->conv2[0].dw_weight) {
            int kw = (int)blk->conv2[0].dw_weight->shape[2];
            int inter = blk->conv2[0].pw_up_weight ?
                        (int)blk->conv2[0].pw_up_weight->shape[0] : intermediate;
            convnext_forward_gpu(metal, h2, h, &blk->conv2[0], dim, inter, L, kw);
            st_tensor *tmp = h; h = h2; h2 = tmp;
        }
#ifdef ST_DEBUG
        if (sb <= 1) {
            st_metal_sync(metal);
            char lbl[64]; snprintf(lbl, sizeof(lbl), "gpu_sb%d_after_conv2", sb);
            check_nan(h->data, dim * L, lbl);
            st_metal_batch_begin(metal);
        }
#endif

        /* Self-attention with RoPE and GQA — GPU (no sync needed!) */
        denoise_self_attn_gpu(metal, h, dim, L, &blk->self_attn);
#ifdef ST_DEBUG
        st_metal_sync(metal);
        { char lbl[64]; snprintf(lbl, sizeof(lbl), "gpu_sb%d_after_selfattn", sb);
          check_nan(h->data, dim * L, lbl); }
        st_metal_batch_begin(metal);
#endif

        /* 1x ConvNeXt at conv4 — GPU (continues without sync) */
        if (blk->conv4[0].dw_weight) {
            int kw = (int)blk->conv4[0].dw_weight->shape[2];
            int inter = blk->conv4[0].pw_up_weight ?
                        (int)blk->conv4[0].pw_up_weight->shape[0] : intermediate;
            convnext_forward_gpu(metal, h2, h, &blk->conv4[0], dim, inter, L, kw);
            st_tensor *tmp = h; h = h2; h2 = tmp;
        }

        /* Cross-attention (text conditioning) — GPU, with cached K/V (no sync!) */
        denoise_cross_attn_gpu(metal, h, dim, L, &blk->cross_attn,
                               kv_cache_gpu ? kv_cache_gpu->K[sb] : NULL,
                               kv_cache_gpu ? kv_cache_gpu->V[sb] : NULL);
    }

    /* Step 4: Final 4x ConvNeXt — GPU (batch already started) */
    for (int i = 0; i < 4; i++) {
        if (!ve->final_conv[i].dw_weight) continue;
        int kw = (int)ve->final_conv[i].dw_weight->shape[2];
        int inter = ve->final_conv[i].pw_up_weight ?
                    (int)ve->final_conv[i].pw_up_weight->shape[0] : intermediate;
        convnext_forward_gpu(metal, h2, h, &ve->final_conv[i], dim, inter, L, kw);
        st_tensor *tmp = h; h = h2; h2 = tmp;
    }

    st_metal_pool_release(metal, h2);

    /* Step 5: proj_out — conv1d k=1: [512, L] → [144, L] on GPU (still in batch) */
    if (ve->proj_out_w) {
        st_metal_conv1d_causal(metal, velocity_out, h,
                               ve->proj_out_w, NULL,
                               dim, latent_dim, L, 1, 1, 1);
    }

    /* End batch — sync happens in caller (denoise loop) */
    st_metal_batch_end(metal);

    st_metal_pool_release(metal, h);
}

/*
 * Stage 4 GPU: Flow-matching denoising (Metal accelerated).
 * All ops (ConvNeXt, self-attn GQA, cross-attn) run on GPU.
 * Attention ported to GPU eliminates 8 sync barriers per step.
 */
static st_tensor *stage_denoise_gpu(st_ctx *ctx, float duration,
                                    const st_tensor *text_emb, int text_len,
                                    const st_voice_style *style,
                                    int steps) {
    st_metal_ctx *metal = (st_metal_ctx *)ctx->metal;
    int latent_dim = ctx->latent_dim * ctx->chunk_compress;  /* 144 */
    int wav_samples = (int)(duration * ctx->sample_rate);
    int chunk_size = ctx->base_chunk_size * ctx->chunk_compress;  /* 3072 */
    int latent_len = (wav_samples + chunk_size - 1) / chunk_size;

    int text_dim = (int)text_emb->shape[1];  /* 256 */
    (void)style;
    (void)flow_sigma;

    fprintf(stderr, "  Denoising (GPU): %d steps, latent [%d, %d], text [%d, %d]\n",
            steps, latent_dim, latent_len, text_dim, text_len);

    /* Upload denoiser weights (idempotent) */
    denoiser_upload_weights(metal, &ctx->ve);

    /* Sample noisy latent: x ~ N(0, 1) */
    int64_t xt_shape[] = { 1, latent_dim, latent_len };
    st_tensor *xt = st_tensor_randn(3, xt_shape);

    /* Allocate GPU velocity tensor from pool */
    int64_t vel_shape[] = { latent_dim, latent_len };
    st_tensor *velocity = st_metal_pool_get(metal, 2, vel_shape);

    /* Precompute cross-attention K/V cache on GPU (text_emb is constant across steps) */
    /* Upload text_emb to GPU first */
    st_tensor *text_emb_gpu = st_tensor_from_data((float *)text_emb->data, text_emb->ndim, text_emb->shape);
    st_metal_upload(metal, text_emb_gpu);

    st_xattn_kv_cache_gpu kv_cache_gpu;
    xattn_kv_cache_gpu_init(&kv_cache_gpu, metal, text_emb_gpu, text_dim, text_len, &ctx->ve);
    st_metal_sync(metal);  /* ensure KV cache is fully computed before denoising */

    /* Free text_emb_gpu (borrows data pointer) */
    text_emb_gpu->data = NULL;
    st_metal_tensor_free(text_emb_gpu);

    for (int step = 0; step < steps; step++) {
        /* Match ONNX: time encoder receives t = current_step/total_step (0 → (steps-1)/steps),
         * and the update is x_t += (1/total_step) * velocity (positive). */
        float t_cur = (float)step / (float)steps;
        float t_next = (float)(step + 1) / (float)steps;
        float dt = 1.0f / (float)steps;

        /* Compute velocity field on GPU */
        denoise_step_gpu(metal,
                         velocity,
                         xt->data + 0,  /* skip batch dim in data (contiguous) */
                         latent_dim, latent_len,
                         t_cur, &ctx->ve, &kv_cache_gpu);

        /* Sync GPU before reading velocity on CPU */
        st_metal_sync(metal);

        /* Flow matching update on CPU: x_t = x_t + dt * velocity
         * Small tensor: latent_dim * latent_len ≈ 144 * 28 = 4032 floats */
        for (int64_t i = 0; i < (int64_t)(latent_dim * latent_len); i++) {
            xt->data[i] += dt * velocity->data[i];
        }

#ifdef ST_DEBUG
        {
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "denoise_gpu_velocity_step%d", step);
            check_nan(velocity->data, latent_dim * latent_len, lbl);
            snprintf(lbl, sizeof(lbl), "denoise_gpu_xt_step%d", step);
            check_nan(xt->data, (int)xt->numel, lbl);
        }
#endif
        fprintf(stderr, "    step %d/%d  t=%.3f→%.3f\n", step + 1, steps, t_cur, t_next);
    }

    xattn_kv_cache_gpu_free(&kv_cache_gpu);
    st_metal_pool_release(metal, velocity);
    return xt;
}

/* Spec-faithful CPU denoiser (denoise2.c) — text RoPE cross-attn, style tanh
 * cross-attn, classifier-free guidance. Replaces the structurally-wrong GPU/CPU
 * denoisers above. Inputs are assembled channel-major to match the reference. */
float *st_denoise2_run(st_ctx *ctx, const float *xt0, int L,
                       const float *text_emb, int T, const float *text_mask,
                       const float *style_ttl, const float *mask, int steps);

static st_tensor *stage_denoise2(st_ctx *ctx, float duration,
                                 const st_tensor *text_emb, int text_len,
                                 const st_voice_style *style, int steps) {
    int latent_dim = ctx->latent_dim * ctx->chunk_compress;   /* 144 */
    int wav_samples = (int)(duration * ctx->sample_rate);
    int chunk_size = ctx->base_chunk_size * ctx->chunk_compress;  /* 3072 */
    int L = (wav_samples + chunk_size - 1) / chunk_size;
    int T = text_len;

    fprintf(stderr, "  Denoising (CPU/CFG): %d steps, latent [%d, %d], text [256, %d]\n",
            steps, latent_dim, L, T);

    /* Initial noise x ~ N(0,1), [144, L] channel-major */
    int64_t xt_shape[] = { latent_dim, L };
    st_tensor *xt = st_tensor_randn(2, xt_shape);

    /* text_emb tensor is [1, 256, T] → data already channel-major [256, T] */
    const float *te = text_emb->data;

    /* style_ttl [1,50,256] → transpose to [256,50] channel-major */
    float *style_ttl = malloc((size_t)256 * 50 * sizeof(float));
    const float *sd = style->style_ttl->data;  /* [50,256] */
    for (int s = 0; s < 50; s++)
        for (int c = 0; c < 256; c++)
            style_ttl[c * 50 + s] = sd[s * 256 + c];

    /* masks: latent all-valid (single chunk), text mask all-valid */
    float *lmask = malloc((size_t)L * sizeof(float));
    for (int i = 0; i < L; i++) lmask[i] = 1.0f;
    float *tmask = malloc((size_t)T * sizeof(float));
    for (int i = 0; i < T; i++) tmask[i] = 1.0f;

    float *latent_data = st_denoise2_run(ctx, xt->data, L, te, T, tmask, style_ttl, lmask, steps);

    free(style_ttl); free(lmask); free(tmask);
    st_tensor_free(xt);

    int64_t out_shape[] = { 1, latent_dim, L };
    st_tensor *latent = st_tensor_alloc(3, out_shape);
    memcpy(latent->data, latent_data, (size_t)latent_dim * L * sizeof(float));
    free(latent_data);
    return latent;
}

/* Public wrapper for testing — exposes vocoder stage. */
st_tensor *st_vocoder_forward(st_ctx *ctx, const st_tensor *latent) {
    if (ctx->metal) {
        return stage_vocoder_gpu(ctx, latent);
    }
    return stage_vocoder_cpu(ctx, latent);
}

/* ─── Main Synthesis Entry Point ──────────────────────────────── */

/* Helper: milliseconds since a timespec */
static double ms_since(struct timespec *ref) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (now.tv_sec - ref->tv_sec) * 1000.0 + (now.tv_nsec - ref->tv_nsec) / 1e6;
}

int st_synthesize_timed(st_ctx *ctx,
                        const char *text,
                        const char *voice,
                        const char *lang,
                        int steps,
                        float speed,
                        float **out_wav,
                        int *out_n_samples,
                        st_timing *timing) {
    struct timespec t0, ts;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (timing) memset(timing, 0, sizeof(*timing));

    fprintf(stderr, "\n=== Supertonic Metal TTS ===\n");
    fprintf(stderr, "  Text:  \"%.60s%s\"\n", text, strlen(text) > 60 ? "..." : "");
    fprintf(stderr, "  Voice: %s  Lang: %s  Steps: %d  Speed: %.2f\n",
            voice, lang, steps, speed);
    fflush(stderr);

    FILE *_dbg = fopen("/tmp/st_debug.log", "w");
    fprintf(_dbg, "STEP0\n"); fflush(_dbg);

    /* Load voice style */
    char voice_dir[2048];
    fprintf(_dbg, "STEP1 model_dir=%s\n", ctx->model_dir); fflush(_dbg);
    snprintf(voice_dir, sizeof(voice_dir), "%s/voices", ctx->model_dir);
    fprintf(_dbg, "STEP2 voice_dir=%s voice=%s\n", voice_dir, voice); fflush(_dbg);
    st_voice_style *style = load_voice_style(voice_dir, voice);
    fprintf(_dbg, "STEP3 style=%p\n", (void*)style); fflush(_dbg);
    if (!style) {
        style = load_voice_style(ctx->model_dir, voice);
        fprintf(_dbg, "STEP3b style=%p\n", (void*)style); fflush(_dbg);
    }
    if (!style) {
        fprintf(stderr, "Error: cannot load voice style '%s'\n", voice);
        fclose(_dbg);
        return -1;
    }

    fprintf(_dbg, "STEP4 voice style loaded\n"); fflush(_dbg);
    fprintf(stderr, "  Voice style loaded OK\n");

    /* Split text into chunks */
    int n_chunks;
    char **chunks = st_text_chunk(text, 300, &n_chunks);
    fprintf(stderr, "  Chunks: %d\n", n_chunks);

    float **chunk_wavs = calloc(n_chunks, sizeof(float *));
    int *chunk_lens = calloc(n_chunks, sizeof(int));

    for (int c = 0; c < n_chunks; c++) {
        fprintf(stderr, "\n  --- Chunk %d/%d ---\n", c + 1, n_chunks);

        /* Stage 1: Text processing */
        clock_gettime(CLOCK_MONOTONIC, &ts);
        int64_t *text_ids;
        float *text_mask;
        int text_len;
        stage_text(ctx, chunks[c], lang, &text_ids, &text_mask, &text_len);
        if (timing) timing->text_processing_ms += ms_since(&ts);
        fprintf(stderr, "  Text tokens: %d\n", text_len);

        /* Stage 2: Duration prediction */
        clock_gettime(CLOCK_MONOTONIC, &ts);
        float duration = stage_duration_cpu(ctx, text_ids, text_mask, text_len, style, speed);
        if (timing) timing->duration_predict_ms += ms_since(&ts);
        fprintf(stderr, "  Predicted duration: %.3fs\n", duration);

        /* Stage 3: Text encoding */
        clock_gettime(CLOCK_MONOTONIC, &ts);
        st_tensor *text_emb = stage_text_encode_cpu(ctx, text_ids, text_mask, text_len, style);
        if (timing) timing->text_encode_ms += ms_since(&ts);

        /* Stage 4: Denoising — spec-faithful CPU path with CFG (denoise2.c) */
        clock_gettime(CLOCK_MONOTONIC, &ts);
        st_tensor *latent = stage_denoise2(ctx, duration, text_emb, text_len, style, steps);
        if (timing) {
            timing->denoise_total_ms += ms_since(&ts);
            timing->denoise_steps = steps;
        }

#ifdef ST_DEBUG
        check_nan(latent->data, (int)latent->numel, "denoise_output_latent");
#endif

        /* Stage 5: Vocoder (GPU if available, else CPU) */
        clock_gettime(CLOCK_MONOTONIC, &ts);
        st_tensor *wav = ctx->metal ? stage_vocoder_gpu(ctx, latent)
                                    : stage_vocoder_cpu(ctx, latent);
        if (timing) timing->vocoder_ms += ms_since(&ts);

#ifdef ST_DEBUG
        check_nan(wav->data, (int)wav->numel, "vocoder_output");
#endif
        chunk_wavs[c] = wav->data;
        chunk_lens[c] = (int)wav->numel;

        wav->data = NULL;
        st_tensor_free(wav);
        st_tensor_free(latent);
        st_tensor_free(text_emb);
        free(text_ids);
        free(text_mask);
    }

    /* Concatenate chunks with silence gaps */
    int silence_samples = (int)(0.3f * ctx->sample_rate);
    int total_samples = 0;
    for (int c = 0; c < n_chunks; c++) {
        total_samples += chunk_lens[c];
        if (c < n_chunks - 1) total_samples += silence_samples;
    }

    float *final_wav = calloc(total_samples, sizeof(float));
    int offset = 0;
    for (int c = 0; c < n_chunks; c++) {
        if (chunk_wavs[c]) {
            memcpy(final_wav + offset, chunk_wavs[c], chunk_lens[c] * sizeof(float));
            free(chunk_wavs[c]);
        }
        offset += chunk_lens[c];
        if (c < n_chunks - 1) offset += silence_samples;
    }

    *out_wav = final_wav;
    *out_n_samples = total_samples;

    for (int c = 0; c < n_chunks; c++) free(chunks[c]);
    free(chunks);
    free(chunk_wavs);
    free(chunk_lens);
    free_voice_style(style);

    if (timing) {
        timing->total_ms = ms_since(&t0);
        timing->n_samples = total_samples;
        timing->audio_duration_s = (float)total_samples / ctx->sample_rate;
    }

    /* Release pooled Metal buffers to reclaim GPU memory */
    if (ctx->metal) {
        st_metal_pool_clear((st_metal_ctx *)ctx->metal);
    }

    fclose(_dbg);
    double elapsed = ms_since(&t0) / 1000.0;
    float audio_dur = (float)total_samples / ctx->sample_rate;
    fprintf(stderr, "\n  Output: %d samples (%.2fs at %dHz)\n",
            total_samples, audio_dur, ctx->sample_rate);
    fprintf(stderr, "  Wall time: %.3fs  (%.1fx realtime)\n", elapsed, audio_dur / elapsed);
    fprintf(stderr, "=== Done ===\n\n");

    return 0;
}

int st_synthesize(st_ctx *ctx,
                  const char *text,
                  const char *voice,
                  const char *lang,
                  int steps,
                  float speed,
                  float **out_wav,
                  int *out_n_samples) {
    return st_synthesize_timed(ctx, text, voice, lang, steps, speed,
                               out_wav, out_n_samples, NULL);
}
