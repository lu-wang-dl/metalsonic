/*
 * engine.c — Tensor operations, weight loading, CPU fallback ops.
 *
 * All CPU ops use Accelerate/vDSP where beneficial.
 * These also serve as reference implementations to validate Metal kernels.
 */

#include "engine.h"
#include "supertonic.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <Accelerate/Accelerate.h>

/* ─── Tensor Management ───────────────────────────────────────── */

st_tensor *st_tensor_alloc(int ndim, const int64_t *shape) {
    st_tensor *t = calloc(1, sizeof(st_tensor));
    t->ndim = ndim;
    t->numel = 1;
    for (int i = 0; i < ndim; i++) {
        t->shape[i] = shape[i];
        t->numel *= shape[i];
    }
    t->data = calloc(t->numel, sizeof(float));
    return t;
}

st_tensor *st_tensor_from_data(float *data, int ndim, const int64_t *shape) {
    st_tensor *t = calloc(1, sizeof(st_tensor));
    t->ndim = ndim;
    t->numel = 1;
    for (int i = 0; i < ndim; i++) {
        t->shape[i] = shape[i];
        t->numel *= shape[i];
    }
    t->data = data;  /* takes ownership */
    return t;
}

st_tensor *st_tensor_zeros(int ndim, const int64_t *shape) {
    return st_tensor_alloc(ndim, shape);  /* calloc zeroes */
}

st_tensor *st_tensor_randn(int ndim, const int64_t *shape) {
    st_tensor *t = st_tensor_alloc(ndim, shape);
    /* Box-Muller transform for standard normal */
    for (int64_t i = 0; i + 1 < t->numel; i += 2) {
        float u1 = ((float)arc4random() / (float)UINT32_MAX);
        float u2 = ((float)arc4random() / (float)UINT32_MAX);
        u1 = fmaxf(u1, 1e-7f);  /* avoid log(0) */
        float r = sqrtf(-2.0f * logf(u1));
        float theta = 2.0f * M_PI * u2;
        t->data[i]     = r * cosf(theta);
        t->data[i + 1] = r * sinf(theta);
    }
    if (t->numel % 2 != 0) {
        float u1 = ((float)arc4random() / (float)UINT32_MAX);
        float u2 = ((float)arc4random() / (float)UINT32_MAX);
        u1 = fmaxf(u1, 1e-7f);
        t->data[t->numel - 1] = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * M_PI * u2);
    }
    return t;
}

st_tensor *st_tensor_clone(const st_tensor *t) {
    st_tensor *c = st_tensor_alloc(t->ndim, t->shape);
    memcpy(c->data, t->data, t->numel * sizeof(float));
    return c;
}

void st_tensor_free(st_tensor *t) {
    if (!t) return;
    free(t->data);
    /* metal_buf released by Metal context */
    free(t);
}

/* ─── Weight File Loading ─────────────────────────────────────── */

st_weight_file *st_weights_load(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "st_weights_load: cannot open %s\n", path);
        return NULL;
    }

    struct stat sb;
    fstat(fd, &sb);

    uint8_t *mapped = mmap(NULL, sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        fprintf(stderr, "st_weights_load: mmap failed for %s\n", path);
        return NULL;
    }

    uint8_t *p = mapped;

    /* Header */
    uint32_t magic = *(uint32_t *)p; p += 4;
    if (magic != ST_MAGIC) {
        fprintf(stderr, "st_weights_load: bad magic in %s (got 0x%08x)\n", path, magic);
        munmap(mapped, sb.st_size);
        return NULL;
    }
    uint32_t version = *(uint32_t *)p; p += 4;
    if (version != ST_VERSION) {
        fprintf(stderr, "st_weights_load: unsupported version %u in %s\n", version, path);
        munmap(mapped, sb.st_size);
        return NULL;
    }
    uint32_t num_tensors = *(uint32_t *)p; p += 4;

    st_weight_file *wf = calloc(1, sizeof(st_weight_file));
    wf->num_weights = (int)num_tensors;
    wf->entries = calloc(num_tensors, sizeof(st_weight_entry));

    /* Index */
    for (uint32_t i = 0; i < num_tensors; i++) {
        st_weight_entry *e = &wf->entries[i];
        uint32_t name_len = *(uint32_t *)p; p += 4;
        memcpy(e->name, p, name_len);
        e->name[name_len] = '\0';
        p += name_len;
        e->ndim = *(uint32_t *)p; p += 4;
        for (int d = 0; d < e->ndim; d++) {
            e->shape[d] = *(int64_t *)p; p += 8;
        }
        e->dtype = *(uint32_t *)p; p += 4;
        e->data_offset = *(uint64_t *)p; p += 8;
        e->data_size = *(uint64_t *)p; p += 8;
    }

    /* Data region: the rest of the file from current position to end.
     * data_offsets in entries are relative to the start of the data region. */
    wf->data = (float *)p;
    wf->data_size = sb.st_size - (p - mapped);

    /* Note: we keep the mmap alive — data pointers reference it directly.
     * This is intentional: weights are read-only and the OS can page them. */

    fprintf(stderr, "Loaded %u tensors from %s (%.1f MB)\n",
            num_tensors, path, (double)sb.st_size / 1e6);
    return wf;
}

void st_weights_free(st_weight_file *wf) {
    if (!wf) return;
    /* TODO: munmap the original mapping */
    free(wf->entries);
    free(wf);
}

st_tensor *st_weights_get(const st_weight_file *wf, const char *name) {
    for (int i = 0; i < wf->num_weights; i++) {
        if (strcmp(wf->entries[i].name, name) == 0) {
            st_weight_entry *e = &wf->entries[i];
            /* Return a tensor that references the mmap'd data (no copy). */
            st_tensor *t = calloc(1, sizeof(st_tensor));
            t->ndim = e->ndim;
            t->numel = 1;
            for (int d = 0; d < e->ndim; d++) {
                t->shape[d] = e->shape[d];
                t->numel *= e->shape[d];
            }
            /* Point into mmap'd region — do NOT free this data */
            t->data = (float *)((uint8_t *)wf->data + e->data_offset);
            return t;
        }
    }
    fprintf(stderr, "st_weights_get: tensor '%s' not found\n", name);
    return NULL;
}

/* ─── CPU Ops ─────────────────────────────────────────────────── */

/*
 * Conv1D with groups, dilation, and zero-padding (same output length).
 *
 * in:     [in_channels, length]
 * weight: [out_channels, in_channels/groups, kernel]
 * bias:   [out_channels] or NULL
 * out:    [out_channels, length]
 */
void st_conv1d(float *out, const float *in, const float *weight, const float *bias,
               int in_channels, int out_channels, int length, int kernel, int dilation,
               int groups) {
    /* Fast path 1: pointwise (kernel==1, groups==1) -> sgemm */
    if (kernel == 1 && groups == 1) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    out_channels, length, in_channels,
                    1.0f, weight, in_channels, in, length,
                    0.0f, out, length);
        if (bias) {
            for (int oc = 0; oc < out_channels; oc++)
                vDSP_vsadd(out + oc * length, 1, &bias[oc], out + oc * length, 1, length);
        }
        return;
    }

    /* Fast path 2: depthwise (groups==in_channels==out_channels), dilation==1 -> vDSP_conv */
    if (groups == in_channels && groups == out_channels && dilation == 1) {
        int pad = (kernel - 1) / 2;
        int padded_len = pad * 2 + length;
        float *padded = malloc(padded_len * sizeof(float));

        for (int ch = 0; ch < in_channels; ch++) {
            const float *src = in + ch * length;
            /* Zero-pad (symmetric same-padding with zeros matches naive which skips OOB) */
            memset(padded, 0, pad * sizeof(float));
            memcpy(padded + pad, src, length * sizeof(float));
            memset(padded + pad + length, 0, pad * sizeof(float));

            /* vDSP_conv computes correlation: out[n] = sum(padded[n+p]*kern[p])
               which matches our conv definition: out[t] = sum(in[t-pad+k]*w[k]) */
            const float *kw = weight + ch * kernel;
            vDSP_conv(padded, 1, kw, 1, out + ch * length, 1, length, kernel);

            if (bias) {
                float b = bias[ch];
                vDSP_vsadd(out + ch * length, 1, &b, out + ch * length, 1, length);
            }
        }
        free(padded);
        return;
    }

    /* Fast path 3: general conv (groups==1, dilation==1, kernel>1) -> im2col + sgemm */
    if (groups == 1 && dilation == 1) {
        int pad = (kernel - 1) / 2;
        int col_rows = in_channels * kernel;
        float *col = malloc((size_t)col_rows * length * sizeof(float));

        for (int ic = 0; ic < in_channels; ic++) {
            for (int k = 0; k < kernel; k++) {
                float *col_row = col + (ic * kernel + k) * length;
                for (int t = 0; t < length; t++) {
                    int in_t = t - pad + k;
                    if (in_t < 0 || in_t >= length)
                        col_row[t] = 0.0f;  /* zero pad like naive (skips OOB) */
                    else
                        col_row[t] = in[ic * length + in_t];
                }
            }
        }

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    out_channels, length, col_rows,
                    1.0f, weight, col_rows, col, length,
                    0.0f, out, length);

        if (bias) {
            for (int oc = 0; oc < out_channels; oc++)
                vDSP_vsadd(out + oc * length, 1, &bias[oc], out + oc * length, 1, length);
        }
        free(col);
        return;
    }

    /* Fallback: naive scalar loop (dilation > 1 or grouped non-depthwise) */
    int in_per_group = in_channels / groups;
    int out_per_group = out_channels / groups;
    int pad = (kernel - 1) * dilation / 2;  /* same padding */

    for (int oc = 0; oc < out_channels; oc++) {
        int g = oc / out_per_group;
        float b = bias ? bias[oc] : 0.0f;

        for (int t = 0; t < length; t++) {
            float sum = b;
            for (int ic = 0; ic < in_per_group; ic++) {
                int in_ch = g * in_per_group + ic;
                for (int k = 0; k < kernel; k++) {
                    int in_t = t - pad + k * dilation;
                    if (in_t >= 0 && in_t < length) {
                        int w_idx = oc * (in_per_group * kernel) + ic * kernel + k;
                        sum += in[in_ch * length + in_t] * weight[w_idx];
                    }
                }
            }
            out[oc * length + t] = sum;
        }
    }
}

/*
 * Causal Conv1D: pads kernel_size-1 on the LEFT with edge (replicate) values.
 * Same parameters as st_conv1d but uses causal edge padding.
 */
void st_conv1d_causal(float *out, const float *in, const float *weight, const float *bias,
                      int in_channels, int out_channels, int length, int kernel, int dilation,
                      int groups) {
    /* Fast path 1: pointwise (kernel==1, groups==1) -> sgemm */
    if (kernel == 1 && groups == 1) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    out_channels, length, in_channels,
                    1.0f, weight, in_channels, in, length,
                    0.0f, out, length);
        if (bias) {
            for (int oc = 0; oc < out_channels; oc++)
                vDSP_vsadd(out + oc * length, 1, &bias[oc], out + oc * length, 1, length);
        }
        return;
    }

    /* Fast path 2: depthwise (groups==in_channels==out_channels), dilation==1 -> vDSP_conv */
    if (groups == in_channels && groups == out_channels && dilation == 1) {
        int left_pad = kernel - 1;
        int padded_len = left_pad + length;
        float *padded = malloc(padded_len * sizeof(float));
        /* vDSP_conv computes convolution (flips kernel), but PyTorch conv1d is
           cross-correlation (no flip). We reverse the kernel to compensate. */
        float *kw_rev = malloc(kernel * sizeof(float));

        for (int ch = 0; ch < in_channels; ch++) {
            const float *src = in + ch * length;
            /* Edge-replicate left padding */
            for (int i = 0; i < left_pad; i++) padded[i] = src[0];
            memcpy(padded + left_pad, src, length * sizeof(float));

            /* Reverse kernel so that vDSP_conv's flip gives us cross-correlation */
            const float *kw = weight + ch * kernel;
            for (int k = 0; k < kernel; k++) kw_rev[k] = kw[kernel - 1 - k];
            vDSP_conv(padded, 1, kw_rev, 1, out + ch * length, 1, length, kernel);

            if (bias) {
                float b = bias[ch];
                vDSP_vsadd(out + ch * length, 1, &b, out + ch * length, 1, length);
            }
        }
        free(padded);
        free(kw_rev);
        return;
    }

    /* Fast path 3: general conv (groups==1, dilation==1, kernel>1) -> im2col + sgemm */
    if (groups == 1 && dilation == 1) {
        int left_pad = kernel - 1;
        int col_rows = in_channels * kernel;
        float *col = malloc((size_t)col_rows * length * sizeof(float));

        for (int ic = 0; ic < in_channels; ic++) {
            for (int k = 0; k < kernel; k++) {
                float *col_row = col + (ic * kernel + k) * length;
                for (int t = 0; t < length; t++) {
                    int in_t = t - left_pad + k;
                    if (in_t < 0)
                        col_row[t] = in[ic * length];  /* edge replicate left */
                    else if (in_t >= length)
                        col_row[t] = in[ic * length + length - 1];  /* edge replicate right */
                    else
                        col_row[t] = in[ic * length + in_t];
                }
            }
        }

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    out_channels, length, col_rows,
                    1.0f, weight, col_rows, col, length,
                    0.0f, out, length);

        if (bias) {
            for (int oc = 0; oc < out_channels; oc++)
                vDSP_vsadd(out + oc * length, 1, &bias[oc], out + oc * length, 1, length);
        }
        free(col);
        return;
    }

    /* Fallback: naive scalar loop (dilation > 1 or grouped non-depthwise) */
    int in_per_group = in_channels / groups;
    int out_per_group = out_channels / groups;
    int left_pad = (kernel - 1) * dilation;  /* causal: all padding on left */

    for (int oc = 0; oc < out_channels; oc++) {
        int g = oc / out_per_group;
        float b = bias ? bias[oc] : 0.0f;

        for (int t = 0; t < length; t++) {
            float sum = b;
            for (int ic = 0; ic < in_per_group; ic++) {
                int in_ch = g * in_per_group + ic;
                for (int k = 0; k < kernel; k++) {
                    int in_t = t - left_pad + k * dilation;
                    float val;
                    if (in_t < 0)
                        val = in[in_ch * length + 0];  /* edge replicate left */
                    else if (in_t >= length)
                        val = in[in_ch * length + length - 1];  /* edge replicate right */
                    else
                        val = in[in_ch * length + in_t];
                    int w_idx = oc * (in_per_group * kernel) + ic * kernel + k;
                    sum += val * weight[w_idx];
                }
            }
            out[oc * length + t] = sum;
        }
    }
}

/*
 * Layer normalization over the last dimension.
 * in/out: [n, dim]
 */
void st_layernorm(float *out, const float *in, const float *weight, const float *bias,
                  int n, int dim) {
    for (int i = 0; i < n; i++) {
        const float *x = in + i * dim;
        float *y = out + i * dim;

        /* Mean */
        float mean = 0.0f;
        vDSP_meanv(x, 1, &mean, dim);

        /* Variance */
        float var = 0.0f;
        for (int j = 0; j < dim; j++) {
            float d = x[j] - mean;
            var += d * d;
        }
        var /= dim;
        float inv_std = 1.0f / sqrtf(var + 1e-5f);

        /* Normalize, scale, shift */
        for (int j = 0; j < dim; j++) {
            y[j] = (x[j] - mean) * inv_std;
            if (weight) y[j] *= weight[j];
            if (bias) y[j] += bias[j];
        }
    }
}

/* GELU approximation: x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) */
void st_gelu(float *out, const float *in, int n) {
    const float c = 0.7978845608f;  /* sqrt(2/pi) */
    for (int i = 0; i < n; i++) {
        float x = in[i];
        float t = tanhf(c * (x + 0.044715f * x * x * x));
        out[i] = 0.5f * x * (1.0f + t);
    }
}

/*
 * Linear layer: out = in @ weight^T + bias
 * in:     [batch, in_features]
 * weight: [out_features, in_features]
 * bias:   [out_features] or NULL
 * out:    [batch, out_features]
 *
 * Uses Accelerate BLAS for the matmul.
 */
void st_linear(float *out, const float *in, const float *weight, const float *bias,
               int batch, int in_features, int out_features) {
    /* C = A * B^T, where A=[batch, in], B=[out, in], C=[batch, out]
     * cblas: C = alpha * A * B^T + beta * C
     * Using row-major: A is (batch x in), B is (out x in), C is (batch x out)
     * We want C[i,j] = sum_k A[i,k] * B[j,k]  → CblasTrans on B */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                batch, out_features, in_features,
                1.0f, in, in_features,
                weight, in_features,
                0.0f, out, out_features);

    if (bias) {
        for (int i = 0; i < batch; i++) {
            vDSP_vadd(out + i * out_features, 1, bias, 1,
                      out + i * out_features, 1, out_features);
        }
    }
}

void st_linear_onnx(float *out, const float *in, const float *weight, const float *bias,
                    int batch, int in_features, int out_features) {
    /* C = A * B, where A=[batch, in], B=[in, out], C=[batch, out]
     * ONNX MatMul convention: weight is [in_features, out_features].
     * cblas: C = alpha * A * B + beta * C  (NoTrans on both) */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                batch, out_features, in_features,
                1.0f, in, in_features,
                weight, out_features,
                0.0f, out, out_features);

    if (bias) {
        for (int i = 0; i < batch; i++) {
            vDSP_vadd(out + i * out_features, 1, bias, 1,
                      out + i * out_features, 1, out_features);
        }
    }
}

/* Row-wise softmax: out[i,:] = softmax(in[i,:]) */
void st_softmax(float *out, const float *in, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        const float *x = in + i * cols;
        float *y = out + i * cols;

        /* Max for numerical stability */
        float mx = x[0];
        for (int j = 1; j < cols; j++)
            if (x[j] > mx) mx = x[j];

        float sum = 0.0f;
        for (int j = 0; j < cols; j++) {
            y[j] = expf(x[j] - mx);
            sum += y[j];
        }
        float inv = 1.0f / sum;
        vDSP_vsmul(y, 1, &inv, y, 1, cols);
    }
}

/*
 * Multi-head attention (no mask, dense).
 * q: [n_heads, seq_q, head_dim]
 * k: [n_heads, seq_kv, head_dim]
 * v: [n_heads, seq_kv, head_dim]
 * out: [n_heads, seq_q, head_dim]
 */
void st_attention_forward(float *out,
                          const float *q, const float *k, const float *v,
                          int n_heads, int head_dim, int seq_q, int seq_kv) {
    float scale = 1.0f / sqrtf((float)head_dim);

    float *scores = malloc(seq_q * seq_kv * sizeof(float));

    for (int h = 0; h < n_heads; h++) {
        const float *qh = q + h * seq_q * head_dim;
        const float *kh = k + h * seq_kv * head_dim;
        const float *vh = v + h * seq_kv * head_dim;
        float *oh = out + h * seq_q * head_dim;

        /* scores = Q @ K^T * scale */
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    seq_q, seq_kv, head_dim,
                    scale, qh, head_dim, kh, head_dim,
                    0.0f, scores, seq_kv);

        /* softmax each row */
        st_softmax(scores, scores, seq_q, seq_kv);

        /* out = scores @ V */
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    seq_q, head_dim, seq_kv,
                    1.0f, scores, seq_kv, vh, head_dim,
                    0.0f, oh, head_dim);
    }

    free(scores);
}

/* Rotary Position Embeddings applied in-place to Q and K. */
void st_rope(float *q, float *k, int n_heads, int head_dim, int seq_len,
             float base, float scale) {
    for (int pos = 0; pos < seq_len; pos++) {
        for (int h = 0; h < n_heads; h++) {
            float *qh = q + h * seq_len * head_dim + pos * head_dim;
            float *kh = k + h * seq_len * head_dim + pos * head_dim;
            for (int d = 0; d < head_dim; d += 2) {
                float freq = scale / powf(base, (float)d / (float)head_dim);
                float theta = (float)pos * freq;
                float cos_t = cosf(theta);
                float sin_t = sinf(theta);

                /* Rotate Q */
                float q0 = qh[d], q1 = qh[d + 1];
                qh[d]     = q0 * cos_t - q1 * sin_t;
                qh[d + 1] = q0 * sin_t + q1 * cos_t;

                /* Rotate K */
                float k0 = kh[d], k1 = kh[d + 1];
                kh[d]     = k0 * cos_t - k1 * sin_t;
                kh[d + 1] = k0 * sin_t + k1 * cos_t;
            }
        }
    }
}

/* Batch normalization: x = (x - mean) / sqrt(var + eps) * weight + bias.
 * Input/output layout: [channels, length]. */
void st_batchnorm(float *out, const float *in, const float *weight, const float *bias,
                  const float *running_mean, const float *running_var,
                  int channels, int length, float eps) {
    for (int c = 0; c < channels; c++) {
        float mean = running_mean[c];
        float var  = running_var[c];
        float scale = weight[c] / sqrtf(var + eps);
        float shift = bias[c] - mean * scale;
        const float *src = in + c * length;
        float *dst = out + c * length;
        for (int t = 0; t < length; t++) {
            dst[t] = src[t] * scale + shift;
        }
    }
}

/* ─── Public API ──────────────────────────────────────────────── */

int st_sample_rate(const st_ctx *ctx) {
    return ctx->sample_rate;
}

void st_free_audio(float *wav) {
    free(wav);
}
