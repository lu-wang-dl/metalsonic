/*
 * ops.metal — Metal compute shaders for Supertonic TTS inference.
 *
 * All kernels operate on float32 tensors in shared (unified) memory.
 * Designed for Apple M1 — targets 128 EU, 16KB threadgroup memory.
 *
 * Kernel inventory:
 *   conv1d_kernel            — General grouped conv1d with dilation
 *   conv1d_depthwise_kernel  — Optimized depthwise conv1d (groups == channels)
 *   layernorm_kernel         — Layer normalization (one threadgroup per row)
 *   gelu_kernel              — GELU activation (tanh approximation)
 *   linear_kernel            — Matrix multiply (out = in @ W^T + bias)
 *   attn_scores_kernel       — Q @ K^T with scaling
 *   attn_softmax_kernel      — Row-wise softmax
 *   attn_values_kernel       — scores @ V
 *   rope_kernel              — Rotary position embeddings
 *   add_kernel               — Elementwise addition
 *   mul_kernel               — Elementwise multiplication
 *   bias_channels_kernel     — Broadcast add bias per channel (in-place)
 *   transpose_2d_kernel      — 2D matrix transpose
 */

#include <metal_stdlib>
using namespace metal;

/* ─── Parameter structs (must match metal.m) ──────────────────── */

struct ConvParams {
    int in_channels, out_channels, length, kernel_size, dilation, groups;
    int in_per_group, out_per_group, pad;
    int has_bias;
};

struct NormParams {
    int n, dim;
};

struct ElemParams {
    int count;
};

struct LinearParams {
    int batch, in_features, out_features;
};

struct AttnParams {
    int n_heads, head_dim, seq_q, seq_kv;
    float scale;
    int kv_group;  /* GQA: n_heads_q / n_heads_kv (1 for MHA) */
};

struct RopeParams {
    int n_heads, head_dim, seq_len;
    float base, inv_scale;
};

/* ─── Conv1D (general grouped) ────────────────────────────────── */

/*
 * Grid: (length, out_channels, 1)
 * Each thread computes one output element: out[oc, t]
 */
kernel void conv1d_kernel(
    device float       *out     [[buffer(0)]],
    device const float *in      [[buffer(1)]],
    device const float *weight  [[buffer(2)]],
    device const float *bias    [[buffer(3)]],
    constant ConvParams &p      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int t  = (int)gid.x;
    int oc = (int)gid.y;
    if (t >= p.length || oc >= p.out_channels) return;

    int g = oc / p.out_per_group;

    float sum = p.has_bias ? bias[oc] : 0.0f;

    for (int ic = 0; ic < p.in_per_group; ic++) {
        int in_ch = g * p.in_per_group + ic;
        for (int k = 0; k < p.kernel_size; k++) {
            int in_t = t - p.pad + k * p.dilation;
            if (in_t >= 0 && in_t < p.length) {
                int w_idx = oc * (p.in_per_group * p.kernel_size) + ic * p.kernel_size + k;
                sum += in[in_ch * p.length + in_t] * weight[w_idx];
            }
        }
    }

    out[oc * p.length + t] = sum;
}

/* ─── Conv1D Depthwise (groups == channels) ───────────────────── */

/*
 * Optimized for the common ConvNeXt case where groups == in_channels == out_channels.
 * Each thread handles one (channel, time) pair.
 */
kernel void conv1d_depthwise_kernel(
    device float       *out     [[buffer(0)]],
    device const float *in      [[buffer(1)]],
    device const float *weight  [[buffer(2)]],
    device const float *bias    [[buffer(3)]],
    constant ConvParams &p      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int t  = (int)gid.x;
    int ch = (int)gid.y;
    if (t >= p.length || ch >= p.out_channels) return;

    float sum = p.has_bias ? bias[ch] : 0.0f;

    /* Depthwise: each channel convolves only with itself */
    for (int k = 0; k < p.kernel_size; k++) {
        int in_t = t - p.pad + k * p.dilation;
        if (in_t >= 0 && in_t < p.length) {
            sum += in[ch * p.length + in_t] * weight[ch * p.kernel_size + k];
        }
    }

    out[ch * p.length + t] = sum;
}

/* ─── Layer Normalization ─────────────────────────────────────── */

/*
 * Grid: (32, n, 1) — one simdgroup (32 threads) per row.
 * Uses simd_sum() for fast mean/variance reduction.
 */
kernel void layernorm_kernel(
    device const float *in      [[buffer(0)]],
    device float       *out     [[buffer(1)]],
    device const float *weight  [[buffer(2)]],
    device const float *bias    [[buffer(3)]],
    constant int       &n       [[buffer(4)]],
    constant int       &dim     [[buffer(5)]],
    constant int       &has_weight [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int row = gid.y;
    int tid = gid.x;  /* thread index within the row */
    if (row >= n) return;

    int threads_per_row = 32;  /* SIMD width */

    /* Step 1: Partial sum for mean */
    float partial_sum = 0.0f;
    for (int i = tid; i < dim; i += threads_per_row) {
        partial_sum += in[row * dim + i];
    }
    float mean = simd_sum(partial_sum) / float(dim);

    /* Step 2: Partial sum for variance */
    float partial_var = 0.0f;
    for (int i = tid; i < dim; i += threads_per_row) {
        float d = in[row * dim + i] - mean;
        partial_var += d * d;
    }
    float var = simd_sum(partial_var) / float(dim);
    float inv_std = rsqrt(var + 1e-5f);

    /* Step 3: Normalize */
    for (int i = tid; i < dim; i += threads_per_row) {
        float val = (in[row * dim + i] - mean) * inv_std;
        if (has_weight) {
            val = val * weight[i] + bias[i];
        }
        out[row * dim + i] = val;
    }
}

/* ─── GELU (tanh approximation) ───────────────────────────────── */

kernel void gelu_kernel(
    device float       *out   [[buffer(0)]],
    device const float *in    [[buffer(1)]],
    constant ElemParams &p    [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= p.count) return;
    float x = in[gid];
    /* 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) */
    float c = 0.7978845608f;
    float arg = c * (x + 0.044715f * x * x * x);
    /* Clamp tanh argument to prevent Metal GPU NaN for large magnitudes */
    arg = clamp(arg, -15.0f, 15.0f);
    float t = tanh(arg);
    out[gid] = 0.5f * x * (1.0f + t);
}

/* ─── Linear (out = in @ W^T + bias) ──────────────────────────── */

/*
 * Grid: (out_features, batch, 1)
 * Each thread computes one output element using float4 vectorized loads.
 */
kernel void linear_kernel(
    device const float *in      [[buffer(0)]],
    device float       *out     [[buffer(1)]],
    device const float *weight  [[buffer(2)]],
    device const float *bias    [[buffer(3)]],
    constant int       &batch       [[buffer(4)]],
    constant int       &in_features [[buffer(5)]],
    constant int       &out_features [[buffer(6)]],
    constant int       &has_bias    [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    int o = gid.x;  /* output feature */
    int b = gid.y;  /* batch */
    if (o >= out_features || b >= batch) return;

    device const float *in_row = in + b * in_features;
    device const float *w_row = weight + o * in_features;

    /* float4 vectorized accumulation */
    int i = 0;
    float4 acc4 = float4(0.0f);
    int in4 = (in_features / 4) * 4;
    for (; i < in4; i += 4) {
        float4 a = *((device const float4*)(in_row + i));
        float4 w = *((device const float4*)(w_row + i));
        acc4 += a * w;
    }
    float sum = acc4.x + acc4.y + acc4.z + acc4.w;
    /* Handle remainder */
    for (; i < in_features; i++) {
        sum += in_row[i] * w_row[i];
    }

    if (has_bias) sum += bias[o];
    out[b * out_features + o] = sum;
}

/* ─── Attention: Q @ K^T * scale ──────────────────────────────── */

/*
 * Grid: (seq_kv, n_heads * seq_q, 1)
 * Computes scores[h, q, kv] = sum_d(Q[h,q,d] * K[h,kv,d]) * scale
 */
kernel void attn_scores_kernel(
    device float       *scores  [[buffer(0)]],
    device const float *Q       [[buffer(1)]],
    device const float *K       [[buffer(2)]],
    constant AttnParams &p      [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int kv = (int)gid.x;
    int hq = (int)gid.y;
    if (kv >= p.seq_kv || hq >= p.n_heads * p.seq_q) return;

    int h = hq / p.seq_q;
    int q = hq % p.seq_q;

    int hkv = (p.kv_group > 1) ? (h / p.kv_group) : h;  /* GQA: map query head to KV head */
    device const float *q_vec = Q + h * p.seq_q * p.head_dim + q * p.head_dim;
    device const float *k_vec = K + hkv * p.seq_kv * p.head_dim + kv * p.head_dim;

    float dot = 0.0f;
    for (int d = 0; d < p.head_dim; d++) {
        dot += q_vec[d] * k_vec[d];
    }

    scores[h * p.seq_q * p.seq_kv + q * p.seq_kv + kv] = dot * p.scale;
}

/* ─── Attention: Row-wise Softmax ─────────────────────────────── */

/*
 * Grid: (32, rows, 1) — one simdgroup (32 threads) per row.
 * Uses simd_max() and simd_sum() for fast reduction.
 */
kernel void attn_softmax_kernel(
    device float    *data [[buffer(0)]],
    constant int    &rows [[buffer(1)]],
    constant int    &cols [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    int row = gid.y;
    int tid = gid.x;
    if (row >= rows) return;

    device float *row_data = data + row * cols;

    /* Find max (for numerical stability) */
    float partial_max = -INFINITY;
    for (int i = tid; i < cols; i += 32) {
        partial_max = max(partial_max, row_data[i]);
    }
    float row_max = simd_max(partial_max);

    /* Compute exp and sum */
    float partial_sum = 0.0f;
    for (int i = tid; i < cols; i += 32) {
        float e = exp(row_data[i] - row_max);
        row_data[i] = e;
        partial_sum += e;
    }
    float row_sum = simd_sum(partial_sum);

    /* Normalize */
    float inv_sum = 1.0f / row_sum;
    for (int i = tid; i < cols; i += 32) {
        row_data[i] *= inv_sum;
    }
}

/* ─── Attention: scores @ V ───────────────────────────────────── */

/*
 * Grid: (head_dim, n_heads * seq_q, 1)
 * out[h, q, d] = sum_kv(scores[h, q, kv] * V[h, kv, d])
 */
kernel void attn_values_kernel(
    device float       *out     [[buffer(0)]],
    device const float *scores  [[buffer(1)]],
    device const float *V       [[buffer(2)]],
    constant AttnParams &p      [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d  = (int)gid.x;
    int hq = (int)gid.y;
    if (d >= p.head_dim || hq >= p.n_heads * p.seq_q) return;

    int h = hq / p.seq_q;
    int q = hq % p.seq_q;

    int hkv = (p.kv_group > 1) ? (h / p.kv_group) : h;  /* GQA: map query head to KV head */
    device const float *s_row = scores + h * p.seq_q * p.seq_kv + q * p.seq_kv;
    device const float *v_col = V + hkv * p.seq_kv * p.head_dim;

    float sum = 0.0f;
    for (int kv = 0; kv < p.seq_kv; kv++) {
        sum += s_row[kv] * v_col[kv * p.head_dim + d];
    }

    out[h * p.seq_q * p.head_dim + q * p.head_dim + d] = sum;
}

/* ─── Rotary Position Embeddings ──────────────────────────────── */

/*
 * Grid: (head_dim/2, n_heads * seq_len, 1)
 * Rotates pairs (x[2d], x[2d+1]) in-place.
 */
kernel void rope_kernel(
    device float       *x    [[buffer(0)]],
    constant RopeParams &p   [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d_half = (int)gid.x;
    int hs     = (int)gid.y;
    if (d_half >= p.head_dim / 2 || hs >= p.n_heads * p.seq_len) return;

    int h   = hs / p.seq_len;
    int pos = hs % p.seq_len;

    float freq = p.inv_scale / pow(p.base, float(d_half * 2) / float(p.head_dim));
    float theta = float(pos) * freq;
    float cos_t = cos(theta);
    float sin_t = sin(theta);

    int idx = h * p.seq_len * p.head_dim + pos * p.head_dim + d_half * 2;
    float x0 = x[idx];
    float x1 = x[idx + 1];
    x[idx]     = x0 * cos_t - x1 * sin_t;
    x[idx + 1] = x0 * sin_t + x1 * cos_t;
}

/* ─── Elementwise ─────────────────────────────────────────────── */

kernel void add_kernel(
    device float       *out  [[buffer(0)]],
    device const float *a    [[buffer(1)]],
    device const float *b    [[buffer(2)]],
    constant ElemParams &p   [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= p.count) return;
    out[gid] = a[gid] + b[gid];
}

kernel void mul_kernel(
    device float       *out  [[buffer(0)]],
    device const float *a    [[buffer(1)]],
    device const float *b    [[buffer(2)]],
    constant ElemParams &p   [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= p.count) return;
    out[gid] = a[gid] * b[gid];
}

/* ─── Pointwise Conv1D (k=1, groups=1, float4 vectorized) ──────── */

/*
 * Specialized kernel for k=1, groups=1 convolutions (pointwise).
 * out[oc, t] = sum_ic(W[oc, ic] * in[ic, t]) + bias[oc]
 * Weight is [out_ch, in_ch] contiguous — float4-vectorizable.
 * Input is [in_ch, length] — strided access by length for consecutive ic.
 * Grid: (length, out_channels, 1)
 */
kernel void conv1d_pointwise_kernel(
    device float       *out     [[buffer(0)]],
    device const float *in      [[buffer(1)]],
    device const float *weight  [[buffer(2)]],
    device const float *bias    [[buffer(3)]],
    constant int       &in_channels  [[buffer(4)]],
    constant int       &out_channels [[buffer(5)]],
    constant int       &length       [[buffer(6)]],
    constant int       &has_bias     [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    int t  = (int)gid.x;   /* time position */
    int oc = (int)gid.y;   /* output channel */
    if (t >= length || oc >= out_channels) return;

    device const float *w_row = weight + oc * in_channels;

    /* Accumulate with float4 vectorization over input channels.
     * Weight is contiguous [out_ch, in_ch], so w_row[ic..ic+3] is a float4.
     * Input is strided: in[ic * length + t] for each ic — must gather. */
    float sum = 0.0f;
    int ic4 = (in_channels / 4) * 4;
    for (int ic = 0; ic < ic4; ic += 4) {
        float4 w = *((device const float4*)(w_row + ic));
        float4 a = float4(
            in[(ic+0) * length + t],
            in[(ic+1) * length + t],
            in[(ic+2) * length + t],
            in[(ic+3) * length + t]
        );
        sum += dot(w, a);
    }
    for (int ic = ic4; ic < in_channels; ic++) {
        sum += w_row[ic] * in[ic * length + t];
    }

    if (has_bias) sum += bias[oc];
    out[oc * length + t] = sum;
}

/* ─── Causal Conv1D (general grouped, edge-replication padding) ── */

/*
 * Same as conv1d_kernel but with causal edge-replication padding:
 *   left_pad = (kernel_size - 1) * dilation, right_pad = 0
 *   out-of-bounds left: replicate first sample; right: replicate last sample.
 * Grid: (length, out_channels, 1)
 */
kernel void conv1d_causal_kernel(
    device float       *out     [[buffer(0)]],
    device const float *in      [[buffer(1)]],
    device const float *weight  [[buffer(2)]],
    device const float *bias    [[buffer(3)]],
    constant ConvParams &p      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int t  = (int)gid.x;
    int oc = (int)gid.y;
    if (t >= p.length || oc >= p.out_channels) return;

    int g = oc / p.out_per_group;
    float sum = p.has_bias ? bias[oc] : 0.0f;
    int left_pad = (p.kernel_size - 1) * p.dilation;

    for (int ic = 0; ic < p.in_per_group; ic++) {
        int in_ch = g * p.in_per_group + ic;
        for (int k = 0; k < p.kernel_size; k++) {
            int in_t = t - left_pad + k * p.dilation;
            float val;
            if (in_t < 0) val = in[in_ch * p.length];
            else if (in_t >= p.length) val = in[in_ch * p.length + p.length - 1];
            else val = in[in_ch * p.length + in_t];
            sum += val * weight[oc * p.in_per_group * p.kernel_size + ic * p.kernel_size + k];
        }
    }
    out[oc * p.length + t] = sum;
}

/* ─── Causal Conv1D Depthwise (edge-replication padding) ───────── */

/*
 * Same as conv1d_depthwise_kernel but with causal edge-replication padding.
 * Grid: (length, out_channels, 1)
 */
kernel void conv1d_causal_depthwise_kernel(
    device float       *out     [[buffer(0)]],
    device const float *in      [[buffer(1)]],
    device const float *weight  [[buffer(2)]],
    device const float *bias    [[buffer(3)]],
    constant ConvParams &p      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int t  = (int)gid.x;
    int ch = (int)gid.y;
    if (t >= p.length || ch >= p.out_channels) return;

    float sum = p.has_bias ? bias[ch] : 0.0f;
    int left_pad = (p.kernel_size - 1) * p.dilation;

    for (int k = 0; k < p.kernel_size; k++) {
        int in_t = t - left_pad + k * p.dilation;
        float val;
        if (in_t < 0) val = in[ch * p.length];
        else if (in_t >= p.length) val = in[ch * p.length + p.length - 1];
        else val = in[ch * p.length + in_t];
        sum += val * weight[ch * p.kernel_size + k];
    }
    out[ch * p.length + t] = sum;
}

/* ─── Batch Normalization ──────────────────────────────────────── */

struct BatchNormParams {
    int channels;
    int length;
    float eps;
    int has_weight;
    int has_bias;
};

/*
 * Grid: (length, channels, 1)
 * Each thread normalizes one element: out[ch, t] = (in - mean) * rsqrt(var + eps) * gamma + beta
 */
kernel void batchnorm_kernel(
    device float       *out        [[buffer(0)]],
    device const float *in         [[buffer(1)]],
    device const float *weight     [[buffer(2)]],
    device const float *bias       [[buffer(3)]],
    device const float *run_mean   [[buffer(4)]],
    device const float *run_var    [[buffer(5)]],
    constant BatchNormParams &p    [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    int t  = (int)gid.x;
    int ch = (int)gid.y;
    if (t >= p.length || ch >= p.channels) return;

    int idx = ch * p.length + t;
    float x = in[idx];
    float mean = run_mean[ch];
    float var  = run_var[ch];
    float scale = p.has_weight ? weight[ch] : 1.0f;
    float b = p.has_bias ? bias[ch] : 0.0f;
    out[idx] = (x - mean) * rsqrt(var + p.eps) * scale + b;
}

/* ─── PReLU Activation ─────────────────────────────────────────── */

struct PReLUParams {
    int channels;
    int length;
    int alpha_count;  /* 1 for scalar, channels for per-channel */
};

/*
 * Grid: (length, channels, 1)
 * alpha_count == 1: broadcast scalar; otherwise per-channel alpha[ch].
 */
kernel void prelu_kernel(
    device float       *out     [[buffer(0)]],
    device const float *in      [[buffer(1)]],
    device const float *alpha   [[buffer(2)]],
    constant PReLUParams &p     [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int t  = (int)gid.x;
    int ch = (int)gid.y;
    if (t >= p.length || ch >= p.channels) return;

    int idx = ch * p.length + t;
    float x = in[idx];
    float a = (p.alpha_count == 1) ? alpha[0] : alpha[ch];
    out[idx] = x >= 0.0f ? x : a * x;
}

/* ─── Channel-wise Scale: out[ch, t] = in[ch, t] * scale[ch] ──── */

struct ScaleParams {
    int channels;
    int length;
};

/*
 * Grid: (length, channels, 1)
 * Used for gamma residual scaling in ConvNeXt blocks.
 */
kernel void scale_channels_kernel(
    device float       *out     [[buffer(0)]],
    device const float *in      [[buffer(1)]],
    device const float *scale   [[buffer(2)]],
    constant ScaleParams &p     [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int t  = (int)gid.x;
    int ch = (int)gid.y;
    if (t >= p.length || ch >= p.channels) return;

    int idx = ch * p.length + t;
    out[idx] = in[idx] * scale[ch];
}

/* ─── Broadcast Bias Add ──────────────────────────────────────── */

/* In-place: data[c * length + t] += bias[c]
 * Grid: (length, channels, 1)
 */
kernel void bias_channels_kernel(
    device float       *data     [[buffer(0)]],
    device const float *bias     [[buffer(1)]],
    constant int       &channels [[buffer(2)]],
    constant int       &length   [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int t = (int)gid.x;
    int c = (int)gid.y;
    if (t >= length || c >= channels) return;
    data[c * length + t] += bias[c];
}

/* ─── 2D Matrix Transpose ─────────────────────────────────────── */

/*
 * Grid: (cols, rows, 1) — one thread per element.
 * Transposes [rows, cols] → [cols, rows].
 */
kernel void transpose_2d_kernel(
    device const float *in  [[buffer(0)]],
    device float       *out [[buffer(1)]],
    constant int       &rows [[buffer(2)]],
    constant int       &cols [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = gid.x;  /* col */
    int r = gid.y;  /* row */
    if (c >= cols || r >= rows) return;
    out[c * rows + r] = in[r * cols + c];
}

/* ─── RoPE with Precomputed Theta/Increments ──────────────────── */

/*
 * Grid: (head_dim/2, n_heads * seq_len, 1)
 * Applies RoPE using precomputed theta[head_dim/2] and increments[seq_len].
 * angle = increments[s] * theta[d]
 * Rotates interleaved pairs: (x[2d], x[2d+1]).
 * x layout: [n_heads, seq, head_dim]
 */
kernel void rope_theta_kernel(
    device float       *data    [[buffer(0)]],  /* [n_heads, seq, head_dim] in-place */
    device const float *theta   [[buffer(1)]],  /* [head_dim/2] */
    device const float *incr    [[buffer(2)]],  /* [seq_len] */
    constant int       &n_heads [[buffer(3)]],
    constant int       &seq_len [[buffer(4)]],
    constant int       &head_dim [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])       /* (head_dim/2, n_heads * seq_len) */
{
    int d = gid.x;
    int hs = gid.y;
    if (d >= head_dim / 2 || hs >= n_heads * seq_len) return;

    int s = hs % seq_len;
    int h = hs / seq_len;

    float angle = incr[s] * theta[d];
    float cos_a = cos(angle);
    float sin_a = sin(angle);

    int idx = h * seq_len * head_dim + s * head_dim + d * 2;
    float x0 = data[idx];
    float x1 = data[idx + 1];
    data[idx]     = x0 * cos_a - x1 * sin_a;
    data[idx + 1] = x0 * sin_a + x1 * cos_a;
}

/* ─── Reshape Heads: [seq, n_heads*head_dim] → [n_heads, seq, head_dim] ── */

/*
 * Grid: (head_dim, n_heads * seq_len, 1)
 */
kernel void reshape_heads_kernel(
    device const float *in   [[buffer(0)]],  /* [seq, n_heads * head_dim] */
    device float       *out  [[buffer(1)]],  /* [n_heads, seq, head_dim] */
    constant int       &seq_len  [[buffer(2)]],
    constant int       &n_heads  [[buffer(3)]],
    constant int       &head_dim [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])    /* (head_dim, n_heads * seq_len) */
{
    int d = gid.x;
    int hs = gid.y;
    if (d >= head_dim || hs >= n_heads * seq_len) return;

    int h = hs / seq_len;
    int s = hs % seq_len;

    /* in: [s, h * head_dim + d]   out: [h, s, d] */
    out[h * seq_len * head_dim + s * head_dim + d] =
        in[s * n_heads * head_dim + h * head_dim + d];
}

/* ─── Unreshape Heads: [n_heads, seq, head_dim] → [seq, n_heads*head_dim] ── */

/*
 * Grid: (head_dim, n_heads * seq_len, 1)
 * Inverse of reshape_heads_kernel.
 */
kernel void unreshape_heads_kernel(
    device const float *in   [[buffer(0)]],  /* [n_heads, seq, head_dim] */
    device float       *out  [[buffer(1)]],  /* [seq, n_heads * head_dim] */
    constant int       &seq_len  [[buffer(2)]],
    constant int       &n_heads  [[buffer(3)]],
    constant int       &head_dim [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])    /* (head_dim, n_heads * seq_len) */
{
    int d = gid.x;
    int hs = gid.y;
    if (d >= head_dim || hs >= n_heads * seq_len) return;

    int h = hs / seq_len;
    int s = hs % seq_len;

    /* in: [h, s, d]   out: [s, h * head_dim + d] */
    out[s * n_heads * head_dim + h * head_dim + d] =
        in[h * seq_len * head_dim + s * head_dim + d];
}

/* ─── Linear ONNX: out = in @ W + bias (W is [in_features, out_features]) ── */

/*
 * Grid: (out_features, batch, 1)
 * Same as linear_kernel but weight is in ONNX layout [in_features, out_features]
 * (column-major dot product).
 */
kernel void linear_onnx_kernel(
    device const float *in      [[buffer(0)]],
    device float       *out     [[buffer(1)]],
    device const float *weight  [[buffer(2)]],
    device const float *bias    [[buffer(3)]],
    constant int       &batch       [[buffer(4)]],
    constant int       &in_features [[buffer(5)]],
    constant int       &out_features [[buffer(6)]],
    constant int       &has_bias    [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    int o = gid.x;  /* output feature */
    int b = gid.y;  /* batch */
    if (o >= out_features || b >= batch) return;

    device const float *in_row = in + b * in_features;

    /* W[in_features, out_features]: stride is out_features for each input dim */
    float sum = 0.0f;
    for (int i = 0; i < in_features; i++) {
        sum += in_row[i] * weight[i * out_features + o];
    }

    if (has_bias) sum += bias[o];
    out[b * out_features + o] = sum;
}

/* ─── Denoiser-specific kernels (denoise2 GPU path) ─────────────── */

/* erf approximation (Abramowitz & Stegun 7.1.26, max err ~1.5e-7). */
static inline float erf_approx(float x) {
    float s = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                       - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return s * y;
}

/* Exact erf GELU (matches CPU denoise2). Grid: (count,1,1). */
kernel void gelu_erf_kernel(
    device float       *out [[buffer(0)]],
    device const float *in  [[buffer(1)]],
    constant ElemParams &p  [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= p.count) return;
    float x = in[gid];
    out[gid] = x * 0.5f * (1.0f + erf_approx(x * 0.70710678118f));
}

/* Elementwise tanh. Grid: (count,1,1). */
kernel void tanh_kernel(
    device float       *out [[buffer(0)]],
    device const float *in  [[buffer(1)]],
    constant ElemParams &p  [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= p.count) return;
    out[gid] = tanh(in[gid]);
}

/* Depthwise conv1d with symmetric EDGE (replicate) padding + dilation.
 * in/out: [C, L] channel-major. weight: [C, K]. Grid: (L, C, 1). */
kernel void dwconv_edge_kernel(
    device float       *out    [[buffer(0)]],
    device const float *in     [[buffer(1)]],
    device const float *weight [[buffer(2)]],
    device const float *bias   [[buffer(3)]],
    constant ConvParams &p     [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int t  = (int)gid.x;
    int ch = (int)gid.y;
    if (t >= p.length || ch >= p.out_channels) return;
    float sum = p.has_bias ? bias[ch] : 0.0f;
    for (int k = 0; k < p.kernel_size; k++) {
        int in_t = t - p.pad + k * p.dilation;
        if (in_t < 0) in_t = 0; else if (in_t >= p.length) in_t = p.length - 1;
        sum += in[ch * p.length + in_t] * weight[ch * p.kernel_size + k];
    }
    out[ch * p.length + t] = sum;
}

/* Rotate-half RoPE with sequence-length-normalized positions.
 * data: [n_heads, seq, head_dim] in place. theta: [head_dim/2]. incr: [seq].
 * angle = (incr[s]/seqnorm) * theta[d]; rotates halves (d, d+half).
 * RopeParams: n_heads, head_dim, seq_len; inv_scale = 1/seqnorm. base unused.
 * Grid: (head_dim/2, n_heads*seq, 1). */
kernel void rope_half_norm_kernel(
    device float       *data  [[buffer(0)]],
    device const float *theta [[buffer(1)]],
    device const float *incr  [[buffer(2)]],
    constant int       &n_heads  [[buffer(3)]],
    constant int       &seq_len  [[buffer(4)]],
    constant int       &head_dim [[buffer(5)]],
    constant float     &inv_scale [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    int hf = head_dim / 2;
    int d  = (int)gid.x;
    int hs = (int)gid.y;
    if (d >= hf || hs >= n_heads * seq_len) return;
    int s = hs % seq_len;
    float pos = incr[s] * inv_scale;
    float angle = pos * theta[d];
    float c = cos(angle), sn = sin(angle);
    int base = hs * head_dim;
    float x0 = data[base + d];
    float x1 = data[base + hf + d];
    data[base + d]        = x0 * c - x1 * sn;
    data[base + hf + d] = x1 * c + x0 * sn;
}

/* LayerNorm with eps 1e-6 (denoiser). Same layout as layernorm_kernel. */
kernel void layernorm6_kernel(
    device const float *in      [[buffer(0)]],
    device float       *out     [[buffer(1)]],
    device const float *weight  [[buffer(2)]],
    device const float *bias    [[buffer(3)]],
    constant int       &n       [[buffer(4)]],
    constant int       &dim     [[buffer(5)]],
    constant int       &has_weight [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int row = gid.y; int tid = gid.x;
    if (row >= n) return;
    int tpr = 32;
    float ps = 0.0f;
    for (int i = tid; i < dim; i += tpr) ps += in[row*dim+i];
    float mean = simd_sum(ps)/float(dim);
    float pv = 0.0f;
    for (int i = tid; i < dim; i += tpr){ float d=in[row*dim+i]-mean; pv+=d*d; }
    float inv = rsqrt(simd_sum(pv)/float(dim) + 1e-6f);
    for (int i = tid; i < dim; i += tpr){ float v=(in[row*dim+i]-mean)*inv; if(has_weight)v=v*weight[i]+bias[i]; out[row*dim+i]=v; }
}
