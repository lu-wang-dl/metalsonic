/*
 * metal.h — Metal GPU compute interface for Supertonic TTS.
 *
 * All heavy ops dispatch to Metal compute shaders via shared command buffers.
 * The API mirrors CPU ops in engine.h but operates on MTLBuffer-backed tensors.
 */

#ifndef METAL_H
#define METAL_H

#include "engine.h"

typedef struct st_metal_ctx st_metal_ctx;

/* Initialize Metal: device, command queue, shader library. */
st_metal_ctx *st_metal_init(const char *metallib_path);
void          st_metal_free(st_metal_ctx *ctx);

/* Upload CPU tensor data → GPU (creates MTLBuffer, stores in t->metal_buf). */
void st_metal_upload(st_metal_ctx *ctx, st_tensor *t);

/* Download GPU → CPU (copies metal_buf contents back to t->data). */
void st_metal_download(st_metal_ctx *ctx, st_tensor *t);

/* Allocate a GPU-only tensor (no CPU data needed). */
st_tensor *st_metal_alloc(st_metal_ctx *ctx, int ndim, const int64_t *shape);

/* ─── GPU Compute Operations ──────────────────────────────────── */

/* Conv1D with groups/dilation. In and out must be on GPU. */
void st_metal_conv1d(st_metal_ctx *ctx,
                     st_tensor *out, const st_tensor *in,
                     const st_tensor *weight, const st_tensor *bias,
                     int in_channels, int out_channels, int length,
                     int kernel, int dilation, int groups);

/* Layer normalization over last dimension. */
void st_metal_layernorm(st_metal_ctx *ctx,
                        st_tensor *out, const st_tensor *in,
                        const st_tensor *weight, const st_tensor *bias,
                        int n, int dim);

/* GELU activation (in-place OK if out == in). */
void st_metal_gelu(st_metal_ctx *ctx, st_tensor *out, const st_tensor *in, int n);

/* Linear: out = in @ weight^T + bias. */
void st_metal_linear(st_metal_ctx *ctx,
                     st_tensor *out, const st_tensor *in,
                     const st_tensor *weight, const st_tensor *bias,
                     int batch, int in_features, int out_features);

/* Multi-head attention with optional rotary PE. */
void st_metal_attention(st_metal_ctx *ctx,
                        st_tensor *out,
                        const st_tensor *q, const st_tensor *k, const st_tensor *v,
                        int n_heads, int head_dim, int seq_q, int seq_kv,
                        int use_rotary, float rope_base, float rope_scale);

/* Multi-head attention with GQA support.
 * kv_group = n_heads / n_kv_heads (1 for standard MHA, 2 for 8Q/4KV). */
void st_metal_attention_gqa(st_metal_ctx *ctx,
                            st_tensor *out,
                            const st_tensor *q, const st_tensor *k, const st_tensor *v,
                            int n_heads, int head_dim, int seq_q, int seq_kv,
                            int kv_group,
                            int use_rotary, float rope_base, float rope_scale);

/* RoPE with precomputed theta[head_dim/2] and increments[seq] arrays. */
void st_metal_rope_theta(st_metal_ctx *ctx,
                         st_tensor *data,
                         const st_tensor *theta,
                         const st_tensor *incr,
                         int n_heads, int seq, int head_dim);

/* Reshape [seq, n_heads*head_dim] -> [n_heads, seq, head_dim]. */
void st_metal_reshape_heads(st_metal_ctx *ctx,
                            st_tensor *out, const st_tensor *in,
                            int seq, int n_heads, int head_dim);

/* Unreshape [n_heads, seq, head_dim] -> [seq, n_heads*head_dim]. */
void st_metal_unreshape_heads(st_metal_ctx *ctx,
                              st_tensor *out, const st_tensor *in,
                              int seq, int n_heads, int head_dim);

/* Linear ONNX: out = in @ W + bias, W is [in_features, out_features]. */
void st_metal_linear_onnx(st_metal_ctx *ctx,
                          st_tensor *out, const st_tensor *in,
                          const st_tensor *weight, const st_tensor *bias,
                          int batch, int in_features, int out_features);

/* Element-wise add: out = a + b (in-place OK). */
void st_metal_add(st_metal_ctx *ctx, st_tensor *out,
                  const st_tensor *a, const st_tensor *b, int n);

/* Element-wise multiply: out = a * b (in-place OK). */
void st_metal_mul(st_metal_ctx *ctx, st_tensor *out,
                  const st_tensor *a, const st_tensor *b, int n);

/* Causal conv1d (edge-replication padding, left_pad = (kernel-1)*dilation) */
void st_metal_conv1d_causal(st_metal_ctx *ctx,
                            st_tensor *out, const st_tensor *in,
                            const st_tensor *weight, const st_tensor *bias,
                            int in_channels, int out_channels, int length,
                            int kernel, int dilation, int groups);

/* Batch normalization */
void st_metal_batchnorm(st_metal_ctx *ctx,
                        st_tensor *out, const st_tensor *in,
                        const st_tensor *weight, const st_tensor *bias,
                        const st_tensor *running_mean, const st_tensor *running_var,
                        int channels, int length, float eps);

/* PReLU activation (alpha_count: 1 for scalar, channels for per-channel) */
void st_metal_prelu(st_metal_ctx *ctx,
                    st_tensor *out, const st_tensor *in,
                    const st_tensor *alpha,
                    int channels, int length);

/* Channel-wise scale: out[ch,t] = in[ch,t] * scale[ch] */
void st_metal_scale_channels(st_metal_ctx *ctx,
                             st_tensor *out, const st_tensor *in,
                             const st_tensor *scale,
                             int channels, int length);

/* Broadcast add bias per channel in-place: data[c,t] += bias[c] */
void st_metal_bias_channels(st_metal_ctx *ctx, st_tensor *data,
                            const st_tensor *bias, int channels, int length);

/* GPU transpose: [rows, cols] → [cols, rows] */
void st_metal_transpose(st_metal_ctx *ctx, st_tensor *out, const st_tensor *in,
                         int rows, int cols);

/* Buffer pool */
st_tensor *st_metal_pool_get(st_metal_ctx *ctx, int ndim, const int64_t *shape);
void st_metal_pool_release(st_metal_ctx *ctx, st_tensor *t);
void st_metal_pool_clear(st_metal_ctx *ctx);

/* Batch mode: reuse a single encoder across multiple dispatches,
 * eliminating per-dispatch pipeline barriers. */
void st_metal_batch_begin(st_metal_ctx *ctx);
void st_metal_batch_end(st_metal_ctx *ctx);

/* MPS GEMM: C[M,N] = A[M,K] × B[K,N] using Apple AMX coprocessor.
 * Caches MPSMatrixMultiplication objects by (M,N,K) triple. */
void st_metal_gemm(st_metal_ctx *ctx,
                   st_tensor *C, const st_tensor *A, const st_tensor *B,
                   int M, int N, int K);

/* Wait for all enqueued GPU work to complete.
 * If in batch mode, ends the batch encoder first. */
void st_metal_sync(st_metal_ctx *ctx);

/* ─── denoise2 GPU helpers ──────────────────────────────────────── */
void st_metal_gelu_erf(st_metal_ctx *ctx, st_tensor *out, const st_tensor *in, int n);
void st_metal_tanh(st_metal_ctx *ctx, st_tensor *out, const st_tensor *in, int n);
void st_metal_dwconv_edge(st_metal_ctx *ctx, st_tensor *out, const st_tensor *in,
                          const st_tensor *weight, const st_tensor *bias,
                          int channels, int length, int kernel, int dilation);
void st_metal_rope_half_norm(st_metal_ctx *ctx, st_tensor *data,
                             const st_tensor *theta, const st_tensor *incr,
                             int n_heads, int seq, int head_dim, float inv_scale);

void st_metal_layernorm6(st_metal_ctx *ctx, st_tensor *out, const st_tensor *in,
                         const st_tensor *weight, const st_tensor *bias, int n, int dim);

#endif /* METAL_H */
