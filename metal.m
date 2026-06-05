/*
 * metal.m — Metal GPU compute backend for Supertonic TTS.
 *
 * Manages device, command queue, pipeline states, and dispatches
 * compute kernels for all heavy ops (conv1d, layernorm, gelu, linear,
 * attention, elementwise).
 *
 * Design notes:
 * - Single command buffer per "step" to batch small kernels.
 * - Weight tensors uploaded once at load time, kept resident.
 * - Activation tensors allocated from a pool to reduce allocation overhead.
 */

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "metal.h"
#include <stdio.h>
#include <string.h>

/* ─── Kernel parameter structs (must match ops.metal) ─────────── */

typedef struct {
    int in_channels, out_channels, length, kernel_size, dilation, groups;
    int in_per_group, out_per_group, pad;
    int has_bias;
} ConvParams;

typedef struct {
    int n, dim;
} NormParams;

typedef struct {
    int count;
} ElemParams;

typedef struct {
    int batch, in_features, out_features;
} LinearParams;

typedef struct {
    int n_heads, head_dim, seq_q, seq_kv;
    float scale;
    int kv_group;  /* GQA: n_heads_q / n_heads_kv (1 for MHA) */
} AttnParams;

typedef struct {
    int n_heads, head_dim, seq_len;
    float base, inv_scale;
} RopeParams;

/* ─── Buffer Pool ─────────────────────────────────────────────── */

#define POOL_MAX 64

typedef struct {
    id<MTLBuffer> buf;
    uint64_t size;
    int in_use;
} pool_entry;

/* ─── Metal Context ───────────────────────────────────────────── */

struct st_metal_ctx {
    id<MTLDevice>       device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary>      library;

    /* Pipeline states (created once) */
    id<MTLComputePipelineState> ps_conv1d;
    id<MTLComputePipelineState> ps_conv1d_dw;
    id<MTLComputePipelineState> ps_layernorm;
    id<MTLComputePipelineState> ps_gelu;
    id<MTLComputePipelineState> ps_linear;
    id<MTLComputePipelineState> ps_attn_scores;
    id<MTLComputePipelineState> ps_attn_softmax;
    id<MTLComputePipelineState> ps_attn_values;
    id<MTLComputePipelineState> ps_rope;
    id<MTLComputePipelineState> ps_add;
    id<MTLComputePipelineState> ps_mul;
    id<MTLComputePipelineState> ps_conv1d_causal;
    id<MTLComputePipelineState> ps_conv1d_causal_dw;
    id<MTLComputePipelineState> ps_batchnorm;
    id<MTLComputePipelineState> ps_prelu;
    id<MTLComputePipelineState> ps_scale_channels;
    id<MTLComputePipelineState> ps_bias_channels;
    id<MTLComputePipelineState> ps_transpose;
    id<MTLComputePipelineState> ps_conv1d_pw;
    id<MTLComputePipelineState> ps_rope_theta;
    id<MTLComputePipelineState> ps_reshape_heads;
    id<MTLComputePipelineState> ps_unreshape_heads;
    id<MTLComputePipelineState> ps_linear_onnx;
    /* denoise2 GPU path */
    id<MTLComputePipelineState> ps_gelu_erf;
    id<MTLComputePipelineState> ps_tanh;
    id<MTLComputePipelineState> ps_dwconv_edge;
    id<MTLComputePipelineState> ps_rope_half_norm;
    id<MTLComputePipelineState> ps_layernorm6;

    /* Reusable command buffer (committed on sync) */
    id<MTLCommandBuffer> cmd_buf;

    /* Batch mode: reuse a single encoder across multiple dispatches */
    id<MTLComputeCommandEncoder> batch_enc;
    int in_batch;

    /* Buffer pool for reducing allocation overhead */
    pool_entry pool[POOL_MAX];
    int pool_count;

    /* MPS GEMM kernel cache */
#define MPS_GEMM_CACHE_MAX 16
    struct {
        int M, N, K;
        MPSMatrixMultiplication *gemm;
    } mps_gemm_cache[MPS_GEMM_CACHE_MAX];
    int mps_gemm_count;
};

/* ─── Helpers ─────────────────────────────────────────────────── */

static id<MTLComputePipelineState> make_pipeline(st_metal_ctx *ctx, const char *name) {
    NSString *ns_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [ctx->library newFunctionWithName:ns_name];
    if (!fn) {
        fprintf(stderr, "metal: kernel '%s' not found in library\n", name);
        return nil;
    }
    NSError *error = nil;
    id<MTLComputePipelineState> ps = [ctx->device newComputePipelineStateWithFunction:fn error:&error];
    if (!ps) {
        fprintf(stderr, "metal: failed to create pipeline for '%s': %s\n",
                name, [[error localizedDescription] UTF8String]);
    }
    return ps;
}

static void ensure_cmd_buf(st_metal_ctx *ctx) {
    if (!ctx->cmd_buf) {
        ctx->cmd_buf = [ctx->queue commandBuffer];
    }
}

static id<MTLBuffer> get_metal_buf(st_metal_ctx *ctx __unused, const st_tensor *t) {
    return (__bridge id<MTLBuffer>)t->metal_buf;
}

/* ─── Init / Free ─────────────────────────────────────────────── */

st_metal_ctx *st_metal_init(const char *metallib_path) {
    st_metal_ctx *ctx = calloc(1, sizeof(st_metal_ctx));

    ctx->device = MTLCreateSystemDefaultDevice();
    if (!ctx->device) {
        fprintf(stderr, "metal: no Metal device found\n");
        free(ctx);
        return NULL;
    }

    ctx->queue = [ctx->device newCommandQueue];

    /* Load compiled metal library */
    NSError *error = nil;
    NSString *path = [NSString stringWithUTF8String:metallib_path];
    NSURL *url = [NSURL fileURLWithPath:path];
    ctx->library = [ctx->device newLibraryWithURL:url error:&error];
    if (!ctx->library) {
        fprintf(stderr, "metal: failed to load %s: %s\n",
                metallib_path, [[error localizedDescription] UTF8String]);
        free(ctx);
        return NULL;
    }

    /* Create all pipeline states */
    ctx->ps_conv1d      = make_pipeline(ctx, "conv1d_kernel");
    ctx->ps_conv1d_dw   = make_pipeline(ctx, "conv1d_depthwise_kernel");
    ctx->ps_layernorm   = make_pipeline(ctx, "layernorm_kernel");
    ctx->ps_gelu        = make_pipeline(ctx, "gelu_kernel");
    ctx->ps_linear      = make_pipeline(ctx, "linear_kernel");
    ctx->ps_attn_scores = make_pipeline(ctx, "attn_scores_kernel");
    ctx->ps_attn_softmax = make_pipeline(ctx, "attn_softmax_kernel");
    ctx->ps_attn_values = make_pipeline(ctx, "attn_values_kernel");
    ctx->ps_rope        = make_pipeline(ctx, "rope_kernel");
    ctx->ps_add         = make_pipeline(ctx, "add_kernel");
    ctx->ps_mul         = make_pipeline(ctx, "mul_kernel");
    ctx->ps_conv1d_causal    = make_pipeline(ctx, "conv1d_causal_kernel");
    ctx->ps_conv1d_causal_dw = make_pipeline(ctx, "conv1d_causal_depthwise_kernel");
    ctx->ps_batchnorm        = make_pipeline(ctx, "batchnorm_kernel");
    ctx->ps_prelu            = make_pipeline(ctx, "prelu_kernel");
    ctx->ps_scale_channels   = make_pipeline(ctx, "scale_channels_kernel");
    ctx->ps_bias_channels    = make_pipeline(ctx, "bias_channels_kernel");
    ctx->ps_transpose        = make_pipeline(ctx, "transpose_2d_kernel");
    ctx->ps_conv1d_pw        = make_pipeline(ctx, "conv1d_pointwise_kernel");
    ctx->ps_rope_theta       = make_pipeline(ctx, "rope_theta_kernel");
    ctx->ps_reshape_heads    = make_pipeline(ctx, "reshape_heads_kernel");
    ctx->ps_unreshape_heads  = make_pipeline(ctx, "unreshape_heads_kernel");
    ctx->ps_linear_onnx      = make_pipeline(ctx, "linear_onnx_kernel");
    ctx->ps_gelu_erf         = make_pipeline(ctx, "gelu_erf_kernel");
    ctx->ps_tanh             = make_pipeline(ctx, "tanh_kernel");
    ctx->ps_dwconv_edge      = make_pipeline(ctx, "dwconv_edge_kernel");
    ctx->ps_rope_half_norm   = make_pipeline(ctx, "rope_half_norm_kernel");
    ctx->ps_layernorm6       = make_pipeline(ctx, "layernorm6_kernel");

    fprintf(stderr, "Metal initialized: %s, unified memory: %luMB\n",
            [[ctx->device name] UTF8String],
            (unsigned long)([ctx->device recommendedMaxWorkingSetSize] / (1024*1024)));

    return ctx;
}

void st_metal_free(st_metal_ctx *ctx) {
    if (!ctx) return;
    /* Release cached MPS GEMM kernels */
    for (int i = 0; i < ctx->mps_gemm_count; i++) {
        ctx->mps_gemm_cache[i].gemm = nil;
    }
    ctx->mps_gemm_count = 0;
    /* ARC handles Metal object releases */
    free(ctx);
}

/* ─── Tensor Upload / Download ────────────────────────────────── */

void st_metal_upload(st_metal_ctx *ctx, st_tensor *t) {
    if (t->metal_buf) return;  /* already on GPU */
    size_t size = t->numel * sizeof(float);
    id<MTLBuffer> buf = [ctx->device newBufferWithBytes:t->data
                                                 length:size
                                                options:MTLResourceStorageModeShared];
    t->metal_buf = (__bridge_retained void *)buf;
}

void st_metal_download(st_metal_ctx *ctx, st_tensor *t) {
    (void)ctx;
    if (!t->metal_buf) return;
    id<MTLBuffer> buf = get_metal_buf(ctx, t);
    memcpy(t->data, [buf contents], t->numel * sizeof(float));
}

st_tensor *st_metal_alloc(st_metal_ctx *ctx, int ndim, const int64_t *shape) {
    st_tensor *t = st_tensor_alloc(ndim, shape);
    size_t size = t->numel * sizeof(float);
    id<MTLBuffer> buf = [ctx->device newBufferWithLength:size
                                                 options:MTLResourceStorageModeShared];
    t->metal_buf = (__bridge_retained void *)buf;
    t->data = (float *)[buf contents];  /* point directly at shared memory */
    return t;
}

/* ─── GPU Dispatch Helpers ────────────────────────────────────── */

#define DISPATCH_1D(ctx, ps, n, ...) do { \
    ensure_cmd_buf(ctx); \
    id<MTLComputeCommandEncoder> enc; \
    if (ctx->in_batch) { enc = ctx->batch_enc; } \
    else { enc = [ctx->cmd_buf computeCommandEncoder]; } \
    [enc setComputePipelineState:ps]; \
    __VA_ARGS__; \
    NSUInteger tpg = MIN((NSUInteger)(ps).maxTotalThreadsPerThreadgroup, (NSUInteger)256); \
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) \
        threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)]; \
    if (!ctx->in_batch) { [enc endEncoding]; } \
} while(0)

#define DISPATCH_2D(ctx, ps, nx, ny, ...) do { \
    ensure_cmd_buf(ctx); \
    id<MTLComputeCommandEncoder> enc; \
    if (ctx->in_batch) { enc = ctx->batch_enc; } \
    else { enc = [ctx->cmd_buf computeCommandEncoder]; } \
    [enc setComputePipelineState:ps]; \
    __VA_ARGS__; \
    NSUInteger tpg = MIN((NSUInteger)(ps).maxTotalThreadsPerThreadgroup, (NSUInteger)256); \
    NSUInteger tx = MIN(tpg, (NSUInteger)32); \
    NSUInteger ty = tpg / tx; \
    [enc dispatchThreads:MTLSizeMake(nx, ny, 1) \
        threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)]; \
    if (!ctx->in_batch) { [enc endEncoding]; } \
} while(0)

/* Dispatch with explicit threadgroup size (for simd-width-locked kernels) */
#define DISPATCH_2D_TG(ctx, ps, nx, ny, tgx, tgy, ...) do { \
    ensure_cmd_buf(ctx); \
    id<MTLComputeCommandEncoder> enc; \
    if (ctx->in_batch) { enc = ctx->batch_enc; } \
    else { enc = [ctx->cmd_buf computeCommandEncoder]; } \
    [enc setComputePipelineState:ps]; \
    __VA_ARGS__; \
    [enc dispatchThreads:MTLSizeMake(nx, ny, 1) \
        threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1)]; \
    if (!ctx->in_batch) { [enc endEncoding]; } \
} while(0)

/* ─── MPS GEMM (AMX-accelerated matrix multiply) ─────────────── */

void st_metal_gemm(st_metal_ctx *ctx,
                   st_tensor *C, const st_tensor *A, const st_tensor *B,
                   int M, int N, int K) {
    ensure_cmd_buf(ctx);

    /* MPS creates its own encoder, so pause any active batch encoder */
    int was_in_batch = ctx->in_batch;
    if (was_in_batch && ctx->batch_enc) {
        [ctx->batch_enc endEncoding];
        ctx->batch_enc = nil;
    }

    /* Look up or create cached MPSMatrixMultiplication */
    MPSMatrixMultiplication *gemm = nil;
    for (int i = 0; i < ctx->mps_gemm_count; i++) {
        if (ctx->mps_gemm_cache[i].M == M &&
            ctx->mps_gemm_cache[i].N == N &&
            ctx->mps_gemm_cache[i].K == K) {
            gemm = ctx->mps_gemm_cache[i].gemm;
            break;
        }
    }
    if (!gemm && ctx->mps_gemm_count < MPS_GEMM_CACHE_MAX) {
        gemm = [[MPSMatrixMultiplication alloc]
            initWithDevice:ctx->device
            transposeLeft:NO transposeRight:NO
            resultRows:M resultColumns:N interiorColumns:K
            alpha:1.0 beta:0.0];
        int idx = ctx->mps_gemm_count++;
        ctx->mps_gemm_cache[idx].M = M;
        ctx->mps_gemm_cache[idx].N = N;
        ctx->mps_gemm_cache[idx].K = K;
        ctx->mps_gemm_cache[idx].gemm = gemm;
    }

    /* Create MPSMatrix descriptors wrapping existing Metal buffers (zero-copy) */
    MPSMatrixDescriptor *dA = [MPSMatrixDescriptor
        matrixDescriptorWithRows:M columns:K rowBytes:K * sizeof(float)
        dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *dB = [MPSMatrixDescriptor
        matrixDescriptorWithRows:K columns:N rowBytes:N * sizeof(float)
        dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *dC = [MPSMatrixDescriptor
        matrixDescriptorWithRows:M columns:N rowBytes:N * sizeof(float)
        dataType:MPSDataTypeFloat32];

    MPSMatrix *matA = [[MPSMatrix alloc] initWithBuffer:get_metal_buf(ctx, A) descriptor:dA];
    MPSMatrix *matB = [[MPSMatrix alloc] initWithBuffer:get_metal_buf(ctx, B) descriptor:dB];
    MPSMatrix *matC = [[MPSMatrix alloc] initWithBuffer:get_metal_buf(ctx, C) descriptor:dC];

    [gemm encodeToCommandBuffer:ctx->cmd_buf
                     leftMatrix:matA
                    rightMatrix:matB
                   resultMatrix:matC];

    /* Resume batch encoder if we paused it */
    if (was_in_batch) {
        ctx->batch_enc = [ctx->cmd_buf computeCommandEncoder];
    }
}

/* ─── Conv1D ──────────────────────────────────────────────────── */

void st_metal_conv1d(st_metal_ctx *ctx,
                     st_tensor *out, const st_tensor *in,
                     const st_tensor *weight, const st_tensor *bias,
                     int in_channels, int out_channels, int length,
                     int kernel, int dilation, int groups) {
    /* Fast path: pointwise (k=1, groups=1) */
    if (kernel == 1 && groups == 1) {
        /* Use MPS GEMM for large matrices (AMX coprocessor) */
        if (out_channels >= 512 && in_channels >= 512) {
            /* W[out_ch, in_ch] × in[in_ch, L] = out[out_ch, L] */
            st_metal_gemm(ctx, out, weight, in, out_channels, length, in_channels);
            if (bias) {
                st_metal_bias_channels(ctx, out, bias, out_channels, length);
            }
            return;
        }
        /* Fall through to custom float4 kernel for smaller cases */
        int has_bias = (bias != NULL);
        DISPATCH_2D(ctx, ctx->ps_conv1d_pw, length, out_channels,
            [enc setBuffer:get_metal_buf(ctx, out)    offset:0 atIndex:0];
            [enc setBuffer:get_metal_buf(ctx, in)     offset:0 atIndex:1];
            [enc setBuffer:get_metal_buf(ctx, weight) offset:0 atIndex:2];
            [enc setBuffer:get_metal_buf(ctx, bias ? bias : weight) offset:0 atIndex:3];
            [enc setBytes:&in_channels  length:sizeof(int) atIndex:4];
            [enc setBytes:&out_channels length:sizeof(int) atIndex:5];
            [enc setBytes:&length       length:sizeof(int) atIndex:6];
            [enc setBytes:&has_bias     length:sizeof(int) atIndex:7];
        );
        return;
    }

    ConvParams params = {
        .in_channels = in_channels,
        .out_channels = out_channels,
        .length = length,
        .kernel_size = kernel,
        .dilation = dilation,
        .groups = groups,
        .in_per_group = in_channels / groups,
        .out_per_group = out_channels / groups,
        .pad = (kernel - 1) * dilation / 2,
        .has_bias = (bias != NULL),
    };

    int is_depthwise = (groups == in_channels && groups == out_channels);
    id<MTLComputePipelineState> ps = is_depthwise ? ctx->ps_conv1d_dw : ctx->ps_conv1d;

    DISPATCH_2D(ctx, ps, length, out_channels,
        [enc setBuffer:get_metal_buf(ctx, out)    offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, in)     offset:0 atIndex:1];
        [enc setBuffer:get_metal_buf(ctx, weight) offset:0 atIndex:2];
        [enc setBuffer:get_metal_buf(ctx, bias ? bias : weight) offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
    );
}

/* ─── LayerNorm ───────────────────────────────────────────────── */

void st_metal_layernorm(st_metal_ctx *ctx,
                        st_tensor *out, const st_tensor *in,
                        const st_tensor *weight, const st_tensor *bias,
                        int n, int dim) {
    int has_weight = (weight != NULL);

    DISPATCH_2D_TG(ctx, ctx->ps_layernorm, 32, n, 32, 1,
        [enc setBuffer:get_metal_buf(ctx, in)     offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, out)    offset:0 atIndex:1];
        [enc setBuffer:get_metal_buf(ctx, weight ? weight : in) offset:0 atIndex:2];
        [enc setBuffer:get_metal_buf(ctx, bias ? bias : in)     offset:0 atIndex:3];
        [enc setBytes:&n length:sizeof(int) atIndex:4];
        [enc setBytes:&dim length:sizeof(int) atIndex:5];
        [enc setBytes:&has_weight length:sizeof(int) atIndex:6];
    );
}

/* ─── GELU ────────────────────────────────────────────────────── */

void st_metal_gelu(st_metal_ctx *ctx, st_tensor *out, const st_tensor *in, int n) {
    ElemParams params = { .count = n };

    DISPATCH_1D(ctx, ctx->ps_gelu, n,
        [enc setBuffer:get_metal_buf(ctx, out) offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, in)  offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
    );
}

/* ─── Linear ──────────────────────────────────────────────────── */

void st_metal_linear(st_metal_ctx *ctx,
                     st_tensor *out, const st_tensor *in,
                     const st_tensor *weight, const st_tensor *bias,
                     int batch, int in_features, int out_features) {
    int has_bias = (bias != NULL);

    DISPATCH_2D(ctx, ctx->ps_linear, out_features, batch,
        [enc setBuffer:get_metal_buf(ctx, in)     offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, out)    offset:0 atIndex:1];
        [enc setBuffer:get_metal_buf(ctx, weight) offset:0 atIndex:2];
        [enc setBuffer:get_metal_buf(ctx, bias ? bias : weight) offset:0 atIndex:3];
        [enc setBytes:&batch length:sizeof(int) atIndex:4];
        [enc setBytes:&in_features length:sizeof(int) atIndex:5];
        [enc setBytes:&out_features length:sizeof(int) atIndex:6];
        [enc setBytes:&has_bias length:sizeof(int) atIndex:7];
    );
}

/* ─── Attention ───────────────────────────────────────────────── */

void st_metal_attention(st_metal_ctx *ctx,
                        st_tensor *out,
                        const st_tensor *q, const st_tensor *k, const st_tensor *v,
                        int n_heads, int head_dim, int seq_q, int seq_kv,
                        int use_rotary, float rope_base, float rope_scale) {
    st_metal_attention_gqa(ctx, out, q, k, v, n_heads, head_dim, seq_q, seq_kv,
                           1 /* kv_group=1: standard MHA */, use_rotary, rope_base, rope_scale);
}

void st_metal_attention_gqa(st_metal_ctx *ctx,
                            st_tensor *out,
                            const st_tensor *q, const st_tensor *k, const st_tensor *v,
                            int n_heads, int head_dim, int seq_q, int seq_kv,
                            int kv_group,
                            int use_rotary, float rope_base, float rope_scale) {
    /* Optional RoPE (standard frequency-based) */
    if (use_rotary) {
        int n_heads_kv = n_heads / kv_group;
        RopeParams rp = {
            .n_heads = n_heads, .head_dim = head_dim, .seq_len = seq_q,
            .base = rope_base, .inv_scale = rope_scale
        };
        DISPATCH_2D(ctx, ctx->ps_rope, head_dim / 2, n_heads * seq_q,
            [enc setBuffer:get_metal_buf(ctx, q) offset:0 atIndex:0];
            [enc setBytes:&rp length:sizeof(rp) atIndex:1];
        );
        RopeParams rk = rp;
        rk.n_heads = n_heads_kv;
        rk.seq_len = seq_kv;
        DISPATCH_2D(ctx, ctx->ps_rope, head_dim / 2, n_heads_kv * seq_kv,
            [enc setBuffer:get_metal_buf(ctx, k) offset:0 atIndex:0];
            [enc setBytes:&rk length:sizeof(rk) atIndex:1];
        );
    }

    AttnParams ap = {
        .n_heads = n_heads, .head_dim = head_dim,
        .seq_q = seq_q, .seq_kv = seq_kv,
        .scale = 1.0f / sqrtf((float)head_dim),
        .kv_group = kv_group
    };

    /* Allocate scores buffer: [n_heads, seq_q, seq_kv] */
    int64_t scores_shape[] = { n_heads, seq_q, seq_kv };
    st_tensor *scores = st_metal_pool_get(ctx, 3, scores_shape);

    /* Compute scores = Q @ K^T * scale (GQA-aware) */
    DISPATCH_2D(ctx, ctx->ps_attn_scores, seq_kv, n_heads * seq_q,
        [enc setBuffer:get_metal_buf(ctx, scores) offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, q)      offset:0 atIndex:1];
        [enc setBuffer:get_metal_buf(ctx, k)      offset:0 atIndex:2];
        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
    );

    /* Softmax each row */
    int softmax_rows = n_heads * seq_q;
    int softmax_cols = seq_kv;
    DISPATCH_2D_TG(ctx, ctx->ps_attn_softmax, 32, softmax_rows, 32, 1,
        [enc setBuffer:get_metal_buf(ctx, scores) offset:0 atIndex:0];
        [enc setBytes:&softmax_rows length:sizeof(int) atIndex:1];
        [enc setBytes:&softmax_cols length:sizeof(int) atIndex:2];
    );

    /* Output = scores @ V (GQA-aware) */
    DISPATCH_2D(ctx, ctx->ps_attn_values, head_dim, n_heads * seq_q,
        [enc setBuffer:get_metal_buf(ctx, out)    offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, scores) offset:0 atIndex:1];
        [enc setBuffer:get_metal_buf(ctx, v)      offset:0 atIndex:2];
        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
    );

    st_metal_pool_release(ctx, scores);
}

/* ─── RoPE with precomputed theta/increments ──────────────────── */

void st_metal_rope_theta(st_metal_ctx *ctx,
                         st_tensor *data,
                         const st_tensor *theta,
                         const st_tensor *incr,
                         int n_heads, int seq, int head_dim) {
    DISPATCH_2D(ctx, ctx->ps_rope_theta, head_dim / 2, n_heads * seq,
        [enc setBuffer:get_metal_buf(ctx, data)  offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, theta) offset:0 atIndex:1];
        [enc setBuffer:get_metal_buf(ctx, incr)  offset:0 atIndex:2];
        [enc setBytes:&n_heads  length:sizeof(int) atIndex:3];
        [enc setBytes:&seq      length:sizeof(int) atIndex:4];
        [enc setBytes:&head_dim length:sizeof(int) atIndex:5];
    );
}

/* ─── Reshape Heads ───────────────────────────────────────────── */

void st_metal_reshape_heads(st_metal_ctx *ctx,
                            st_tensor *out, const st_tensor *in,
                            int seq, int n_heads, int head_dim) {
    DISPATCH_2D(ctx, ctx->ps_reshape_heads, head_dim, n_heads * seq,
        [enc setBuffer:get_metal_buf(ctx, in)  offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, out) offset:0 atIndex:1];
        [enc setBytes:&seq      length:sizeof(int) atIndex:2];
        [enc setBytes:&n_heads  length:sizeof(int) atIndex:3];
        [enc setBytes:&head_dim length:sizeof(int) atIndex:4];
    );
}

void st_metal_unreshape_heads(st_metal_ctx *ctx,
                              st_tensor *out, const st_tensor *in,
                              int seq, int n_heads, int head_dim) {
    DISPATCH_2D(ctx, ctx->ps_unreshape_heads, head_dim, n_heads * seq,
        [enc setBuffer:get_metal_buf(ctx, in)  offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, out) offset:0 atIndex:1];
        [enc setBytes:&seq      length:sizeof(int) atIndex:2];
        [enc setBytes:&n_heads  length:sizeof(int) atIndex:3];
        [enc setBytes:&head_dim length:sizeof(int) atIndex:4];
    );
}

/* ─── Linear ONNX ─────────────────────────────────────────────── */

void st_metal_linear_onnx(st_metal_ctx *ctx,
                          st_tensor *out, const st_tensor *in,
                          const st_tensor *weight, const st_tensor *bias,
                          int batch, int in_features, int out_features) {
    int has_bias = (bias != NULL);

    DISPATCH_2D(ctx, ctx->ps_linear_onnx, out_features, batch,
        [enc setBuffer:get_metal_buf(ctx, in)     offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, out)    offset:0 atIndex:1];
        [enc setBuffer:get_metal_buf(ctx, weight) offset:0 atIndex:2];
        [enc setBuffer:get_metal_buf(ctx, bias ? bias : weight) offset:0 atIndex:3];
        [enc setBytes:&batch length:sizeof(int) atIndex:4];
        [enc setBytes:&in_features length:sizeof(int) atIndex:5];
        [enc setBytes:&out_features length:sizeof(int) atIndex:6];
        [enc setBytes:&has_bias length:sizeof(int) atIndex:7];
    );
}

/* ─── Elementwise ─────────────────────────────────────────────── */

void st_metal_add(st_metal_ctx *ctx, st_tensor *out,
                  const st_tensor *a, const st_tensor *b, int n) {
    ElemParams params = { .count = n };
    DISPATCH_1D(ctx, ctx->ps_add, n,
        [enc setBuffer:get_metal_buf(ctx, out) offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, a)   offset:0 atIndex:1];
        [enc setBuffer:get_metal_buf(ctx, b)   offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
    );
}

void st_metal_mul(st_metal_ctx *ctx, st_tensor *out,
                  const st_tensor *a, const st_tensor *b, int n) {
    ElemParams params = { .count = n };
    DISPATCH_1D(ctx, ctx->ps_mul, n,
        [enc setBuffer:get_metal_buf(ctx, out) offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, a)   offset:0 atIndex:1];
        [enc setBuffer:get_metal_buf(ctx, b)   offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
    );
}

/* ─── Causal Conv1D ───────────────────────────────────────────── */

void st_metal_conv1d_causal(st_metal_ctx *ctx,
                            st_tensor *out, const st_tensor *in,
                            const st_tensor *weight, const st_tensor *bias,
                            int in_channels, int out_channels, int length,
                            int kernel, int dilation, int groups) {
    /* Fast path: pointwise (k=1, groups=1) */
    if (kernel == 1 && groups == 1) {
        /* Use MPS GEMM for large matrices (AMX coprocessor) */
        if (out_channels >= 512 && in_channels >= 512) {
            /* W[out_ch, in_ch] × in[in_ch, L] = out[out_ch, L] */
            st_metal_gemm(ctx, out, weight, in, out_channels, length, in_channels);
            if (bias) {
                st_metal_bias_channels(ctx, out, bias, out_channels, length);
            }
            return;
        }
        /* Fall through to custom float4 kernel for smaller cases */
        int has_bias = (bias != NULL);
        DISPATCH_2D(ctx, ctx->ps_conv1d_pw, length, out_channels,
            [enc setBuffer:get_metal_buf(ctx, out)    offset:0 atIndex:0];
            [enc setBuffer:get_metal_buf(ctx, in)     offset:0 atIndex:1];
            [enc setBuffer:get_metal_buf(ctx, weight) offset:0 atIndex:2];
            [enc setBuffer:get_metal_buf(ctx, bias ? bias : weight) offset:0 atIndex:3];
            [enc setBytes:&in_channels  length:sizeof(int) atIndex:4];
            [enc setBytes:&out_channels length:sizeof(int) atIndex:5];
            [enc setBytes:&length       length:sizeof(int) atIndex:6];
            [enc setBytes:&has_bias     length:sizeof(int) atIndex:7];
        );
        return;
    }

    ConvParams params = {
        .in_channels = in_channels,
        .out_channels = out_channels,
        .length = length,
        .kernel_size = kernel,
        .dilation = dilation,
        .groups = groups,
        .in_per_group = in_channels / groups,
        .out_per_group = out_channels / groups,
        .pad = (kernel - 1) * dilation,  /* stored but not used by causal kernel directly */
        .has_bias = (bias != NULL),
    };

    int is_depthwise = (groups == in_channels && groups == out_channels);
    id<MTLComputePipelineState> ps = is_depthwise ? ctx->ps_conv1d_causal_dw : ctx->ps_conv1d_causal;

    /* Always bind buffer at index 3 — use weight as dummy when no bias */
    DISPATCH_2D(ctx, ps, length, out_channels,
        [enc setBuffer:get_metal_buf(ctx, out)    offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, in)     offset:0 atIndex:1];
        [enc setBuffer:get_metal_buf(ctx, weight) offset:0 atIndex:2];
        [enc setBuffer:get_metal_buf(ctx, bias ? bias : weight) offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
    );
}

/* ─── Batch Normalization ─────────────────────────────────────── */

typedef struct {
    int channels;
    int length;
    float eps;
    int has_weight;
    int has_bias;
} BatchNormParams;

void st_metal_batchnorm(st_metal_ctx *ctx,
                        st_tensor *out, const st_tensor *in,
                        const st_tensor *weight, const st_tensor *bias,
                        const st_tensor *running_mean, const st_tensor *running_var,
                        int channels, int length, float eps) {
    BatchNormParams params = {
        .channels = channels, .length = length, .eps = eps,
        .has_weight = (weight != NULL), .has_bias = (bias != NULL),
    };

    DISPATCH_2D(ctx, ctx->ps_batchnorm, length, channels,
        [enc setBuffer:get_metal_buf(ctx, out)          offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, in)           offset:0 atIndex:1];
        [enc setBuffer:get_metal_buf(ctx, weight ? weight : running_mean) offset:0 atIndex:2];
        [enc setBuffer:get_metal_buf(ctx, bias ? bias : running_mean)     offset:0 atIndex:3];
        [enc setBuffer:get_metal_buf(ctx, running_mean) offset:0 atIndex:4];
        [enc setBuffer:get_metal_buf(ctx, running_var)  offset:0 atIndex:5];
        [enc setBytes:&params length:sizeof(params) atIndex:6];
    );
}

/* ─── PReLU ───────────────────────────────────────────────────── */

typedef struct {
    int channels;
    int length;
    int alpha_count;
} PReLUParams;

void st_metal_prelu(st_metal_ctx *ctx,
                    st_tensor *out, const st_tensor *in,
                    const st_tensor *alpha,
                    int channels, int length) {
    PReLUParams params = {
        .channels = channels,
        .length = length,
        .alpha_count = (int)alpha->numel,
    };

    DISPATCH_2D(ctx, ctx->ps_prelu, length, channels,
        [enc setBuffer:get_metal_buf(ctx, out)   offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, in)    offset:0 atIndex:1];
        [enc setBuffer:get_metal_buf(ctx, alpha) offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
    );
}

/* ─── Channel-wise Scale ──────────────────────────────────────── */

typedef struct {
    int channels;
    int length;
} ScaleParams;

void st_metal_scale_channels(st_metal_ctx *ctx,
                             st_tensor *out, const st_tensor *in,
                             const st_tensor *scale,
                             int channels, int length) {
    ScaleParams params = { .channels = channels, .length = length };

    DISPATCH_2D(ctx, ctx->ps_scale_channels, length, channels,
        [enc setBuffer:get_metal_buf(ctx, out)   offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, in)    offset:0 atIndex:1];
        [enc setBuffer:get_metal_buf(ctx, scale) offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
    );
}

/* ─── Broadcast Bias Add ──────────────────────────────────────── */

void st_metal_bias_channels(st_metal_ctx *ctx, st_tensor *data,
                            const st_tensor *bias, int channels, int length) {
    DISPATCH_2D(ctx, ctx->ps_bias_channels, length, channels,
        [enc setBuffer:get_metal_buf(ctx, data) offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, bias) offset:0 atIndex:1];
        [enc setBytes:&channels length:sizeof(int) atIndex:2];
        [enc setBytes:&length   length:sizeof(int) atIndex:3];
    );
}

/* ─── Transpose ───────────────────────────────────────────────── */

void st_metal_transpose(st_metal_ctx *ctx, st_tensor *out, const st_tensor *in,
                         int rows, int cols) {
    DISPATCH_2D(ctx, ctx->ps_transpose, cols, rows,
        [enc setBuffer:get_metal_buf(ctx, in)  offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, out) offset:0 atIndex:1];
        [enc setBytes:&rows length:sizeof(int) atIndex:2];
        [enc setBytes:&cols length:sizeof(int) atIndex:3];
    );
}

/* ─── Buffer Pool ─────────────────────────────────────────────── */

st_tensor *st_metal_pool_get(st_metal_ctx *ctx, int ndim, const int64_t *shape) {
    /* Compute needed size */
    int64_t numel = 1;
    for (int i = 0; i < ndim; i++) numel *= shape[i];
    uint64_t needed = (uint64_t)numel * sizeof(float);

    /* Find a free buffer with size >= needed */
    for (int i = 0; i < ctx->pool_count; i++) {
        if (!ctx->pool[i].in_use && ctx->pool[i].size >= needed) {
            ctx->pool[i].in_use = 1;
            /* Create tensor pointing at pool buffer */
            st_tensor *t = calloc(1, sizeof(st_tensor));
            t->ndim = ndim;
            t->numel = numel;
            for (int j = 0; j < ndim; j++) t->shape[j] = shape[j];
            t->metal_buf = (__bridge_retained void *)ctx->pool[i].buf;
            t->data = (float *)[ctx->pool[i].buf contents];
            return t;
        }
    }

    /* No suitable buffer found — allocate new */
    if (ctx->pool_count < POOL_MAX) {
        id<MTLBuffer> buf = [ctx->device newBufferWithLength:needed
                                                     options:MTLResourceStorageModeShared];
        int idx = ctx->pool_count++;
        ctx->pool[idx].buf = buf;
        ctx->pool[idx].size = needed;
        ctx->pool[idx].in_use = 1;

        st_tensor *t = calloc(1, sizeof(st_tensor));
        t->ndim = ndim;
        t->numel = numel;
        for (int j = 0; j < ndim; j++) t->shape[j] = shape[j];
        t->metal_buf = (__bridge_retained void *)buf;
        t->data = (float *)[buf contents];
        return t;
    }

    /* Pool full — fall back to regular alloc */
    return st_metal_alloc(ctx, ndim, shape);
}

void st_metal_pool_release(st_metal_ctx *ctx, st_tensor *t) {
    if (!t) return;
    id<MTLBuffer> tbuf = (__bridge id<MTLBuffer>)t->metal_buf;
    for (int i = 0; i < ctx->pool_count; i++) {
        if (ctx->pool[i].buf == tbuf) {
            ctx->pool[i].in_use = 0;
            /* Release the bridged retain, then null out to prevent st_tensor_free from releasing */
            CFRelease(t->metal_buf);
            t->metal_buf = NULL;
            t->data = NULL;
            free(t);
            return;
        }
    }
    /* Not from pool — free normally */
    st_tensor_free(t);
}

void st_metal_pool_clear(st_metal_ctx *ctx) {
    for (int i = 0; i < ctx->pool_count; i++) {
        ctx->pool[i].buf = nil;
        ctx->pool[i].size = 0;
        ctx->pool[i].in_use = 0;
    }
    ctx->pool_count = 0;
}

/* ─── Batch Mode ──────────────────────────────────────────────── */

void st_metal_batch_begin(st_metal_ctx *ctx) {
    if (ctx->in_batch) return;  /* already in batch mode */
    ensure_cmd_buf(ctx);
    ctx->batch_enc = [ctx->cmd_buf computeCommandEncoder];
    ctx->in_batch = 1;
}

void st_metal_batch_end(st_metal_ctx *ctx) {
    if (ctx->batch_enc) {
        [ctx->batch_enc endEncoding];
        ctx->batch_enc = nil;
    }
    ctx->in_batch = 0;
}

/* ─── Sync ────────────────────────────────────────────────────── */

void st_metal_sync(st_metal_ctx *ctx) {
    if (ctx->in_batch) {
        [ctx->batch_enc endEncoding];
        ctx->batch_enc = nil;
        ctx->in_batch = 0;
    }
    if (ctx->cmd_buf) {
        [ctx->cmd_buf commit];
        [ctx->cmd_buf waitUntilCompleted];
        ctx->cmd_buf = nil;
    }
}

/* ─── denoise2 GPU helpers ──────────────────────────────────────── */

void st_metal_gelu_erf(st_metal_ctx *ctx, st_tensor *out, const st_tensor *in, int n) {
    ElemParams params = { .count = n };
    DISPATCH_1D(ctx, ctx->ps_gelu_erf, n,
        [enc setBuffer:get_metal_buf(ctx, out) offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, in)  offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
    );
}

void st_metal_tanh(st_metal_ctx *ctx, st_tensor *out, const st_tensor *in, int n) {
    ElemParams params = { .count = n };
    DISPATCH_1D(ctx, ctx->ps_tanh, n,
        [enc setBuffer:get_metal_buf(ctx, out) offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, in)  offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
    );
}

/* Depthwise conv1d, symmetric edge padding, dilation. in/out [C,L], weight [C,K]. */
void st_metal_dwconv_edge(st_metal_ctx *ctx, st_tensor *out, const st_tensor *in,
                          const st_tensor *weight, const st_tensor *bias,
                          int channels, int length, int kernel, int dilation) {
    ConvParams params = {
        .in_channels = channels, .out_channels = channels, .length = length,
        .kernel_size = kernel, .dilation = dilation, .groups = channels,
        .in_per_group = 1, .out_per_group = 1,
        .pad = (kernel / 2) * dilation, .has_bias = (bias != NULL),
    };
    DISPATCH_2D(ctx, ctx->ps_dwconv_edge, length, channels,
        [enc setBuffer:get_metal_buf(ctx, out)    offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, in)     offset:0 atIndex:1];
        [enc setBuffer:get_metal_buf(ctx, weight) offset:0 atIndex:2];
        [enc setBuffer:get_metal_buf(ctx, bias ? bias : weight) offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
    );
}

/* Rotate-half RoPE, positions normalized by seqnorm (inv_scale = 1/seqnorm).
 * data [n_heads, seq, head_dim] in place. */
void st_metal_rope_half_norm(st_metal_ctx *ctx, st_tensor *data,
                             const st_tensor *theta, const st_tensor *incr,
                             int n_heads, int seq, int head_dim, float inv_scale) {
    DISPATCH_2D(ctx, ctx->ps_rope_half_norm, head_dim / 2, n_heads * seq,
        [enc setBuffer:get_metal_buf(ctx, data)  offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, theta) offset:0 atIndex:1];
        [enc setBuffer:get_metal_buf(ctx, incr)  offset:0 atIndex:2];
        [enc setBytes:&n_heads   length:sizeof(int)   atIndex:3];
        [enc setBytes:&seq       length:sizeof(int)   atIndex:4];
        [enc setBytes:&head_dim  length:sizeof(int)   atIndex:5];
        [enc setBytes:&inv_scale length:sizeof(float) atIndex:6];
    );
}

void st_metal_layernorm6(st_metal_ctx *ctx, st_tensor *out, const st_tensor *in,
                         const st_tensor *weight, const st_tensor *bias, int n, int dim){
    int has_w = (weight!=NULL);
    DISPATCH_2D_TG(ctx, ctx->ps_layernorm6, 32, n, 32, 1,
        [enc setBuffer:get_metal_buf(ctx, in)  offset:0 atIndex:0];
        [enc setBuffer:get_metal_buf(ctx, out) offset:0 atIndex:1];
        [enc setBuffer:get_metal_buf(ctx, weight?weight:in) offset:0 atIndex:2];
        [enc setBuffer:get_metal_buf(ctx, bias?bias:in)     offset:0 atIndex:3];
        [enc setBytes:&n   length:sizeof(int) atIndex:4];
        [enc setBytes:&dim length:sizeof(int) atIndex:5];
        [enc setBytes:&has_w length:sizeof(int) atIndex:6];
    );
}
