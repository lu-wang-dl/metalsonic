/*
 * engine.h — Internal data structures for the Supertonic Metal engine.
 *
 * Tensor layout: always contiguous, row-major (C order).
 * All model weights are float32. Activations are float32.
 * Metal buffers mirror CPU tensors for GPU compute.
 */

#ifndef ENGINE_H
#define ENGINE_H

#include <stdint.h>
#include <stdlib.h>

/* ─── Tensor ──────────────────────────────────────────────────────── */

#define ST_MAX_DIMS 4

typedef struct {
    float   *data;          /* CPU-side float32 data (owned) */
    void    *metal_buf;     /* id<MTLBuffer> when on GPU, else NULL */
    int64_t  shape[ST_MAX_DIMS];
    int      ndim;
    int64_t  numel;         /* total elements */
} st_tensor;

st_tensor *st_tensor_alloc(int ndim, const int64_t *shape);
st_tensor *st_tensor_from_data(float *data, int ndim, const int64_t *shape);
st_tensor *st_tensor_zeros(int ndim, const int64_t *shape);
st_tensor *st_tensor_randn(int ndim, const int64_t *shape);  /* standard normal */
void       st_tensor_free(st_tensor *t);
st_tensor *st_tensor_clone(const st_tensor *t);

/* ─── Weight File Format (.stbin) ─────────────────────────────────
 *
 * Header:  "STTS" (4 bytes) | version:u32 | num_tensors:u32
 * Index:   for each tensor:
 *            name_len:u32 | name:char[name_len] |
 *            ndim:u32 | shape:i64[ndim] |
 *            dtype:u32 (0=f32) |
 *            data_offset:u64 | data_size:u64
 * Data:    raw tensor bytes, 64-byte aligned
 */

#define ST_MAGIC 0x53545453  /* "STTS" */
#define ST_VERSION 1
#define ST_DTYPE_F32  0
#define ST_DTYPE_I64  1

typedef struct {
    char     name[256];
    int      ndim;
    int64_t  shape[ST_MAX_DIMS];
    int      dtype;
    uint64_t data_offset;
    uint64_t data_size;
} st_weight_entry;

typedef struct {
    int              num_weights;
    st_weight_entry *entries;
    float           *data;      /* mmap'd or malloc'd raw data */
    uint64_t         data_size;
} st_weight_file;

st_weight_file *st_weights_load(const char *path);
void            st_weights_free(st_weight_file *wf);
st_tensor      *st_weights_get(const st_weight_file *wf, const char *name);

/* ─── Model Components ────────────────────────────────────────────
 *
 * Each ONNX model maps to a component with its own weight set.
 * We keep them separate for clarity and to mirror the pipeline stages.
 */

/* ConvNeXt block: depthwise conv1d → layernorm → pointwise up → gelu → pointwise down */
typedef struct {
    st_tensor *dw_weight;     /* [channels, 1, kernel] */
    st_tensor *dw_bias;
    st_tensor *ln_weight;
    st_tensor *ln_bias;
    st_tensor *pw_up_weight;  /* [intermediate, channels, 1] */
    st_tensor *pw_up_bias;
    st_tensor *pw_dn_weight;  /* [channels, intermediate, 1] */
    st_tensor *pw_dn_bias;
    st_tensor *gamma;         /* [1, channels, 1] residual scale (optional) */
} st_convnext_block;

/* Multi-head attention (with optional rotary PE) */
typedef struct {
    st_tensor *q_weight;      /* [dim, dim] */
    st_tensor *q_bias;
    st_tensor *k_weight;
    st_tensor *k_bias;
    st_tensor *v_weight;
    st_tensor *v_bias;
    st_tensor *out_weight;
    st_tensor *out_bias;
    int        n_heads;
    int        head_dim;
    int        use_rotary;    /* 1 for vector estimator attention */
    float      rope_base;
    float      rope_scale;
} st_attention;

/* Style token layer */
typedef struct {
    st_tensor *key;           /* [n_tokens, key_dim] */
    st_tensor *query_proj;    /* depends on architecture */
    st_tensor *value;         /* [n_tokens, value_dim] */
    int        n_tokens;
} st_style_layer;

/* ─── Text Encoder Self-Attention (used by both TE and DP) ───── */

/* Text encoder self-attention with relative position bias */
typedef struct {
    st_tensor *conv_q_w;       /* [256, 256, 1] */
    st_tensor *conv_q_b;       /* [256] */
    st_tensor *conv_k_w;       /* [256, 256, 1] */
    st_tensor *conv_k_b;       /* [256] */
    st_tensor *conv_v_w;       /* [256, 256, 1] */
    st_tensor *conv_v_b;       /* [256] */
    st_tensor *conv_o_w;       /* [256, 256, 1] */
    st_tensor *conv_o_b;       /* [256] */
    st_tensor *emb_rel_k;     /* [1, 9, 64] relative position K bias */
    st_tensor *emb_rel_v;     /* [1, 9, 64] relative position V bias */
} st_te_self_attn;

/* ─── Duration Predictor (3.7 MB) ─────────────────────────────── */

typedef struct {
    /* Char embedding */
    st_tensor *char_emb;           /* [vocab_size, 64] */
    st_tensor *sentence_token;     /* [1, 64, 1] learned CLS-style pooling token */
    /* Encoder ConvNeXt: 6 layers, dim=64, intermediate=256, kernel=5 */
    st_convnext_block enc_blocks[6];
    /* Attention encoder: 2 layers, 2 heads, head_dim=32, with relative pos bias */
    st_te_self_attn attn_layers[2];
    st_tensor *attn_ln_w[2];      /* norm_layers_1 (post-attn norm) */
    st_tensor *attn_ln_b[2];
    st_tensor *attn_ff_w1[2];     /* [256, 64, 1] FFN conv_1 */
    st_tensor *attn_ff_b1[2];
    st_tensor *attn_ff_w2[2];     /* [64, 256, 1] FFN conv_2 */
    st_tensor *attn_ff_b2[2];
    st_tensor *attn_ff_ln_w[2];   /* norm_layers_2 (post-FFN norm) */
    st_tensor *attn_ff_ln_b[2];
    /* Sentence token projection */
    st_tensor *proj_out_weight;    /* [64, 64, 1] */
    /* MLP predictor: concat(text_repr[64], style_flat[128]) = 192 → 128 → 1 */
    st_tensor *mlp_w1;             /* [128, 192] */
    st_tensor *mlp_b1;             /* [128] */
    st_tensor *prelu_weight;       /* [1] PReLU slope */
    st_tensor *mlp_w2;             /* [1, 128] */
    st_tensor *mlp_b2;             /* [1] */
} st_duration_predictor;

/* ─── Text Encoder (36 MB) ────────────────────────────────────── */

/* Text encoder cross-attention (speech-prompted, tanh-key) */
typedef struct {
    st_tensor *wq_w;           /* [256, 256] */
    st_tensor *wq_b;           /* [256] */
    st_tensor *wk_w;           /* [256, 256] */
    st_tensor *wk_b;           /* [256] */
    st_tensor *wv_w;           /* [256, 256] */
    st_tensor *wv_b;           /* [256] */
    st_tensor *wo_w;           /* [256, 256] */
    st_tensor *wo_b;           /* [256] */
} st_te_cross_attn;

typedef struct {
    /* Char embedding */
    st_tensor *char_emb;           /* [8322, 256] */

    /* ConvNeXt encoder: 6 blocks, dim=256, intermediate=1024, kernel=5 */
    /* dilations: [1, 1, 2, 2, 4, 4] */
    st_convnext_block enc_blocks[6];
    int enc_dilations[6];          /* {1, 1, 2, 2, 4, 4} */

    /* Self-attention: 4 layers, 4 heads, head_dim=64 */
    st_te_self_attn sa_layers[4];

    /* Norm layers (pre-FFN and post-FFN) */
    st_tensor *norm1_w[4];         /* norm_layers_1.N.norm.weight [256] */
    st_tensor *norm1_b[4];         /* norm_layers_1.N.norm.bias [256] */
    st_tensor *norm2_w[4];         /* norm_layers_2.N.norm.weight [256] */
    st_tensor *norm2_b[4];         /* norm_layers_2.N.norm.bias [256] */

    /* FFN: 4 layers, Conv1d 256->1024 (ReLU) -> 256 */
    st_tensor *ffn_w1[4];         /* [1024, 256, 1] */
    st_tensor *ffn_b1[4];         /* [1024] */
    st_tensor *ffn_w2[4];         /* [256, 1024, 1] */
    st_tensor *ffn_b2[4];         /* [256] */

    /* Style encoder: learned style key */
    st_tensor *style_key;          /* [1, 50, 256] */

    /* Speech-prompted cross-attention: 2 layers */
    st_te_cross_attn ca_layers[2]; /* attention1, attention2 */

    /* Final norm */
    st_tensor *final_norm_w;       /* [256] */
    st_tensor *final_norm_b;       /* [256] */
} st_text_encoder;

/* ─── Vector Estimator / Denoiser (256 MB) ────────────────────── */

/* Self-Attention (RoPE, GQA: 8Q heads × 64d, 4KV heads × 64d) */
typedef struct {
    st_tensor *wq_w;          /* [512, 512] */
    st_tensor *wq_b;          /* [512] */
    st_tensor *wk_w;          /* [256, 512] — GQA: 4 KV heads */
    st_tensor *wk_b;          /* [512] */
    st_tensor *wv_w;          /* [256, 512] */
    st_tensor *wv_b;          /* [512] */
    st_tensor *wo_w;          /* [512, 512] */
    st_tensor *wo_b;          /* [512] */
    st_tensor *norm_w;        /* [512] */
    st_tensor *norm_b;        /* [512] */
    st_tensor *theta;         /* [1, 1, 32] */
    st_tensor *increments;    /* [1, 1000, 1] */
} st_self_attn;

/* Cross-Attention (text conditioning, 4 heads × 64d) */
typedef struct {
    st_tensor *wq_w;          /* [512, 256] */
    st_tensor *wq_b;          /* [256] */
    st_tensor *wk_w;          /* [256, 256] */
    st_tensor *wk_b;          /* [256] */
    st_tensor *wv_w;          /* [256, 256] */
    st_tensor *wv_b;          /* [256] */
    st_tensor *wo_w;          /* [256, 512] */
    st_tensor *wo_b;          /* [512] */
    st_tensor *norm_w;        /* [512] */
    st_tensor *norm_b;        /* [512] */
} st_cross_attn;

/* Denoiser Super-Block (1 of 4, spans 6 main_blocks) */
typedef struct {
    st_convnext_block conv0[4];   /* main_blocks[offset+0]: 4× ConvNeXt */
    st_tensor *time_proj_w;       /* [64, 512] — time conditioning */
    st_tensor *time_proj_b;       /* [512] */
    st_convnext_block conv2[1];   /* main_blocks[offset+2]: 1× ConvNeXt */
    st_self_attn self_attn;       /* main_blocks[offset+3] */
    st_convnext_block conv4[1];   /* main_blocks[offset+4]: 1× ConvNeXt */
    st_cross_attn cross_attn;     /* main_blocks[offset+5] */
} st_denoiser_superblock;

typedef struct {
    st_tensor *proj_in_w;          /* [512, 144, 1] */
    st_tensor *proj_out_w;         /* [144, 512, 1] */

    /* Time encoder MLP: 64 → 256 → 64 */
    st_tensor *time_mlp0_w;        /* [256, 64] */
    st_tensor *time_mlp0_b;        /* [256] */
    st_tensor *time_mlp2_w;        /* [64, 256] */
    st_tensor *time_mlp2_b;        /* [64] */

    /* 4 super-blocks (24 main_blocks total) */
    st_denoiser_superblock blocks[4];

    /* Final ConvNeXt: 4 sub-blocks */
    st_convnext_block final_conv[4];

    /* Flow matching params */
    float sig_min;
} st_vector_estimator;

/* ─── Vocoder (101 MB) ────────────────────────────────────────── */

typedef struct {
    /* Latent statistics for denormalization */
    st_tensor *latent_mean;        /* [1, 24, 1] */
    st_tensor *latent_std;         /* [1, 24, 1] */
    st_tensor *normalizer_scale;   /* [1] */
    /* Input projection: 24 → 512 (after chunk decompress from 144) */
    st_tensor *proj_in_w;          /* [512, 24, 7] conv1d */
    st_tensor *proj_in_b;          /* [512] */
    /* 10 ConvNeXt decoder layers, dim=512, intermediate=2048, kernel=7 */
    st_convnext_block dec_blocks[10];
    /* Final batchnorm */
    st_tensor *final_bn_w;         /* [512] */
    st_tensor *final_bn_b;         /* [512] */
    st_tensor *final_bn_mean;      /* [512] */
    st_tensor *final_bn_var;       /* [512] */
    /* Head: conv 512→2048 k=3, PReLU, conv 2048→512 k=1 */
    st_tensor *head_w1;            /* [2048, 512, 3] */
    st_tensor *head_b1;            /* [2048] */
    st_tensor *head_prelu_alpha;   /* [1, 1] */
    st_tensor *head_w2;            /* [512, 2048, 1] */
} st_vocoder;

/* ─── Full Model Context ──────────────────────────────────────── */

struct st_ctx {
    st_duration_predictor dp;
    st_text_encoder       te;
    st_vector_estimator   ve;
    st_vocoder            voc;

    /* Unicode indexer: maps codepoint → model index, -1 = unsupported */
    int     *unicode_index;    /* [65536] */
    int      vocab_size;       /* 8321 */

    /* Voice styles (loaded on demand) */
    char     model_dir[1024];
    int      sample_rate;      /* 44100 */
    int      latent_dim;       /* 24 */
    int      chunk_compress;   /* 6 */
    int      base_chunk_size;  /* 512 */

    /* Metal state */
    void    *metal;            /* st_metal_ctx* */

    /* Vector-estimator weight file, kept live so the spec-faithful denoiser
     * (denoise2.c) can fetch tensors by name. References mmap'd memory. */
    void    *ve_wf;            /* st_weight_file* */
};

/* ─── CPU ops (fallback / validation) ─────────────────────────── */

void st_conv1d(float *out, const float *in, const float *weight, const float *bias,
               int in_channels, int out_channels, int length, int kernel, int dilation,
               int groups);
/* Causal conv1d: pad kernel-1 on left with edge replication, 0 on right. */
void st_conv1d_causal(float *out, const float *in, const float *weight, const float *bias,
                      int in_channels, int out_channels, int length, int kernel, int dilation,
                      int groups);
void st_layernorm(float *out, const float *in, const float *weight, const float *bias,
                  int n, int dim);
void st_gelu(float *out, const float *in, int n);
void st_linear(float *out, const float *in, const float *weight, const float *bias,
               int batch, int in_features, int out_features);
/* Like st_linear but weight is in ONNX layout [in_features, out_features]
 * (not transposed). Computes out = in @ weight + bias. */
void st_linear_onnx(float *out, const float *in, const float *weight, const float *bias,
                    int batch, int in_features, int out_features);
void st_softmax(float *out, const float *in, int rows, int cols);
void st_batchnorm(float *out, const float *in, const float *weight, const float *bias,
                  const float *running_mean, const float *running_var,
                  int channels, int length, float eps);
void st_attention_forward(float *out,
                          const float *q, const float *k, const float *v,
                          int n_heads, int head_dim, int seq_q, int seq_kv);
void st_rope(float *q, float *k, int n_heads, int head_dim, int seq_len,
             float base, float scale);

#endif /* ENGINE_H */
