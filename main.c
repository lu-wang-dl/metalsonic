/*
 * main.c — CLI for Supertonic Metal TTS engine.
 *
 * Usage:
 *   ./supertonic --model-dir ~/.cache/supertonic3/stbin \
 *                --voice M1 --lang en --steps 8 --speed 1.05 \
 *                --output out.wav \
 *                "Hello, this is a test of the Supertonic Metal engine."
 *
 * Or pipe text:
 *   echo "Hello world" | ./supertonic --model-dir ... --output out.wav
 */

#include "supertonic.h"
#include "engine.h"
#include "text.h"
#include "metal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <getopt.h>
#include <time.h>

/* ─── WAV File Writer ─────────────────────────────────────────── */

static int write_wav(const char *path, const float *data, int n_samples, int sample_rate) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "Cannot open %s for writing\n", path);
        return -1;
    }

    int16_t *pcm = malloc(n_samples * sizeof(int16_t));
    for (int i = 0; i < n_samples; i++) {
        float s = data[i] * 32767.0f;
        if (s > 32767.0f) s = 32767.0f;
        if (s < -32768.0f) s = -32768.0f;
        pcm[i] = (int16_t)s;
    }

    int data_size = n_samples * sizeof(int16_t);
    int channels = 1;
    int bits = 16;
    int byte_rate = sample_rate * channels * bits / 8;
    int block_align = channels * bits / 8;

    /* RIFF header */
    fwrite("RIFF", 1, 4, f);
    int chunk_size = 36 + data_size;
    fwrite(&chunk_size, 4, 1, f);
    fwrite("WAVE", 1, 4, f);

    /* fmt sub-chunk */
    fwrite("fmt ", 1, 4, f);
    int fmt_size = 16;
    fwrite(&fmt_size, 4, 1, f);
    int16_t audio_format = 1;  /* PCM */
    fwrite(&audio_format, 2, 1, f);
    int16_t ch = (int16_t)channels;
    fwrite(&ch, 2, 1, f);
    fwrite(&sample_rate, 4, 1, f);
    fwrite(&byte_rate, 4, 1, f);
    int16_t ba = (int16_t)block_align;
    fwrite(&ba, 2, 1, f);
    int16_t bps = (int16_t)bits;
    fwrite(&bps, 2, 1, f);

    /* data sub-chunk */
    fwrite("data", 1, 4, f);
    fwrite(&data_size, 4, 1, f);
    fwrite(pcm, sizeof(int16_t), n_samples, f);

    fclose(f);
    free(pcm);

    fprintf(stderr, "Wrote %s (%d samples, %.2fs)\n",
            path, n_samples, (float)n_samples / sample_rate);
    return 0;
}

/* ─── Model Loading ───────────────────────────────────────────── */

/*
 * Load model from a directory containing:
 *   - unicode_indexer.json
 *   - tts.json (config)
 *   - duration_predictor.stbin
 *   - text_encoder.stbin
 *   - vector_estimator.stbin
 *   - vocoder.stbin
 *   - voices/M1.json, voices/F1.json, etc.
 */
st_ctx *st_load(const char *model_dir) {
    st_ctx *ctx = calloc(1, sizeof(st_ctx));
    strncpy(ctx->model_dir, model_dir, sizeof(ctx->model_dir) - 1);

    /* Defaults (will be overridden by config) */
    ctx->sample_rate = 44100;
    ctx->latent_dim = 24;
    ctx->chunk_compress = 6;
    ctx->base_chunk_size = 512;
    ctx->ve.sig_min = 0.0f;

    /* Load unicode indexer */
    char path[2048];
    snprintf(path, sizeof(path), "%s/unicode_indexer.json", model_dir);
    ctx->unicode_index = st_text_load_indexer(path, &ctx->vocab_size);
    if (!ctx->unicode_index) {
        fprintf(stderr, "Failed to load unicode indexer\n");
        st_free(ctx);
        return NULL;
    }

    /* Load weight files */
    const char *weight_files[] = {
        "duration_predictor.stbin",
        "text_encoder.stbin",
        "vector_estimator.stbin",
        "vocoder.stbin",
    };
    st_weight_file *wf[4] = { NULL };

    for (int i = 0; i < 4; i++) {
        snprintf(path, sizeof(path), "%s/%s", model_dir, weight_files[i]);
        wf[i] = st_weights_load(path);
        if (!wf[i]) {
            fprintf(stderr, "Warning: %s not found (run convert.py first)\n", weight_files[i]);
        }
    }

    /* Wire up tensor pointers from weight files.
     * The convert.py script names tensors to match the struct field paths. */

    /* Duration predictor (ONNX prefix: tts.dp.) */
    if (wf[0]) {
        #define DP "tts.dp.sentence_encoder"
        char name[256];

        /* Basic tensors */
        ctx->dp.char_emb = st_weights_get(wf[0],
            DP ".text_embedder.char_embedder.weight");
        ctx->dp.sentence_token = st_weights_get(wf[0],
            DP ".sentence_token");
        ctx->dp.proj_out_weight = st_weights_get(wf[0],
            DP ".proj_out.net.weight");

        /* 6 ConvNeXt blocks */
        for (int i = 0; i < 6; i++) {
            st_convnext_block *blk = &ctx->dp.enc_blocks[i];
            snprintf(name, sizeof(name), DP ".convnext.convnext.%d.dwconv.weight", i);
            blk->dw_weight = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".convnext.convnext.%d.dwconv.bias", i);
            blk->dw_bias = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".convnext.convnext.%d.norm.norm.weight", i);
            blk->ln_weight = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".convnext.convnext.%d.norm.norm.bias", i);
            blk->ln_bias = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".convnext.convnext.%d.pwconv1.weight", i);
            blk->pw_up_weight = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".convnext.convnext.%d.pwconv1.bias", i);
            blk->pw_up_bias = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".convnext.convnext.%d.pwconv2.weight", i);
            blk->pw_dn_weight = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".convnext.convnext.%d.pwconv2.bias", i);
            blk->pw_dn_bias = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".convnext.convnext.%d.gamma", i);
            blk->gamma = st_weights_get(wf[0], name);
        }

        /* 2 Attention layers */
        for (int i = 0; i < 2; i++) {
            st_te_self_attn *sa = &ctx->dp.attn_layers[i];
            snprintf(name, sizeof(name), DP ".attn_encoder.attn_layers.%d.conv_q.weight", i);
            sa->conv_q_w = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".attn_encoder.attn_layers.%d.conv_q.bias", i);
            sa->conv_q_b = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".attn_encoder.attn_layers.%d.conv_k.weight", i);
            sa->conv_k_w = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".attn_encoder.attn_layers.%d.conv_k.bias", i);
            sa->conv_k_b = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".attn_encoder.attn_layers.%d.conv_v.weight", i);
            sa->conv_v_w = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".attn_encoder.attn_layers.%d.conv_v.bias", i);
            sa->conv_v_b = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".attn_encoder.attn_layers.%d.conv_o.weight", i);
            sa->conv_o_w = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".attn_encoder.attn_layers.%d.conv_o.bias", i);
            sa->conv_o_b = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".attn_encoder.attn_layers.%d.emb_rel_k", i);
            sa->emb_rel_k = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".attn_encoder.attn_layers.%d.emb_rel_v", i);
            sa->emb_rel_v = st_weights_get(wf[0], name);
        }

        /* Norm layers 1 (post-attn) and FFN and norm layers 2 (post-FFN) */
        for (int i = 0; i < 2; i++) {
            snprintf(name, sizeof(name), DP ".attn_encoder.norm_layers_1.%d.norm.weight", i);
            ctx->dp.attn_ln_w[i] = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".attn_encoder.norm_layers_1.%d.norm.bias", i);
            ctx->dp.attn_ln_b[i] = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".attn_encoder.ffn_layers.%d.conv_1.weight", i);
            ctx->dp.attn_ff_w1[i] = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".attn_encoder.ffn_layers.%d.conv_1.bias", i);
            ctx->dp.attn_ff_b1[i] = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".attn_encoder.ffn_layers.%d.conv_2.weight", i);
            ctx->dp.attn_ff_w2[i] = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".attn_encoder.ffn_layers.%d.conv_2.bias", i);
            ctx->dp.attn_ff_b2[i] = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".attn_encoder.norm_layers_2.%d.norm.weight", i);
            ctx->dp.attn_ff_ln_w[i] = st_weights_get(wf[0], name);
            snprintf(name, sizeof(name), DP ".attn_encoder.norm_layers_2.%d.norm.bias", i);
            ctx->dp.attn_ff_ln_b[i] = st_weights_get(wf[0], name);
        }

        /* Predictor MLP */
        ctx->dp.mlp_w1 = st_weights_get(wf[0], "tts.dp.predictor.layers.0.weight");
        ctx->dp.mlp_b1 = st_weights_get(wf[0], "tts.dp.predictor.layers.0.bias");
        ctx->dp.mlp_w2 = st_weights_get(wf[0], "tts.dp.predictor.layers.1.weight");
        ctx->dp.mlp_b2 = st_weights_get(wf[0], "tts.dp.predictor.layers.1.bias");
        ctx->dp.prelu_weight = st_weights_get(wf[0], "tts.dp.predictor.activation.weight");

        #undef DP
    }

    /* Text encoder (ONNX prefix: tts.ttl.) */
    if (wf[1]) {
        #define TTL "tts.ttl.text_encoder"
        char k[512];

        /* Char embedding */
        ctx->te.char_emb = st_weights_get(wf[1],
            TTL ".text_embedder.char_embedder.weight");

        /* Dilations */
        ctx->te.enc_dilations[0] = 1; ctx->te.enc_dilations[1] = 1;
        ctx->te.enc_dilations[2] = 2; ctx->te.enc_dilations[3] = 2;
        ctx->te.enc_dilations[4] = 4; ctx->te.enc_dilations[5] = 4;

        /* 6 ConvNeXt blocks */
        for (int i = 0; i < 6; i++) {
            char prefix[512];
            snprintf(prefix, sizeof(prefix), TTL ".convnext.convnext.%d", i);
            st_convnext_block *blk = &ctx->te.enc_blocks[i];
            snprintf(k, sizeof(k), "%s.gamma", prefix); blk->gamma = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), "%s.dwconv.weight", prefix); blk->dw_weight = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), "%s.dwconv.bias", prefix); blk->dw_bias = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), "%s.norm.norm.weight", prefix); blk->ln_weight = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), "%s.norm.norm.bias", prefix); blk->ln_bias = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), "%s.pwconv1.weight", prefix); blk->pw_up_weight = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), "%s.pwconv1.bias", prefix); blk->pw_up_bias = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), "%s.pwconv2.weight", prefix); blk->pw_dn_weight = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), "%s.pwconv2.bias", prefix); blk->pw_dn_bias = st_weights_get(wf[1], k);
        }

        /* 4 Self-attention layers */
        for (int i = 0; i < 4; i++) {
            st_te_self_attn *sa = &ctx->te.sa_layers[i];
            snprintf(k, sizeof(k), TTL ".attn_encoder.attn_layers.%d.conv_q.weight", i);
            sa->conv_q_w = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), TTL ".attn_encoder.attn_layers.%d.conv_q.bias", i);
            sa->conv_q_b = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), TTL ".attn_encoder.attn_layers.%d.conv_k.weight", i);
            sa->conv_k_w = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), TTL ".attn_encoder.attn_layers.%d.conv_k.bias", i);
            sa->conv_k_b = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), TTL ".attn_encoder.attn_layers.%d.conv_v.weight", i);
            sa->conv_v_w = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), TTL ".attn_encoder.attn_layers.%d.conv_v.bias", i);
            sa->conv_v_b = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), TTL ".attn_encoder.attn_layers.%d.conv_o.weight", i);
            sa->conv_o_w = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), TTL ".attn_encoder.attn_layers.%d.conv_o.bias", i);
            sa->conv_o_b = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), TTL ".attn_encoder.attn_layers.%d.emb_rel_k", i);
            sa->emb_rel_k = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), TTL ".attn_encoder.attn_layers.%d.emb_rel_v", i);
            sa->emb_rel_v = st_weights_get(wf[1], k);
        }

        /* Norm layers and FFN */
        for (int i = 0; i < 4; i++) {
            snprintf(k, sizeof(k), TTL ".attn_encoder.norm_layers_1.%d.norm.weight", i);
            ctx->te.norm1_w[i] = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), TTL ".attn_encoder.norm_layers_1.%d.norm.bias", i);
            ctx->te.norm1_b[i] = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), TTL ".attn_encoder.norm_layers_2.%d.norm.weight", i);
            ctx->te.norm2_w[i] = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), TTL ".attn_encoder.norm_layers_2.%d.norm.bias", i);
            ctx->te.norm2_b[i] = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), TTL ".attn_encoder.ffn_layers.%d.conv_1.weight", i);
            ctx->te.ffn_w1[i] = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), TTL ".attn_encoder.ffn_layers.%d.conv_1.bias", i);
            ctx->te.ffn_b1[i] = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), TTL ".attn_encoder.ffn_layers.%d.conv_2.weight", i);
            ctx->te.ffn_w2[i] = st_weights_get(wf[1], k);
            snprintf(k, sizeof(k), TTL ".attn_encoder.ffn_layers.%d.conv_2.bias", i);
            ctx->te.ffn_b2[i] = st_weights_get(wf[1], k);
        }
        #undef TTL

        /* Style key */
        ctx->te.style_key = st_weights_get(wf[1],
            "tts.ttl.style_encoder.style_token_layer.style_key");

        /* Cross-attention weights (anonymous MatMul tensors) */
        ctx->te.ca_layers[0].wq_w = st_weights_get(wf[1], "onnx::MatMul_3680");
        ctx->te.ca_layers[0].wk_w = st_weights_get(wf[1], "onnx::MatMul_3681");
        ctx->te.ca_layers[0].wv_w = st_weights_get(wf[1], "onnx::MatMul_3682");
        ctx->te.ca_layers[0].wo_w = st_weights_get(wf[1], "onnx::MatMul_3683");
        ctx->te.ca_layers[1].wq_w = st_weights_get(wf[1], "onnx::MatMul_3684");
        ctx->te.ca_layers[1].wk_w = st_weights_get(wf[1], "onnx::MatMul_3685");
        ctx->te.ca_layers[1].wv_w = st_weights_get(wf[1], "onnx::MatMul_3686");
        ctx->te.ca_layers[1].wo_w = st_weights_get(wf[1], "onnx::MatMul_3687");

        /* Cross-attention biases */
        #define SPT "tts.ttl.speech_prompted_text_encoder"
        ctx->te.ca_layers[0].wq_b = st_weights_get(wf[1], SPT ".attention1.W_query.linear.bias");
        ctx->te.ca_layers[0].wk_b = st_weights_get(wf[1], SPT ".attention1.W_key.linear.bias");
        ctx->te.ca_layers[0].wv_b = st_weights_get(wf[1], SPT ".attention1.W_value.linear.bias");
        ctx->te.ca_layers[0].wo_b = st_weights_get(wf[1], SPT ".attention1.out_fc.linear.bias");
        ctx->te.ca_layers[1].wq_b = st_weights_get(wf[1], SPT ".attention2.W_query.linear.bias");
        ctx->te.ca_layers[1].wk_b = st_weights_get(wf[1], SPT ".attention2.W_key.linear.bias");
        ctx->te.ca_layers[1].wv_b = st_weights_get(wf[1], SPT ".attention2.W_value.linear.bias");
        ctx->te.ca_layers[1].wo_b = st_weights_get(wf[1], SPT ".attention2.out_fc.linear.bias");

        /* Final norm */
        ctx->te.final_norm_w = st_weights_get(wf[1], SPT ".norm.norm.weight");
        ctx->te.final_norm_b = st_weights_get(wf[1], SPT ".norm.norm.bias");
        #undef SPT
    }

    /* Vector estimator (ONNX prefix: vector_estimator.tts.ttl.vector_field.) */
    if (wf[2]) {
        #define VF "vector_estimator.tts.ttl.vector_field"
        char k[512];

        /* Helper: load a ConvNeXt block from a prefix like "...convnext.0" */
        #define LOAD_CONVNEXT(blk, prefix) do { \
            snprintf(k, sizeof(k), "%s.dwconv.weight", prefix); \
            (blk)->dw_weight = st_weights_get(wf[2], k); \
            snprintf(k, sizeof(k), "%s.dwconv.bias", prefix); \
            (blk)->dw_bias = st_weights_get(wf[2], k); \
            snprintf(k, sizeof(k), "%s.norm.norm.weight", prefix); \
            (blk)->ln_weight = st_weights_get(wf[2], k); \
            snprintf(k, sizeof(k), "%s.norm.norm.bias", prefix); \
            (blk)->ln_bias = st_weights_get(wf[2], k); \
            snprintf(k, sizeof(k), "%s.pwconv1.weight", prefix); \
            (blk)->pw_up_weight = st_weights_get(wf[2], k); \
            snprintf(k, sizeof(k), "%s.pwconv1.bias", prefix); \
            (blk)->pw_up_bias = st_weights_get(wf[2], k); \
            snprintf(k, sizeof(k), "%s.pwconv2.weight", prefix); \
            (blk)->pw_dn_weight = st_weights_get(wf[2], k); \
            snprintf(k, sizeof(k), "%s.pwconv2.bias", prefix); \
            (blk)->pw_dn_bias = st_weights_get(wf[2], k); \
            snprintf(k, sizeof(k), "%s.gamma", prefix); \
            (blk)->gamma = st_weights_get(wf[2], k); \
        } while(0)

        /* proj_in / proj_out (no bias) */
        ctx->ve.proj_in_w  = st_weights_get(wf[2], VF ".proj_in.net.weight");
        ctx->ve.proj_out_w = st_weights_get(wf[2], VF ".proj_out.net.weight");

        /* Time MLP: 64 → 256 → 64 */
        ctx->ve.time_mlp0_w = st_weights_get(wf[2], VF ".time_encoder.mlp.0.linear.weight");
        ctx->ve.time_mlp0_b = st_weights_get(wf[2], VF ".time_encoder.mlp.0.linear.bias");
        ctx->ve.time_mlp2_w = st_weights_get(wf[2], VF ".time_encoder.mlp.2.linear.weight");
        ctx->ve.time_mlp2_b = st_weights_get(wf[2], VF ".time_encoder.mlp.2.linear.bias");

        /* Unnamed ONNX MatMul tensors per super-block for time projection weight */
        static const char *time_matmul[4] = {
            "onnx::MatMul_3384", "onnx::MatMul_3429",
            "onnx::MatMul_3474", "onnx::MatMul_3519"
        };
        /* Time projection bias block indices (main_blocks 1,7,13,19) */
        static const int time_bias_blk[4] = { 1, 7, 13, 19 };

        /* Self-attention unnamed weight tensors per super-block */
        static const char *sa_wq[4] = {
            "onnx::MatMul_3390", "onnx::MatMul_3435",
            "onnx::MatMul_3480", "onnx::MatMul_3525"
        };
        static const char *sa_wk[4] = {
            "onnx::MatMul_3391", "onnx::MatMul_3436",
            "onnx::MatMul_3481", "onnx::MatMul_3526"
        };
        static const char *sa_wv[4] = {
            "onnx::MatMul_3392", "onnx::MatMul_3437",
            "onnx::MatMul_3482", "onnx::MatMul_3527"
        };
        static const char *sa_wo[4] = {
            "onnx::MatMul_3399", "onnx::MatMul_3444",
            "onnx::MatMul_3489", "onnx::MatMul_3534"
        };
        /* Self-attention block indices (main_blocks 3,9,15,21) */
        static const int sa_blk[4] = { 3, 9, 15, 21 };

        /* Cross-attention unnamed weight tensors per super-block */
        static const char *ca_wq[4] = {
            "onnx::MatMul_3405", "onnx::MatMul_3450",
            "onnx::MatMul_3495", "onnx::MatMul_3540"
        };
        static const char *ca_wk[4] = {
            "onnx::MatMul_3406", "onnx::MatMul_3451",
            "onnx::MatMul_3496", "onnx::MatMul_3541"
        };
        static const char *ca_wv[4] = {
            "onnx::MatMul_3407", "onnx::MatMul_3452",
            "onnx::MatMul_3497", "onnx::MatMul_3542"
        };
        static const char *ca_wo[4] = {
            "onnx::MatMul_3408", "onnx::MatMul_3453",
            "onnx::MatMul_3498", "onnx::MatMul_3543"
        };
        /* Cross-attention block indices (main_blocks 5,11,17,23) */
        static const int ca_blk[4] = { 5, 11, 17, 23 };

        /* Load theta and increments from block 3 (shared across all self-attn) */
        st_tensor *shared_theta = st_weights_get(wf[2],
            VF ".main_blocks.3.attn.theta");
        st_tensor *shared_increments = st_weights_get(wf[2],
            VF ".main_blocks.3.attn.increments");

        /* Per super-block loading */
        for (int sb = 0; sb < 4; sb++) {
            st_denoiser_superblock *blk = &ctx->ve.blocks[sb];
            int offset = sb * 6;
            char prefix[512];

            /* conv0: 4× ConvNeXt at main_blocks[offset+0] */
            for (int i = 0; i < 4; i++) {
                snprintf(prefix, sizeof(prefix), VF ".main_blocks.%d.convnext.%d",
                         offset, i);
                LOAD_CONVNEXT(&blk->conv0[i], prefix);
            }

            /* Time conditioning: weight (unnamed MatMul) + bias */
            blk->time_proj_w = st_weights_get(wf[2], time_matmul[sb]);
            snprintf(k, sizeof(k), VF ".main_blocks.%d.linear.linear.bias",
                     time_bias_blk[sb]);
            blk->time_proj_b = st_weights_get(wf[2], k);

            /* conv2: 1× ConvNeXt at main_blocks[offset+2] */
            snprintf(prefix, sizeof(prefix), VF ".main_blocks.%d.convnext.0",
                     offset + 2);
            LOAD_CONVNEXT(&blk->conv2[0], prefix);

            /* Self-attention at main_blocks[offset+3] */
            blk->self_attn.wq_w = st_weights_get(wf[2], sa_wq[sb]);
            snprintf(k, sizeof(k), VF ".main_blocks.%d.attn.W_query.linear.bias",
                     sa_blk[sb]);
            blk->self_attn.wq_b = st_weights_get(wf[2], k);

            blk->self_attn.wk_w = st_weights_get(wf[2], sa_wk[sb]);
            snprintf(k, sizeof(k), VF ".main_blocks.%d.attn.W_key.linear.bias",
                     sa_blk[sb]);
            blk->self_attn.wk_b = st_weights_get(wf[2], k);

            blk->self_attn.wv_w = st_weights_get(wf[2], sa_wv[sb]);
            snprintf(k, sizeof(k), VF ".main_blocks.%d.attn.W_value.linear.bias",
                     sa_blk[sb]);
            blk->self_attn.wv_b = st_weights_get(wf[2], k);

            blk->self_attn.wo_w = st_weights_get(wf[2], sa_wo[sb]);
            snprintf(k, sizeof(k), VF ".main_blocks.%d.attn.out_fc.linear.bias",
                     sa_blk[sb]);
            blk->self_attn.wo_b = st_weights_get(wf[2], k);

            snprintf(k, sizeof(k), VF ".main_blocks.%d.norm.norm.weight",
                     sa_blk[sb]);
            blk->self_attn.norm_w = st_weights_get(wf[2], k);
            snprintf(k, sizeof(k), VF ".main_blocks.%d.norm.norm.bias",
                     sa_blk[sb]);
            blk->self_attn.norm_b = st_weights_get(wf[2], k);

            /* Theta & increments: shared from block 3 */
            blk->self_attn.theta = shared_theta;
            blk->self_attn.increments = shared_increments;

            /* conv4: 1× ConvNeXt at main_blocks[offset+4] */
            snprintf(prefix, sizeof(prefix), VF ".main_blocks.%d.convnext.0",
                     offset + 4);
            LOAD_CONVNEXT(&blk->conv4[0], prefix);

            /* Cross-attention at main_blocks[offset+5] */
            blk->cross_attn.wq_w = st_weights_get(wf[2], ca_wq[sb]);
            snprintf(k, sizeof(k), VF ".main_blocks.%d.attention.W_query.linear.bias",
                     ca_blk[sb]);
            blk->cross_attn.wq_b = st_weights_get(wf[2], k);

            blk->cross_attn.wk_w = st_weights_get(wf[2], ca_wk[sb]);
            snprintf(k, sizeof(k), VF ".main_blocks.%d.attention.W_key.linear.bias",
                     ca_blk[sb]);
            blk->cross_attn.wk_b = st_weights_get(wf[2], k);

            blk->cross_attn.wv_w = st_weights_get(wf[2], ca_wv[sb]);
            snprintf(k, sizeof(k), VF ".main_blocks.%d.attention.W_value.linear.bias",
                     ca_blk[sb]);
            blk->cross_attn.wv_b = st_weights_get(wf[2], k);

            blk->cross_attn.wo_w = st_weights_get(wf[2], ca_wo[sb]);
            snprintf(k, sizeof(k), VF ".main_blocks.%d.attention.out_fc.linear.bias",
                     ca_blk[sb]);
            blk->cross_attn.wo_b = st_weights_get(wf[2], k);

            snprintf(k, sizeof(k), VF ".main_blocks.%d.norm.norm.weight",
                     ca_blk[sb]);
            blk->cross_attn.norm_w = st_weights_get(wf[2], k);
            snprintf(k, sizeof(k), VF ".main_blocks.%d.norm.norm.bias",
                     ca_blk[sb]);
            blk->cross_attn.norm_b = st_weights_get(wf[2], k);
        }

        /* Final ConvNeXt: 4 sub-blocks */
        for (int i = 0; i < 4; i++) {
            char prefix[512];
            snprintf(prefix, sizeof(prefix), VF ".last_convnext.convnext.%d", i);
            LOAD_CONVNEXT(&ctx->ve.final_conv[i], prefix);
        }

        #undef LOAD_CONVNEXT
        #undef VF
    }

    /* Vocoder (ONNX prefix: tts.ae.) */
    if (wf[3]) {
        ctx->voc.latent_mean = st_weights_get(wf[3], "tts.ae.latent_mean");
        ctx->voc.latent_std = st_weights_get(wf[3], "tts.ae.latent_std");
        ctx->voc.normalizer_scale = st_weights_get(wf[3], "tts.ttl.normalizer.scale");
        ctx->voc.proj_in_w = st_weights_get(wf[3], "onnx::Conv_1441");
        ctx->voc.proj_in_b = st_weights_get(wf[3], "onnx::Conv_1442");

        /* 10 ConvNeXt decoder blocks */
        for (int i = 0; i < 10; i++) {
            char k[256];
            st_convnext_block *blk = &ctx->voc.dec_blocks[i];
            snprintf(k, sizeof(k), "tts.ae.decoder.convnext.%d.gamma", i);
            blk->gamma = st_weights_get(wf[3], k);
            snprintf(k, sizeof(k), "tts.ae.decoder.convnext.%d.dwconv.net.weight", i);
            blk->dw_weight = st_weights_get(wf[3], k);
            snprintf(k, sizeof(k), "tts.ae.decoder.convnext.%d.dwconv.net.bias", i);
            blk->dw_bias = st_weights_get(wf[3], k);
            snprintf(k, sizeof(k), "tts.ae.decoder.convnext.%d.norm.norm.weight", i);
            blk->ln_weight = st_weights_get(wf[3], k);
            snprintf(k, sizeof(k), "tts.ae.decoder.convnext.%d.norm.norm.bias", i);
            blk->ln_bias = st_weights_get(wf[3], k);
            snprintf(k, sizeof(k), "tts.ae.decoder.convnext.%d.pwconv1.weight", i);
            blk->pw_up_weight = st_weights_get(wf[3], k);
            snprintf(k, sizeof(k), "tts.ae.decoder.convnext.%d.pwconv1.bias", i);
            blk->pw_up_bias = st_weights_get(wf[3], k);
            snprintf(k, sizeof(k), "tts.ae.decoder.convnext.%d.pwconv2.weight", i);
            blk->pw_dn_weight = st_weights_get(wf[3], k);
            snprintf(k, sizeof(k), "tts.ae.decoder.convnext.%d.pwconv2.bias", i);
            blk->pw_dn_bias = st_weights_get(wf[3], k);
        }

        /* Final batchnorm */
        ctx->voc.final_bn_w = st_weights_get(wf[3], "tts.ae.decoder.final_norm.norm.weight");
        ctx->voc.final_bn_b = st_weights_get(wf[3], "tts.ae.decoder.final_norm.norm.bias");
        ctx->voc.final_bn_mean = st_weights_get(wf[3], "tts.ae.decoder.final_norm.norm.running_mean");
        ctx->voc.final_bn_var = st_weights_get(wf[3], "tts.ae.decoder.final_norm.norm.running_var");

        /* Head */
        ctx->voc.head_w1 = st_weights_get(wf[3], "tts.ae.decoder.head.layer1.net.weight");
        ctx->voc.head_b1 = st_weights_get(wf[3], "tts.ae.decoder.head.layer1.net.bias");
        ctx->voc.head_prelu_alpha = st_weights_get(wf[3], "onnx::PRelu_1506");
        ctx->voc.head_w2 = st_weights_get(wf[3], "tts.ae.decoder.head.layer2.weight");
    }

    /* Initialize Metal */
    snprintf(path, sizeof(path), "%s/../ops.metallib", model_dir);
    ctx->metal = st_metal_init(path);
    if (!ctx->metal) {
        fprintf(stderr, "Warning: Metal init failed, using CPU fallback\n");
    }

    fprintf(stderr, "Model loaded from %s\n", model_dir);
    fprintf(stderr, "  sample_rate=%d  latent_dim=%d  vocab=%d\n",
            ctx->sample_rate, ctx->latent_dim, ctx->vocab_size);

    /* Note: we don't free wf[] — tensor data is mmap'd and referenced by ctx */

    /* Keep the vector-estimator weight file live for the spec-faithful denoiser. */
    ctx->ve_wf = wf[2];

    return ctx;
}

void st_free(st_ctx *ctx) {
    if (!ctx) return;
    free(ctx->unicode_index);
    if (ctx->metal) st_metal_free(ctx->metal);
    /* Weight tensors reference mmap'd memory — just free the struct */
    free(ctx);
}

/* ─── CLI ─────────────────────────────────────────────────────── */

static void usage(const char *prog) {
    fprintf(stderr,
        "Supertonic Metal TTS — native inference engine for Mac M1\n\n"
        "Usage: %s [options] \"text to speak\"\n\n"
        "Options:\n"
        "  --model-dir DIR   Path to model weights (default: ~/.cache/supertonic3/stbin)\n"
        "  --voice NAME      Voice style: M1-M5, F1-F5 (default: M1)\n"
        "  --lang CODE       Language code: en, ko, ja, ... (default: en)\n"
        "  --steps N         Denoising steps, 5-12 (default: 8)\n"
        "  --speed F         Speech speed, 0.7-2.0 (default: 1.05)\n"
        "  --output FILE     Output WAV file (default: output.wav)\n"
        "  --help            Show this help\n\n"
        "Example:\n"
        "  %s --voice F1 --lang en \"Hello, world!\"\n",
        prog, prog);
}

int main(int argc, char **argv) {
    const char *model_dir = NULL;
    const char *voice = "M1";
    const char *lang = "en";
    const char *output = "output.wav";
    int steps = 8;
    float speed = 1.05f;

    static struct option long_opts[] = {
        { "model-dir", required_argument, NULL, 'd' },
        { "voice",     required_argument, NULL, 'v' },
        { "lang",      required_argument, NULL, 'l' },
        { "steps",     required_argument, NULL, 's' },
        { "speed",     required_argument, NULL, 'p' },
        { "output",    required_argument, NULL, 'o' },
        { "help",      no_argument,       NULL, 'h' },
        { NULL, 0, NULL, 0 }
    };

    int opt;
    while ((opt = getopt_long(argc, argv, "d:v:l:s:p:o:h", long_opts, NULL)) != -1) {
        switch (opt) {
            case 'd': model_dir = optarg; break;
            case 'v': voice = optarg; break;
            case 'l': lang = optarg; break;
            case 's': steps = atoi(optarg); break;
            case 'p': speed = strtof(optarg, NULL); break;
            case 'o': output = optarg; break;
            case 'h': usage(argv[0]); return 0;
            default:  usage(argv[0]); return 1;
        }
    }

    /* Collect remaining args as text */
    char text[8192] = "";
    for (int i = optind; i < argc; i++) {
        if (i > optind) strcat(text, " ");
        strncat(text, argv[i], sizeof(text) - strlen(text) - 2);
    }

    /* Read from stdin if no text given */
    if (text[0] == '\0') {
        size_t total = 0;
        char buf[1024];
        while (fgets(buf, sizeof(buf), stdin)) {
            strncat(text, buf, sizeof(text) - total - 2);
            total += strlen(buf);
        }
        /* Trim trailing newline */
        size_t len = strlen(text);
        if (len > 0 && text[len - 1] == '\n') text[len - 1] = '\0';
    }

    if (text[0] == '\0') {
        fprintf(stderr, "Error: no text provided\n");
        usage(argv[0]);
        return 1;
    }

    /* Default model dir */
    if (!model_dir) {
        static char default_dir[512];
        const char *home = getenv("HOME");
        snprintf(default_dir, sizeof(default_dir), "%s/.cache/supertonic3/stbin", home);
        model_dir = default_dir;
    }

    /* Load model */
    st_ctx *ctx = st_load(model_dir);
    if (!ctx) {
        fprintf(stderr, "Failed to load model from %s\n", model_dir);
        return 1;
    }

    /* Synthesize with timing */
    float *wav = NULL;
    int n_samples = 0;
    st_timing timing;
    int rc = st_synthesize_timed(ctx, text, voice, lang, steps, speed, &wav, &n_samples, &timing);
    if (rc != 0) {
        fprintf(stderr, "Synthesis failed\n");
        st_free(ctx);
        return 1;
    }

    /* Print per-stage timing */
    fprintf(stderr, "\n  === Timing Breakdown ===\n");
    fprintf(stderr, "  Text processing:   %7.1f ms\n", timing.text_processing_ms);
    fprintf(stderr, "  Duration predict:  %7.1f ms\n", timing.duration_predict_ms);
    fprintf(stderr, "  Text encoder:      %7.1f ms\n", timing.text_encode_ms);
    fprintf(stderr, "  Denoiser total:    %7.1f ms  (%d steps, %.1f ms/step)\n",
            timing.denoise_total_ms, timing.denoise_steps,
            timing.denoise_steps > 0 ? timing.denoise_total_ms / timing.denoise_steps : 0.0);
    fprintf(stderr, "  Vocoder:           %7.1f ms\n", timing.vocoder_ms);
    fprintf(stderr, "  Total:             %7.1f ms\n", timing.total_ms);
    fprintf(stderr, "  Audio duration:    %7.3f s\n", timing.audio_duration_s);
    fprintf(stderr, "  Realtime factor:   %7.1fx\n",
            timing.total_ms > 0 ? (timing.audio_duration_s * 1000.0) / timing.total_ms : 0.0);

    /* Write output */
    write_wav(output, wav, n_samples, st_sample_rate(ctx));

    st_free_audio(wav);
    st_free(ctx);
    return 0;
}
