/*
 * test_vocoder_main.c — Run the vocoder stage in isolation for validation.
 *
 * Usage: ./test_vocoder <model_dir> [input.bin] [output.bin]
 *
 * Input: raw float32 binary of shape [1, 144, 28] (the denoiser output)
 * Output: raw float32 binary of the waveform
 */
#include "engine.h"
#include "text.h"
#include "supertonic.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Defined in pipeline.c */
st_tensor *st_vocoder_forward(st_ctx *ctx, const st_tensor *latent);

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model_dir> [input.bin] [output.bin]\n", argv[0]);
        return 1;
    }

    const char *model_dir = argv[1];
    const char *input_path = argc > 2 ? argv[2] : "/tmp/vocoder_input.bin";
    const char *output_path = argc > 3 ? argv[3] : "/tmp/vocoder_output.bin";

    /* Load model */
    st_ctx *ctx = st_load(model_dir);
    if (!ctx) return 1;

    /* Verify vocoder weights loaded */
    if (!ctx->voc.proj_in_w) {
        fprintf(stderr, "Error: vocoder weights not loaded\n");
        st_free(ctx);
        return 1;
    }
    fprintf(stderr, "Vocoder weights: proj_in [%lld,%lld,%lld]\n",
            ctx->voc.proj_in_w->shape[0],
            ctx->voc.proj_in_w->shape[1],
            ctx->voc.proj_in_w->shape[2]);

    /* Load input latent */
    FILE *f = fopen(input_path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", input_path); return 1; }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    float *input_data = malloc(size);
    fread(input_data, 1, size, f);
    fclose(f);

    int n_floats = (int)(size / sizeof(float));
    int latent_ch = 144;
    int latent_len = n_floats / latent_ch;
    fprintf(stderr, "Input: [1, %d, %d] (%d floats)\n", latent_ch, latent_len, n_floats);

    int64_t shape[] = { 1, latent_ch, latent_len };
    st_tensor *latent = st_tensor_from_data(input_data, 3, shape);

    /* Run vocoder (warm up) */
    st_tensor *wav = st_vocoder_forward(ctx, latent);
    st_tensor_free(wav);

    /* Timed run */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    wav = st_vocoder_forward(ctx, latent);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    fprintf(stderr, "Vocoder output: %lld samples in %.1f ms\n", wav->numel, ms);

    /* Write output */
    f = fopen(output_path, "wb");
    fwrite(wav->data, sizeof(float), wav->numel, f);
    fclose(f);
    fprintf(stderr, "Wrote %s (%lld floats, %lld bytes)\n",
            output_path, wav->numel, wav->numel * (int64_t)sizeof(float));

    st_tensor_free(wav);
    st_tensor_free(latent);
    st_free(ctx);
    return 0;
}
