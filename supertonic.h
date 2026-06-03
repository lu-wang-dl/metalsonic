/*
 * supertonic.h — Public API for the Supertonic Metal TTS engine.
 *
 * Usage:
 *   st_ctx *ctx = st_load("path/to/weights/");
 *   float *wav = NULL;
 *   int n_samples = 0;
 *   st_synthesize(ctx, "Hello world.", "M1", "en", 8, 1.05f, &wav, &n_samples);
 *   // wav is 44100 Hz float32 mono PCM
 *   st_free_audio(wav);
 *   st_free(ctx);
 */

#ifndef SUPERTONIC_H
#define SUPERTONIC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct st_ctx st_ctx;

/* Load all model weights from directory (expects *.stbin files from convert.py). */
st_ctx *st_load(const char *model_dir);

/* Synthesize speech. Caller must st_free_audio() the returned buffer.
 * voice: "M1".."M5", "F1".."F5"
 * lang:  "en", "ko", "ja", etc. or "na" for auto
 * steps: denoising steps (5-12, default 8)
 * speed: speech speed multiplier (0.7-2.0, default 1.05)
 */
int st_synthesize(st_ctx *ctx,
                  const char *text,
                  const char *voice,
                  const char *lang,
                  int steps,
                  float speed,
                  float **out_wav,
                  int *out_n_samples);

/* Free audio buffer returned by st_synthesize. */
void st_free_audio(float *wav);

/* Free model context. */
void st_free(st_ctx *ctx);

/* Get sample rate (always 44100). */
int st_sample_rate(const st_ctx *ctx);

/* ─── Per-stage timing (for profiling) ─────────────────────────── */

#define ST_MAX_DENOISE_STEPS 16

typedef struct {
    double text_processing_ms;
    double duration_predict_ms;
    double text_encode_ms;
    double denoise_total_ms;
    double denoise_step_ms[ST_MAX_DENOISE_STEPS];
    int    denoise_steps;
    double vocoder_ms;
    double total_ms;
    int    n_samples;
    float  audio_duration_s;
} st_timing;

/* Synthesize with per-stage timing returned.
 * Same args as st_synthesize but also fills *timing. */
int st_synthesize_timed(st_ctx *ctx,
                        const char *text,
                        const char *voice,
                        const char *lang,
                        int steps,
                        float speed,
                        float **out_wav,
                        int *out_n_samples,
                        st_timing *timing);

#ifdef __cplusplus
}
#endif

#endif /* SUPERTONIC_H */
