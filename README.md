# metalsonic

Native inference engine for Mac M-series, optimized first for [Supertonic](https://github.com/Supertone-Inc/supertonic) TTS on Metal.

Self-contained C + Objective-C + Metal — no Python runtime, no ONNX Runtime, no PyTorch at inference time. Weights are converted ahead of time from ONNX to a flat `.stbin` format.

## Why

This engine goes straight to Metal compute shaders, Apple AMX (via MPS), and the Accelerate framework — no graph executor, no Python overhead — and runs **9–11x realtime** on an M1 Max for an 8-step denoise, roughly **2x faster than ONNX Runtime** end to end.

| Component          | ONNX Runtime | metalsonic CPU | metalsonic GPU | Speedup vs ONNX |
|--------------------|-------------:|---------------:|---------------:|----------------:|
| Denoiser (8 steps) |     1333 ms  |        688 ms  |        587 ms  |   1.9–2.3x      |
| Vocoder            |       98 ms  |         67 ms  |         47 ms  |   1.5–2.1x      |
| **Total**          |    ~1430 ms  |        773 ms  |        651 ms  | **~2.2x**       |

(~110-char prompt → 7.1 s of audio, 8 denoise steps, 7-run steady state, M1 Max.)

The denoiser runs on the CPU (Accelerate/AMX) by default and matches ONNX Runtime bit-for-bit (cosine ≈ 0.99999 vs the reference). A Metal GPU denoiser is available via `ST_GPU_DENOISE=1`; it's modestly faster on longer utterances (where the latent is large enough to amortize GPU dispatch) and ties the CPU on short ones, at a small fidelity cost (cosine ≈ 0.9987). The vocoder and text encoder run on the GPU/CPU respectively in both modes.

For a full walkthrough — prereqs, getting Supertonic ONNX weights, converting, building, library usage, and troubleshooting — see [GUIDE.md](GUIDE.md).

## Build

Requires macOS, Xcode (not just Command Line Tools — `metal` compiler lives in Xcode), and Apple Silicon.

```sh
make            # builds the `supertonic` CLI + ops.metallib
make lib        # builds libsupertonic.dylib
```

## Convert weights

Point `convert.py` at the directory containing the four Supertonic ONNX files (`duration_predictor.onnx`, `text_encoder.onnx`, `vector_estimator.onnx`, `vocoder.onnx`):

```sh
python3 convert.py --src ~/.cache/supertonic3/onnx --dst ./weights
```

This produces four `.stbin` files (~400MB total) plus the tokenizer JSONs. The repo ignores `weights/` — regenerate locally.

## Run

```sh
./supertonic --weights ./weights --voice F1 --text "Hello world" --out out.wav
```

## Layout

| File              | Role                                                              |
|-------------------|-------------------------------------------------------------------|
| `engine.h/.c`     | Tensor type, BLAS-backed CPU ops, weight loader                   |
| `metal.h/.m`      | Metal device wrapper, command-encoder batching, MPS GEMM, pooling |
| `ops.metal`       | Compute shaders (conv1d, layernorm, attention, RoPE, etc.)        |
| `pipeline.c`      | The four model graphs: duration, text encoder, denoiser, vocoder  |
| `denoise2.c`      | Spec-faithful vector estimator (CFG denoiser) — CPU + Metal GPU   |
| `ref_denoiser.py` | NumPy reference for the denoiser, validated against ONNX (~2e-6)  |
| `text.h/.c`       | Unicode normalization → token ids                                 |
| `main.c`          | CLI entry point                                                   |
| `convert.py`      | ONNX → `.stbin` weight extractor                                  |
| `test_refs/`      | Small reference outputs from ONNX Runtime for parity checking     |
| `MIGRATION.md`    | Playbook for porting another ONNX model the same way              |

## Status

- Duration predictor — CPU, matches ONNX exactly
- Text encoder — CPU + BLAS, ~37 ms
- Vector estimator (denoiser) — flow-matching DiT with text RoPE cross-attention,
  style (tanh-key) cross-attention, and classifier-free guidance. CPU path
  (Accelerate) matches ONNX to ~1e-6; opt-in Metal GPU path via `ST_GPU_DENOISE=1`.
- Vocoder — Metal GPU end-to-end, ~47–67 ms

The GPU denoiser needs the freshly built `ops.metallib` next to the binary (or in
the model dir's parent). The default CPU path needs only the `.stbin` weights.
