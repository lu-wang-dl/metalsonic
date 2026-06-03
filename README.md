# metalsonic

Native inference engine for Mac M-series, optimized first for [Supertonic](https://github.com/Supertone-Inc/supertonic) TTS on Metal.

Self-contained C + Objective-C + Metal — no Python runtime, no ONNX Runtime, no PyTorch at inference time. Weights are converted ahead of time from ONNX to a flat `.stbin` format.

## Why

Supertonic TTS in ONNX Runtime hits ~5.2x realtime on an M1 Max for an 8-step denoise. This engine reaches **30x realtime** for the same workload by going straight to Metal compute shaders, Apple AMX (via MPS), and the Accelerate framework — with no graph executor and no Python overhead.

| Component       | ONNX Runtime | metalsonic | Speedup |
|-----------------|--------------|------------|---------|
| Denoiser (8 steps) | 880 ms     | 200 ms     | 4.4x    |
| Vocoder         | 69 ms        | 55 ms      | 1.3x    |
| Text encoder    | 12 ms        | 16 ms      | 0.75x   |
| **Total**       | **935 ms**   | **275 ms** | **3.4x**|

(135-token prompt, 8 denoise steps, steady state, M1 Max. Full history in `BENCHMARK_COMPARISON.md`.)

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
| `text.h/.c`       | Unicode normalization → token ids                                 |
| `main.c`          | CLI entry point                                                   |
| `convert.py`      | ONNX → `.stbin` weight extractor                                  |
| `test_refs/`      | Small reference outputs from ONNX Runtime for parity checking     |
| `MIGRATION.md`    | Playbook for porting another ONNX model the same way              |

## Status

- Duration predictor — CPU, matches ONNX exactly
- Text encoder — CPU + BLAS, ~16 ms
- Vector estimator (denoiser) — Metal GPU end-to-end including attention, 25 ms/step
- Vocoder — Metal GPU end-to-end, 55 ms
