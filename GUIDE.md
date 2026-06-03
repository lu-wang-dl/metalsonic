# Build and Use Guide

End-to-end walkthrough: install prereqs → get Supertonic weights → convert → build → synthesize. Then library usage and troubleshooting.

If you just want the elevator pitch, see [README.md](README.md).

---

## 1. Prerequisites

| Requirement       | Why                                                    | Check                            |
|-------------------|--------------------------------------------------------|----------------------------------|
| Apple Silicon Mac | Metal compute + Accelerate AMX paths                   | `uname -m` → `arm64`             |
| macOS 13+         | Metal 3 shading language                               | `sw_vers -productVersion`        |
| Xcode (full)      | The `metal` and `metallib` compilers ship only here    | `xcode-select -p` → `/Applications/Xcode.app/...` |
| Python 3.10+      | Weight conversion only (not needed at inference time)  | `python3 --version`              |

Command Line Tools alone is **not enough** — `metal` compiler lives inside Xcode. If `make` errors with `metal: command not found`, install Xcode from the App Store and run `sudo xcode-select -s /Applications/Xcode.app/Contents/Developer`.

Python deps for conversion only:

```sh
pip install onnx numpy
# or, if you can't install onnx:
pip install onnxruntime numpy
```

---

## 2. Get the Supertonic ONNX models

The engine doesn't ship weights — it converts them from upstream Supertonic. Two ways to get them:

**Option A — `download_weights.py` (recommended).** Pulls directly from HuggingFace, no extra packages beyond `huggingface_hub`:

```sh
pip install huggingface_hub
python3 download_weights.py                       # → ~/.cache/supertonic3/onnx/
python3 download_weights.py --convert             # download + run convert.py
python3 download_weights.py --dst ./onnx          # custom destination
python3 download_weights.py --repo-id ORG/FORK    # use a different repo
```

The script targets `Supertone/supertonic-3` by default. Set `HF_TOKEN` or pass `--token` if the repo is gated.

**Option B — upstream Python package.** Let the official `supertonic` package handle it (also fetches voice styles):

```sh
pip install supertonic
python -c "from supertonic import TTS; TTS(auto_download=True)"
```

Either way you should end up with `~/.cache/supertonic3/onnx/` containing the four ONNX files plus `unicode_indexer.json`, `tts.json`, and `voice_styles/`:

```
~/.cache/supertonic3/
├── onnx/
│   ├── duration_predictor.onnx
│   ├── text_encoder.onnx
│   ├── vector_estimator.onnx       (largest, ~256 MB)
│   ├── vocoder.onnx
│   ├── unicode_indexer.json
│   └── tts.json
└── voice_styles/
    ├── F1.json ... F5.json
    └── M1.json ... M5.json
```

---

## 3. Convert weights to `.stbin`

```sh
python3 convert.py --src ~/.cache/supertonic3/onnx --dst ./weights
```

Output:

```
weights/
├── duration_predictor.stbin    (~3.5 MB)
├── text_encoder.stbin          (~36 MB)
├── vector_estimator.stbin      (~256 MB)
├── vocoder.stbin               (~101 MB)
├── unicode_indexer.json
├── tts.json
└── voices/                     (copied from cache)
    └── F1.json ... M5.json
```

`weights/` is `.gitignore`d — regenerate locally per machine.

The `.stbin` format is a tiny header + index + 64-byte-aligned float32 blobs, mapped into memory at load time. Convert once, never again.

---

## 4. Build

```sh
make            # → ./supertonic (CLI) + ops.metallib (shader binary)
make lib        # → libsupertonic.dylib for embedding in other apps
make clean      # remove all build artifacts
```

The two outputs you ship together are the executable (or `.dylib`) and `ops.metallib` — the CLI looks for `ops.metallib` next to the binary by default.

---

## 5. CLI usage

```sh
./supertonic --model-dir ./weights --voice F1 --output hello.wav "Hello, world."
```

| Flag           | Default                          | Notes                                  |
|----------------|----------------------------------|----------------------------------------|
| `--model-dir`  | `~/.cache/supertonic3/stbin`     | Directory with the four `.stbin` files |
| `--voice`      | `M1`                             | `M1`–`M5`, `F1`–`F5`                   |
| `--lang`       | `en`                             | `en`, `ko`, `ja`, … or `na` for auto   |
| `--steps`      | `8`                              | Denoise steps, 5–12 (quality ↔ speed)  |
| `--speed`      | `1.05`                           | Speech rate, 0.7–2.0                   |
| `--output`     | `output.wav`                     | 44.1 kHz mono float32 WAV              |
| `--help`       |                                  | Print usage                            |

Text comes from the positional arg or stdin:

```sh
echo "Piped from stdin." | ./supertonic --model-dir ./weights --output piped.wav
```

The CLI prints per-stage timings on completion (text → duration → text encoder → denoise steps → vocoder → total).

---

## 6. Library usage (`libsupertonic.dylib`)

Public API is in [`supertonic.h`](supertonic.h) — six functions, no global state.

```c
#include "supertonic.h"

int main(void) {
    st_ctx *ctx = st_load("./weights");
    if (!ctx) return 1;

    float *wav = NULL;
    int n_samples = 0;
    int ok = st_synthesize(ctx,
                           "Hello from libsupertonic.",
                           "F1",   /* voice */
                           "en",   /* lang  */
                           8,      /* denoise steps */
                           1.05f,  /* speed */
                           &wav, &n_samples);
    if (!ok) { st_free(ctx); return 2; }

    /* wav is 44100 Hz, float32, mono, length n_samples. */
    /* ... do something with the buffer ... */

    st_free_audio(wav);
    st_free(ctx);
    return 0;
}
```

Compile against the dylib:

```sh
clang -O2 -std=c11 myapp.c -L. -lsupertonic -Wl,-rpath,@loader_path -o myapp
```

`ops.metallib` must sit next to either the dylib or the host binary at runtime.

For profiling, use `st_synthesize_timed()` — same signature plus an `st_timing*` out-param that records per-stage milliseconds including each denoise step.

---

## 7. Verify against ONNX (optional)

`test_validate.py` runs the native engine and ONNX Runtime side-by-side and reports cosine similarity per stage. Useful if you change a kernel and want to confirm parity:

```sh
pip install onnxruntime
python3 test_validate.py                  # all checks
python3 test_validate.py --test stages    # ONNX vs native, per stage
python3 test_validate.py --bench          # timing comparison
```

`test_refs/` contains small `.npy` reference outputs captured from a known-good ONNX run, used by the C-side `test_ops` binary.

---

## 8. Troubleshooting

**`metal: command not found`** — You have Command Line Tools but not full Xcode. Install Xcode, then `sudo xcode-select -s /Applications/Xcode.app/Contents/Developer`.

**`Failed to load ops.metallib`** — The runtime looks next to the binary first, then `../ops.metallib`. Either keep `ops.metallib` alongside `./supertonic` or set `cd` to the build dir.

**`Failed to load weights`** — Check that all four `.stbin` files plus `unicode_indexer.json`, `tts.json`, and `voices/*.json` are in `--model-dir`. Re-run `convert.py` if the cache moved.

**Garbled or silent audio** — Likely a voice/language mismatch. Try `--voice M1 --lang en` first; some voice styles only work well with specific languages.

**Slow first run** — The Metal pipeline compiles shader variants on first dispatch. Steady-state timings (run 2+) are what the benchmarks report.

**High RSS** — Expected ~730 MB after warmup (model weights + Metal buffer pool). Buffers are pooled, not freed mid-run.

---

## 9. Repo layout reference

| File                       | Role                                                   |
|----------------------------|--------------------------------------------------------|
| `supertonic.h`             | Public API (6 functions)                               |
| `engine.h` / `engine.c`    | Tensor type, CPU ops (BLAS/Accelerate), weight loader  |
| `metal.h` / `metal.m`      | Metal device, command batching, MPS GEMM, buffer pool  |
| `ops.metal`                | All compute shaders                                    |
| `pipeline.c`               | The four model graphs                                  |
| `text.h` / `text.c`        | Unicode normalization → token ids                      |
| `main.c`                   | CLI entry point                                        |
| `Makefile`                 | Builds CLI, dylib, and `ops.metallib`                  |
| `convert.py`               | ONNX → `.stbin` weight extractor                       |
| `test_validate.py`         | Parity checks vs ONNX Runtime                          |
| `test_ops.c`               | C-side op-level tests against `test_refs/*.npy`        |
| `MIGRATION.md`             | Playbook for porting another ONNX model the same way   |
| `BENCHMARK_COMPARISON.md`  | Full optimization history (P0 → P7)                    |
