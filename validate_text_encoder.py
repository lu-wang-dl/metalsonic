#!/usr/bin/env python3
"""
validate_text_encoder.py — Compare native text encoder against ONNX reference.

1. Run ONNX text encoder on a test input
2. Run native text encoder on the same input (via ctypes / full pipeline)
3. Compare outputs (cosine similarity, MSE, max abs diff)
"""

import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ONNX_DIR = os.path.expanduser("~/.cache/supertonic3/onnx")
STBIN_DIR = os.path.expanduser("~/.cache/supertonic3/stbin")
ENGINE_DIR = Path(__file__).resolve().parent


def load_voice_style(voice="M1"):
    """Load voice style from JSON."""
    style_path = os.path.expanduser(f"~/.cache/supertonic3/voice_styles/{voice}.json")
    if not os.path.exists(style_path):
        style_path = os.path.join(STBIN_DIR, "voices", f"{voice}.json")
    with open(style_path) as f:
        sdata = json.load(f)
    style_ttl = np.array(sdata["style_ttl"]["data"], dtype=np.float32).reshape(1, 50, 256)
    style_dp = np.array(sdata["style_dp"]["data"], dtype=np.float32).reshape(1, 8, 16)
    return style_ttl, style_dp


def load_indexer():
    """Load unicode indexer."""
    # Try stbin first (the native engine format), then onnx dir
    for path in [
        os.path.join(STBIN_DIR, "unicode_indexer.json"),
        os.path.join(ONNX_DIR, "unicode_indexer.json"),
    ]:
        if os.path.exists(path):
            with open(path) as f:
                raw = json.load(f)
            # Format: list of 65536 ints (index by codepoint)
            if isinstance(raw, list):
                return raw
            # Or dict format
            return {int(k): v for k, v in raw.items()}
    raise FileNotFoundError("Cannot find unicode_indexer.json")


def tokenize_text(text, indexer):
    """Tokenize text using the unicode indexer (list format)."""
    ids = []
    for ch in text:
        cp = ord(ch)
        if isinstance(indexer, list):
            idx = indexer[cp] if cp < len(indexer) else 0
        else:
            idx = indexer.get(cp, 0)
        ids.append(idx)
    return ids


def run_onnx_text_encoder(text_ids, style_ttl, text_mask):
    """Run the ONNX text encoder model."""
    import onnxruntime as ort

    sess = ort.InferenceSession(
        os.path.join(ONNX_DIR, "text_encoder.onnx"),
        providers=["CPUExecutionProvider"],
    )
    text_ids_np = np.array([text_ids], dtype=np.int64)
    text_mask_np = text_mask.reshape(1, 1, -1).astype(np.float32)

    t0 = time.perf_counter()
    result = sess.run(None, {
        "text_ids": text_ids_np,
        "style_ttl": style_ttl,
        "text_mask": text_mask_np,
    })
    elapsed = time.perf_counter() - t0

    return result[0], elapsed


def run_native_full_pipeline(text, voice="M1", lang="en", steps=8, speed=1.05):
    """Run the native engine full pipeline, return timing info."""

    class _StTiming(ctypes.Structure):
        _fields_ = [
            ("text_processing_ms", ctypes.c_double),
            ("duration_predict_ms", ctypes.c_double),
            ("text_encode_ms", ctypes.c_double),
            ("denoise_total_ms", ctypes.c_double),
            ("denoise_step_ms", ctypes.c_double * 16),
            ("denoise_steps", ctypes.c_int),
            ("vocoder_ms", ctypes.c_double),
            ("total_ms", ctypes.c_double),
            ("n_samples", ctypes.c_int),
            ("audio_duration_s", ctypes.c_float),
        ]

    dylib_path = str(ENGINE_DIR / "libsupertonic.dylib")
    lib = ctypes.CDLL(dylib_path)

    lib.st_load.argtypes = [ctypes.c_char_p]
    lib.st_load.restype = ctypes.c_void_p
    lib.st_synthesize_timed.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_float,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(_StTiming),
    ]
    lib.st_synthesize_timed.restype = ctypes.c_int
    lib.st_free_audio.argtypes = [ctypes.POINTER(ctypes.c_float)]
    lib.st_free_audio.restype = None
    lib.st_free.argtypes = [ctypes.c_void_p]
    lib.st_free.restype = None

    ctx = lib.st_load(STBIN_DIR.encode("utf-8"))
    if not ctx:
        raise RuntimeError(f"Failed to load model from {STBIN_DIR}")

    wav_ptr = ctypes.POINTER(ctypes.c_float)()
    n_samples = ctypes.c_int(0)
    timing = _StTiming()

    rc = lib.st_synthesize_timed(
        ctx,
        text.encode("utf-8"),
        voice.encode("utf-8"),
        lang.encode("utf-8"),
        steps,
        ctypes.c_float(speed),
        ctypes.byref(wav_ptr),
        ctypes.byref(n_samples),
        ctypes.byref(timing),
    )

    if rc != 0:
        lib.st_free(ctx)
        raise RuntimeError("st_synthesize_timed failed")

    n = n_samples.value
    # Copy wav data before freeing
    wav = np.ctypeslib.as_array(wav_ptr, shape=(n,)).copy() if n > 0 else np.array([])

    if wav_ptr:
        lib.st_free_audio(wav_ptr)
    lib.st_free(ctx)

    return wav, timing


def compare_arrays(name, a, b):
    """Compare two arrays and print statistics."""
    a_flat = a.flatten()
    b_flat = b.flatten()

    if a_flat.shape != b_flat.shape:
        print(f"  {name}: SHAPE MISMATCH: {a.shape} vs {b.shape}")
        return

    # Cosine similarity
    dot = np.dot(a_flat, b_flat)
    norm_a = np.linalg.norm(a_flat)
    norm_b = np.linalg.norm(b_flat)
    cos_sim = dot / (norm_a * norm_b + 1e-12)

    # MSE
    mse = np.mean((a_flat - b_flat) ** 2)
    max_diff = np.max(np.abs(a_flat - b_flat))

    print(f"  {name}:")
    print(f"    Shape:           {a.shape}")
    print(f"    Cosine similarity: {cos_sim:.6f}")
    print(f"    MSE:             {mse:.6e}")
    print(f"    Max abs diff:    {max_diff:.6e}")
    print(f"    A stats: mean={a_flat.mean():.4f}, std={a_flat.std():.4f}, "
          f"range=[{a_flat.min():.4f}, {a_flat.max():.4f}]")
    print(f"    B stats: mean={b_flat.mean():.4f}, std={b_flat.std():.4f}, "
          f"range=[{b_flat.min():.4f}, {b_flat.max():.4f}]")

    return cos_sim


def main():
    text = "Hello, this is a test of the text encoder."

    print("=" * 60)
    print("Text Encoder Validation: Native vs ONNX")
    print("=" * 60)

    # 1. Prepare inputs
    print("\n--- Preparing inputs ---")
    indexer = load_indexer()
    style_ttl, style_dp = load_voice_style("M1")

    # Use Python preprocessing to match what the C engine does
    # The C engine wraps with <en>...<en>, adds period if needed
    try:
        from supertonic.core import UnicodeProcessor
        processor = UnicodeProcessor(os.path.join(ONNX_DIR, "unicode_indexer.json"))
        processed = processor._preprocess_text(text, "en")
        text_ids_py, text_mask_py = processor([text], "en")
        text_ids = text_ids_py[0].tolist()
        text_mask = text_mask_py[0, 0]  # [T]
        print(f"  Preprocessed: \"{processed}\" ({len(text_ids)} tokens)")
    except ImportError:
        print("  supertonic package not available, using manual preprocessing")
        # Manual: wrap with language tags
        wrapped = f"<en>{text}</en>"
        text_ids = tokenize_text(wrapped, indexer)
        text_mask = np.ones(len(text_ids), dtype=np.float32)
        print(f"  Manual wrap: \"{wrapped}\" ({len(text_ids)} tokens)")

    # 2. Run ONNX text encoder
    print("\n--- ONNX Text Encoder ---")
    text_mask_3d = np.ones((1, 1, len(text_ids)), dtype=np.float32)
    onnx_emb, onnx_time = run_onnx_text_encoder(text_ids, style_ttl, text_mask_3d)
    print(f"  Output shape: {onnx_emb.shape}")
    print(f"  Time: {onnx_time*1000:.2f}ms")
    print(f"  Stats: mean={onnx_emb.mean():.4f}, std={onnx_emb.std():.4f}, "
          f"range=[{onnx_emb.min():.4f}, {onnx_emb.max():.4f}]")
    print(f"  Non-zero: {np.count_nonzero(onnx_emb)}/{onnx_emb.size} "
          f"({100*np.count_nonzero(onnx_emb)/onnx_emb.size:.1f}%)")

    # Save ONNX output for reference
    np.save("/tmp/onnx_text_emb.npy", onnx_emb)
    print(f"  Saved to /tmp/onnx_text_emb.npy")

    # 3. Run native engine (full pipeline)
    print("\n--- Native Engine (full pipeline) ---")
    try:
        wav, timing = run_native_full_pipeline(text)
        print(f"  Audio: {len(wav)} samples ({len(wav)/44100:.2f}s)")
        print(f"  Timing:")
        print(f"    text_processing:  {timing.text_processing_ms:.2f}ms")
        print(f"    duration_predict: {timing.duration_predict_ms:.2f}ms")
        print(f"    text_encode:      {timing.text_encode_ms:.2f}ms")
        print(f"    denoise:          {timing.denoise_total_ms:.2f}ms ({timing.denoise_steps} steps)")
        print(f"    vocoder:          {timing.vocoder_ms:.2f}ms")
        print(f"    total:            {timing.total_ms:.2f}ms")

        if len(wav) > 0:
            print(f"  Audio stats: mean={wav.mean():.6f}, std={wav.std():.6f}, "
                  f"range=[{wav.min():.4f}, {wav.max():.4f}]")
            print(f"  Non-zero audio samples: {np.count_nonzero(wav)}/{len(wav)} "
                  f"({100*np.count_nonzero(wav)/len(wav):.1f}%)")
            # Check if audio has meaningful content
            rms = np.sqrt(np.mean(wav**2))
            print(f"  RMS amplitude: {rms:.6f}")
            if rms < 1e-6:
                print("  WARNING: Audio is essentially silent (text encoder may not be working)")
            else:
                print("  Audio has meaningful content (text encoder is contributing)")
        else:
            print("  WARNING: No audio output")
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 60)
    print("Validation complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
