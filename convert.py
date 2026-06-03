#!/usr/bin/env python3
"""
convert.py — Extract weights from Supertonic ONNX models into .stbin format.

Reads the 4 ONNX model files and the config/indexer JSONs from the Supertonic
cache directory and writes them into a flat binary format that the C engine
can mmap directly.

Usage:
    python3 convert.py [--src ~/.cache/supertonic3/onnx] [--dst ./weights]

Output files:
    weights/duration_predictor.stbin
    weights/text_encoder.stbin
    weights/vector_estimator.stbin
    weights/vocoder.stbin
    weights/unicode_indexer.json   (copied)
    weights/tts.json               (copied)
    weights/voices/M1.json ...     (copied)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
from pathlib import Path

import numpy as np

# .stbin format constants
ST_MAGIC = 0x53545453  # "STTS"
ST_VERSION = 1
ST_DTYPE_F32 = 0
ST_DTYPE_I64 = 1
ALIGNMENT = 64  # data alignment in bytes


def onnx_to_numpy(model_path: str) -> dict[str, np.ndarray]:
    """Extract all initializer tensors from an ONNX model."""
    try:
        import onnx
    except ImportError:
        # Fallback: use onnxruntime to get weights via inference session internals
        print(f"  (onnx package not found, using onnxruntime fallback)")
        return _onnx_to_numpy_ort(model_path)

    model = onnx.load(model_path)
    weights = {}
    for init in model.graph.initializer:
        arr = np.frombuffer(init.raw_data, dtype=_onnx_dtype(init.data_type))
        arr = arr.reshape(list(init.dims)) if init.dims else arr
        weights[init.name] = arr.copy()
    return weights


def _onnx_dtype(dt: int) -> np.dtype:
    """Map ONNX TensorProto.DataType to numpy dtype."""
    mapping = {1: np.float32, 2: np.uint8, 3: np.int8, 5: np.int16,
               6: np.int32, 7: np.int64, 11: np.float64, 12: np.uint32}
    return np.dtype(mapping.get(dt, np.float32))


def _onnx_to_numpy_ort(model_path: str) -> dict[str, np.ndarray]:
    """Fallback: extract weights using onnxruntime's model inspection."""
    import onnxruntime as ort

    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    weights = {}

    # Access model metadata to get initializer names
    # onnxruntime doesn't expose initializers directly, so we parse the protobuf
    import onnx
    model = onnx.load(model_path)
    for init in model.graph.initializer:
        arr = np.frombuffer(init.raw_data, dtype=_onnx_dtype(init.data_type))
        arr = arr.reshape(list(init.dims)) if init.dims else arr
        weights[init.name] = arr.copy()
    return weights


def write_stbin(path: str, weights: dict[str, np.ndarray]) -> None:
    """Write weights dict to .stbin format."""
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)

    # Convert all weights to float32 for the engine
    processed = {}
    for name, arr in weights.items():
        if arr.dtype == np.int64:
            # Keep int64 for embedding indices etc. Actually, convert to f32
            # since the engine works in f32. Embeddings are stored as f32.
            processed[name] = arr.astype(np.float32)
        elif arr.dtype != np.float32:
            processed[name] = arr.astype(np.float32)
        else:
            processed[name] = arr
    weights = processed

    num_tensors = len(weights)

    # Build index entries and compute data offsets
    entries = []
    data_offset = 0
    for name, arr in weights.items():
        data_size = arr.nbytes
        entries.append({
            "name": name,
            "ndim": arr.ndim,
            "shape": list(arr.shape),
            "dtype": ST_DTYPE_F32,
            "data_offset": data_offset,
            "data_size": data_size,
        })
        # Align next tensor
        data_offset += data_size
        padding = (ALIGNMENT - (data_offset % ALIGNMENT)) % ALIGNMENT
        data_offset += padding

    # Write file
    with open(path, "wb") as f:
        # Header
        f.write(struct.pack("<III", ST_MAGIC, ST_VERSION, num_tensors))

        # Index
        for e in entries:
            name_bytes = e["name"].encode("utf-8")
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)
            f.write(struct.pack("<I", e["ndim"]))
            for s in e["shape"]:
                f.write(struct.pack("<q", s))  # int64
            f.write(struct.pack("<I", e["dtype"]))
            f.write(struct.pack("<QQ", e["data_offset"], e["data_size"]))

        # Data (aligned)
        data_start = f.tell()
        for i, (name, arr) in enumerate(weights.items()):
            expected_pos = data_start + entries[i]["data_offset"]
            current = f.tell()
            if current < expected_pos:
                f.write(b"\x00" * (expected_pos - current))
            f.write(arr.tobytes())

    total_mb = os.path.getsize(path) / 1e6
    print(f"  Wrote {path}: {num_tensors} tensors, {total_mb:.1f} MB")


def convert_model(src_dir: str, dst_dir: str, name: str) -> None:
    """Convert one ONNX model to .stbin."""
    onnx_path = os.path.join(src_dir, f"{name}.onnx")
    stbin_path = os.path.join(dst_dir, f"{name}.stbin")

    if not os.path.exists(onnx_path):
        print(f"  Skipping {name}: {onnx_path} not found")
        return

    print(f"  Converting {name}...")
    size_mb = os.path.getsize(onnx_path) / 1e6
    print(f"    ONNX: {size_mb:.1f} MB")

    weights = onnx_to_numpy(onnx_path)
    print(f"    Extracted {len(weights)} tensors")

    # Print tensor summary
    total_params = 0
    for tname, arr in sorted(weights.items()):
        total_params += arr.size
        if arr.size > 100000:  # only print large tensors
            print(f"      {tname}: {arr.shape} {arr.dtype} ({arr.size/1e6:.1f}M params)")

    print(f"    Total parameters: {total_params/1e6:.1f}M")

    write_stbin(stbin_path, weights)


def main():
    parser = argparse.ArgumentParser(description="Convert Supertonic ONNX → .stbin")
    parser.add_argument("--src", default=os.path.expanduser("~/.cache/supertonic3/onnx"),
                        help="Source directory with ONNX models")
    parser.add_argument("--dst", default="weights",
                        help="Destination directory for .stbin files")
    args = parser.parse_args()

    src = args.src
    dst = args.dst

    if not os.path.exists(src):
        print(f"Error: source directory not found: {src}")
        print("Run the Python supertonic package first to download models:")
        print("  python -c 'from supertonic import TTS; TTS(auto_download=True)'")
        return

    os.makedirs(dst, exist_ok=True)

    print(f"Converting Supertonic models: {src} → {dst}\n")

    # Convert each ONNX model
    models = ["duration_predictor", "text_encoder", "vector_estimator", "vocoder"]
    for name in models:
        convert_model(src, dst, name)
        print()

    # Copy supporting files
    for fname in ["unicode_indexer.json", "tts.json"]:
        src_path = os.path.join(src, fname)
        dst_path = os.path.join(dst, fname)
        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)
            print(f"  Copied {fname}")

    # Copy voice styles (may be under voice_styles/ at cache root, not under onnx/)
    voices_dst = os.path.join(dst, "voices")
    cache_root = str(Path(src).parent)  # e.g. ~/.cache/supertonic3
    for candidate in [
        os.path.join(src, "voices"),
        os.path.join(src, "voice_styles"),
        os.path.join(cache_root, "voices"),
        os.path.join(cache_root, "voice_styles"),
    ]:
        if os.path.exists(candidate):
            shutil.copytree(candidate, voices_dst, dirs_exist_ok=True)
            n_voices = len([f for f in os.listdir(voices_dst) if f.endswith(".json")])
            print(f"  Copied {n_voices} voice styles from {candidate}")
            break

    print(f"\nDone. Model weights in {dst}/")
    print(f"Build the engine: cd engine && make")
    print(f"Run: ./supertonic --model-dir {os.path.abspath(dst)} \"Hello world\"")


if __name__ == "__main__":
    main()
