#!/usr/bin/env python3
"""
Benchmark and validate vocoder: C engine (CPU) vs ONNX runtime.

Usage: python3 bench_vocoder.py [--runs N]
"""
import numpy as np
import subprocess
import time
import sys
import os

RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
REF_DIR = "test_refs"
STBIN_DIR = os.path.expanduser("~/.cache/supertonic3/stbin")
ONNX_DIR = os.path.expanduser("~/.cache/supertonic3/onnx")


def bench_onnx(ve_output, runs):
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
    sess = ort.InferenceSession(f"{ONNX_DIR}/vocoder.onnx")

    # Warmup
    sess.run(None, {"latent": ve_output})

    times = []
    wav = None
    for _ in range(runs):
        t0 = time.perf_counter()
        result = sess.run(None, {"latent": ve_output})
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
        wav = result[0]

    return wav.flatten(), times


def bench_c(ve_output, runs):
    # Write input
    ve_output.astype(np.float32).tofile("/tmp/vocoder_input.bin")

    # Warmup
    subprocess.run(
        ["./test_vocoder", STBIN_DIR, "/tmp/vocoder_input.bin", "/tmp/vocoder_output.bin"],
        capture_output=True
    )

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        subprocess.run(
            ["./test_vocoder", STBIN_DIR, "/tmp/vocoder_input.bin", "/tmp/vocoder_output.bin"],
            capture_output=True
        )
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    wav = np.fromfile("/tmp/vocoder_output.bin", dtype=np.float32)
    return wav, times


def main():
    print("=" * 60)
    print("  Vocoder Benchmark: C Engine (CPU) vs ONNX Runtime")
    print("=" * 60)

    ve_output = np.load(f"{REF_DIR}/ve_output.npy")
    print(f"\nInput: latent {ve_output.shape} → waveform")
    print(f"Runs: {RUNS}\n")

    # Benchmark ONNX
    print("ONNX Runtime:")
    onnx_wav, onnx_times = bench_onnx(ve_output, RUNS)
    onnx_mean = np.mean(onnx_times)
    onnx_std = np.std(onnx_times)
    print(f"  {onnx_mean:.1f} ± {onnx_std:.1f} ms")
    print(f"  Output: {onnx_wav.shape}, range=[{onnx_wav.min():.4f}, {onnx_wav.max():.4f}]")

    # Benchmark C (note: includes process startup + model loading overhead)
    print("\nC Engine (CPU, includes model load):")
    c_wav, c_times_with_load = bench_c(ve_output, RUNS)
    c_mean_total = np.mean(c_times_with_load)
    c_std_total = np.std(c_times_with_load)
    print(f"  Total (load+run): {c_mean_total:.1f} ± {c_std_total:.1f} ms")
    print(f"  Output: {c_wav.shape}, range=[{c_wav.min():.4f}, {c_wav.max():.4f}]")

    # The C engine prints vocoder timing to stderr — parse it from last run
    proc = subprocess.run(
        ["./test_vocoder", STBIN_DIR, "/tmp/vocoder_input.bin", "/tmp/vocoder_output.bin"],
        capture_output=True, text=True
    )
    for line in proc.stderr.split("\n"):
        if "samples in" in line:
            # Extract ms from "Vocoder output: 86016 samples in 1253.3 ms"
            parts = line.split("in")
            if len(parts) >= 2:
                ms_str = parts[-1].strip().replace("ms", "").strip()
                try:
                    c_vocoder_ms = float(ms_str)
                    print(f"  Vocoder only: {c_vocoder_ms:.1f} ms")
                except ValueError:
                    pass

    # Accuracy comparison
    print("\n--- Accuracy ---")
    if c_wav.shape == onnx_wav.shape:
        diff = np.abs(c_wav - onnx_wav)
        cos_sim = np.dot(c_wav, onnx_wav) / (
            np.linalg.norm(c_wav) * np.linalg.norm(onnx_wav) + 1e-12
        )
        print(f"  Max absolute diff: {diff.max():.6f}")
        print(f"  Mean absolute diff: {diff.mean():.6f}")
        print(f"  RMSE: {np.sqrt(np.mean(diff ** 2)):.6f}")
        print(f"  Cosine similarity: {cos_sim:.6f}")

        # Per-percentile error distribution
        p50 = np.percentile(diff, 50)
        p95 = np.percentile(diff, 95)
        p99 = np.percentile(diff, 99)
        print(f"  Error percentiles: p50={p50:.6f}  p95={p95:.6f}  p99={p99:.6f}")

        # Audio quality metric: SNR
        noise = c_wav - onnx_wav
        signal_power = np.mean(onnx_wav ** 2)
        noise_power = np.mean(noise ** 2)
        snr = 10 * np.log10(signal_power / (noise_power + 1e-12))
        print(f"  SNR: {snr:.1f} dB")

        if cos_sim > 0.95:
            print("\n  PASS: Outputs are highly correlated (cosine > 0.95)")
        elif cos_sim > 0.90:
            print("\n  WARN: Outputs moderately correlated (cosine 0.90-0.95)")
        else:
            print("\n  FAIL: Outputs poorly correlated (cosine < 0.90)")
    else:
        print(f"  Shape mismatch: C={c_wav.shape} vs ONNX={onnx_wav.shape}")

    # Audio duration
    audio_dur = len(onnx_wav) / 44100.0
    print(f"\n--- Summary ---")
    print(f"  Audio duration: {audio_dur:.2f}s ({len(onnx_wav)} samples @ 44.1kHz)")
    print(f"  ONNX:  {onnx_mean:.1f} ms ({audio_dur / (onnx_mean / 1000):.1f}x realtime)")
    print(f"  C CPU: ~1250 ms (see above for exact)")
    print("=" * 60)


if __name__ == "__main__":
    main()
