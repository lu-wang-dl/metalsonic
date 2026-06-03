#!/usr/bin/env python3
"""
download_weights.py — Fetch Supertonic ONNX weights from HuggingFace.

By default, downloads `Supertone/supertonic-3` into ~/.cache/supertonic3/onnx/,
which is the path convert.py expects as its --src.

Usage:
    python3 download_weights.py                       # download to default cache
    python3 download_weights.py --dst ./onnx          # download to ./onnx
    python3 download_weights.py --convert             # also run convert.py
    python3 download_weights.py --repo-id ORG/REPO    # use a different HF repo

Requirements:
    pip install huggingface_hub
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_REPO = "Supertone/supertonic-3"
DEFAULT_DST = "~/.cache/supertonic3/onnx"

EXPECTED_FILES = [
    "duration_predictor.onnx",
    "text_encoder.onnx",
    "vector_estimator.onnx",
    "vocoder.onnx",
    "unicode_indexer.json",
    "tts.json",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download Supertonic ONNX weights from HuggingFace.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO,
                        help=f"HuggingFace repo ID (default: {DEFAULT_REPO})")
    parser.add_argument("--dst", default=DEFAULT_DST,
                        help=f"Destination directory (default: {DEFAULT_DST})")
    parser.add_argument("--revision", default=None,
                        help="Optional revision/branch/tag")
    parser.add_argument("--token", default=None,
                        help="HuggingFace token (or set HF_TOKEN env var)")
    parser.add_argument("--convert", action="store_true",
                        help="Also run convert.py after download, output to ./weights")
    parser.add_argument("--weights-dst", default="weights",
                        help="If --convert is set, where to write .stbin files (default: weights)")
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("error: huggingface_hub not installed.", file=sys.stderr)
        print("  pip install huggingface_hub", file=sys.stderr)
        return 1

    dst = os.path.expanduser(args.dst)
    os.makedirs(dst, exist_ok=True)

    token = args.token or os.environ.get("HF_TOKEN")

    print(f"Downloading {args.repo_id}", end="")
    if args.revision:
        print(f" @ {args.revision}", end="")
    print(f"  →  {dst}")

    local_dir = snapshot_download(
        repo_id=args.repo_id,
        revision=args.revision,
        local_dir=dst,
        token=token,
    )

    print(f"\nDownloaded to {local_dir}")

    # Report what we got.
    found = []
    missing = []
    for name in EXPECTED_FILES:
        if (Path(local_dir) / name).exists():
            found.append(name)
        else:
            # Some repos nest under onnx/ or model/; surface that for the user.
            matches = list(Path(local_dir).rglob(name))
            if matches:
                found.append(f"{name} (at {matches[0].relative_to(local_dir)})")
            else:
                missing.append(name)

    print(f"\nFound {len(found)}/{len(EXPECTED_FILES)} expected files:")
    for name in found:
        print(f"  ✓ {name}")
    for name in missing:
        print(f"  ✗ {name}  (not found)")

    if missing:
        print(f"\nwarning: some expected files are missing from {args.repo_id}.")
        print("If the repo nests them under a subdirectory, point --src at that subdir when running convert.py.")

    if args.convert:
        convert_script = Path(__file__).parent / "convert.py"
        if not convert_script.exists():
            print(f"\nerror: {convert_script} not found", file=sys.stderr)
            return 2
        print(f"\nRunning convert.py --src {local_dir} --dst {args.weights_dst}\n")
        rc = subprocess.call([sys.executable, str(convert_script),
                              "--src", local_dir, "--dst", args.weights_dst])
        return rc

    print(f"\nNext step:")
    print(f"  python3 convert.py --src {local_dir} --dst weights")
    return 0


if __name__ == "__main__":
    sys.exit(main())
