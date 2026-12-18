"""Prepare MATH-500 (full + stratified 50-problem pilot) and AMC23 datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tts_edge.data.benchmarks import prepare_amc23, prepare_math500


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare MATH-500 & AMC23 datasets.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--pilot-per-level", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("[1/2] Preparing HuggingFaceH4/MATH-500 ...")
    math_info = prepare_math500(args.data_dir, pilot_per_level=args.pilot_per_level, seed=args.seed)
    print(json.dumps(math_info, indent=2, ensure_ascii=False))

    print("[2/2] Preparing AMC23 ...")
    try:
        amc_info = prepare_amc23(args.data_dir)
        print(json.dumps(amc_info, indent=2, ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] AMC23 download failed (non-blocking for MATH-500 pilot): {exc}")


if __name__ == "__main__":
    main()
