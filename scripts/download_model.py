#!/usr/bin/env python3
"""Download the versioned Google model, then atomically install it."""
import argparse
from pathlib import Path
import sys
from urllib.request import urlopen

URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task")
    args = parser.parse_args()
    if args.output.exists():
        print(f"Model is already present: {args.output}")
        return 0
    try:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(".download")
        temporary.write_bytes(data)
        temporary.replace(args.output)
        print(f"Installed model: {args.output} ({len(data):,} bytes)")
        return 0
    except Exception as exc:
        print(f"Download failed: {exc}\nOfficial URL: {URL}\n"
              "See docs/GUIDE_zh.md for manual download.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
