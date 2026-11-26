#!/usr/bin/env python3
"""Download the SenseVoice (int8) speech model and Silero VAD used by --dictation.

Both files come from fixed sherpa-onnx release assets. The archive is unpacked
into a temporary directory first, so an interrupted run never leaves a
half-installed model behind.
"""
import argparse
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from urllib.request import urlopen

BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
SENSEVOICE = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
# The 2024-07-17 release emits punctuation and inverse text normalization;
# the 2025-09-09 release does not (checked on this project's Chinese samples).
VAD = "silero_vad.onnx"
# Files the app needs from the archive (the archive also ships test wavs).
NEEDED = ("model.int8.onnx", "tokens.txt")
# Kept next to the weights when present: the model's own license terms.
KEEP = NEEDED + ("LICENSE",)


def _download(url, target):
    with urlopen(url, timeout=60) as response, open(target, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "models" / "speech")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    try:
        if all((out / name).is_file() for name in NEEDED):
            print(f"SenseVoice model is already present: {out}")
        else:
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                archive = Path(tmp) / f"{SENSEVOICE}.tar.bz2"
                print(f"Downloading {SENSEVOICE} ...")
                _download(BASE + archive.name, archive)
                with tarfile.open(archive, "r:bz2") as tar:
                    members = [m for m in tar.getmembers()
                               if m.isfile() and Path(m.name).name in KEEP]
                    for member in members:
                        member.name = Path(member.name).name  # flatten; no path traversal
                    tar.extractall(tmp, members=members, filter="data")
                for name in NEEDED:
                    if not (Path(tmp) / name).is_file():
                        raise RuntimeError(f"archive is missing {name}")
                for name in KEEP:
                    if (Path(tmp) / name).is_file():
                        shutil.move(str(Path(tmp) / name), out / name)
            print(f"Installed SenseVoice: {out}")
        if (out / VAD).is_file():
            print(f"Silero VAD is already present: {out / VAD}")
        else:
            temporary = out / (VAD + ".download")
            print("Downloading Silero VAD ...")
            _download(BASE + VAD, temporary)
            temporary.replace(out / VAD)
            print(f"Installed Silero VAD: {out / VAD}")
        return 0
    except Exception as exc:
        print(f"\nDownload failed: {exc}\nRelease page: {BASE}\n"
              f"Manually place {', '.join(NEEDED)} and {VAD} in {out}.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
