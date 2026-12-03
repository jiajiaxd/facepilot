#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v pdm >/dev/null 2>&1; then
    echo "Please install PDM first (for example: brew install pdm), then run this script again."
    exit 1
fi
FACEPILOT_PYTHON=""
for candidate in python3.12 python3.11; do
    if command -v "$candidate" >/dev/null 2>&1; then
        FACEPILOT_PYTHON="$(command -v "$candidate")"
        break
    fi
done
if [ -z "$FACEPILOT_PYTHON" ]; then
    echo "Please install Python 3.11 or 3.12 first, then run this script again."
    exit 1
fi
pdm use -f "$FACEPILOT_PYTHON"
pdm install
pdm run model
pdm run speech-model
echo "Ready. Run: ./start_practice.command or ./start_control.command"
echo "See README_zh.md for macOS permissions."
