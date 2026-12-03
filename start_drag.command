#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec ./start_practice.command --task drag "$@"
