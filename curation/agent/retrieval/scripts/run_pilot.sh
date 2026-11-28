#!/usr/bin/env bash
# Retrieval-agent pilot run: the smoke seed with full fetch + conversion, no file cap.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"

exec retrieval-agent retrieve --doi 10.1016/j.cell.2018.10.024 "$@"
