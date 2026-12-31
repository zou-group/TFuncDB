#!/usr/bin/env bash
# Retrieval-agent smoke test target.
# This mirrors the discovery-agent smoke-run style, but is intentionally a stub
# until the retrieval-agent CLI exists.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"

exec retrieval-agent retrieve --smoke --doi 10.1016/j.cell.2018.10.024 "$@"
