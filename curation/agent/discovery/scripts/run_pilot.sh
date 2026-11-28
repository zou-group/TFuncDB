#!/usr/bin/env bash
# Pilot run: a small but non-trivial slice, for evaluating recall and query yield before
# committing to a full discovery sweep.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"

exec discovery-agent run --pilot --sources pubmed,europe_pmc "$@"
