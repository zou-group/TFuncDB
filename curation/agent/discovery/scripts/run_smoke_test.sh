#!/usr/bin/env bash
# Tiny end-to-end smoke run: a handful of queries and records per source.
# Validates the full pipeline (plan -> search -> normalize -> dedup -> score -> artifacts).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"

exec discovery-agent run --smoke --sources pubmed,europe_pmc "$@"
