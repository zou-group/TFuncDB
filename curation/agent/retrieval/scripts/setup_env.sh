#!/usr/bin/env bash
# Set up the retrieval-agent environment for an interactive session. SOURCE it, don't run it:
#
#     source scripts/setup_env.sh
#
# Uses the repository virtual environment made by `./setup.sh --all` (override with
# CURATOR_VENV), the same site file as the curator (agent/curator/env.local.sh, e.g.
# `module load` lines), and the same key file (~/.immune_screen_keys.sh, override with
# CURATOR_KEYS_FILE). Heavy/network runs belong in a batch or interactive job, not on a
# shared login node.

_AGENT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_REPO="$(cd "$_AGENT_ROOT/../.." && pwd)"

[ -f "$_REPO/agent/curator/env.local.sh" ] && source "$_REPO/agent/curator/env.local.sh"

# Docling downloads layout/table models on first use; keep caches off a small $HOME if
# a scratch filesystem exists.
_CACHE="${SCRATCH:-$HOME}/.cache"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$_CACHE/pip}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$_CACHE}"
export HF_HOME="${HF_HOME:-$_CACHE/huggingface}"

_keys="${CURATOR_KEYS_FILE:-$HOME/.immune_screen_keys.sh}"
[ -f "$_keys" ] && source "$_keys"

VENV="${CURATOR_VENV:-$_REPO/.venv}"
if [ ! -x "$VENV/bin/retrieval-agent" ]; then
    echo "[setup_env] no retrieval-agent in $VENV — run ./setup.sh --all from the repo root" >&2
    return 1 2>/dev/null || exit 1
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# cd to the agent root so relative outputs/ paths work.
cd "$_AGENT_ROOT" || return 1

[ -n "${RETRIEVAL_AGENT_EMAIL:-}" ] || \
    echo "[setup_env] note: set RETRIEVAL_AGENT_EMAIL (a contact address Unpaywall/OpenAlex ask for)" >&2
if python -c "import docling_core.types.legacy_doc, anthropic" 2>/dev/null; then
    echo "[setup_env] OK  python=$(python --version 2>&1)  cwd=$_AGENT_ROOT"
    echo "[setup_env] run e.g.: retrieval-agent retrieve --doi 10.1126/scitranslmed.abm1463"
else
    echo "[setup_env] WARNING: docling_core/anthropic import failed — check the install" >&2
fi
