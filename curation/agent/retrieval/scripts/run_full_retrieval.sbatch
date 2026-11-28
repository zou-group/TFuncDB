#!/usr/bin/env bash
# Full end-to-end retrieval for one study, run as a Slurm job (heavy: Docling install +
# model download + CPU PDF conversion + a ~330 MB GEO archive). Submit with:
#   mkdir -p outputs/logs && sbatch -p <partition> scripts/run_full_retrieval.sbatch <DOI>
#SBATCH -J retrieval_e2e
#SBATCH -t 00:50:00
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -o outputs/logs/job_%j.out
#SBATCH -e outputs/logs/job_%j.err
set -uo pipefail

# Submit from agent/retrieval/ (Slurm runs a spooled copy of this file, so $0 is not here).
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
# Same environment as an interactive session: repo venv, site file, key file, caches.
source scripts/setup_env.sh || exit 3
VENV="$VIRTUAL_ENV"
: "${RETRIEVAL_AGENT_EMAIL:?set RETRIEVAL_AGENT_EMAIL (your contact address) before submitting}"

# DOI to retrieve (override by passing it as the first arg to sbatch).
DOI="${1:-10.1016/j.cell.2018.10.024}"
echo "[job] target DOI: $DOI"

echo "[job] node=$(hostname)  python=$("$VENV/bin/python" --version 2>&1)"
"$VENV/bin/python" -c "import docling_core.types.legacy_doc; print('[job] docling-core legacy_doc import OK')"
echo "[job] docling version: $("$VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("docling"))') / docling-core $("$VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("docling-core"))')"

echo "[job] running full retrieval (resolve -> enumerate -> fetch -> checksum -> unpack -> Docling)..."
# Reuses the already-downloaded raw files (fetch idempotency); converts fetched PDFs.
"$VENV/bin/retrieval-agent" retrieve --doi "$DOI"

echo "[job] ===== DELIVERABLES ====="
echo "[job] structured_text (Docling MD + JSON):"
ls -lhR outputs/structured_text 2>/dev/null || true
echo "[job] inventory + reports + manifests:"
ls -lh outputs/inventory outputs/reports 2>/dev/null || true
ls -lhR outputs/artifacts 2>/dev/null | head -20 || true
echo "[job] raw downloads:"
du -sh outputs/raw/* 2>/dev/null || true
echo "[job] DONE"
