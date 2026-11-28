#!/bin/bash
#SBATCH --job-name=curate
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --output=runs/slurm/%A_%a.out
#SBATCH --error=runs/slurm/%A_%a.out
#
# Curate many staged studies on a Slurm cluster, one array task per study.
#
#   cd agent/curator && mkdir -p runs/slurm
#   N=$(ls -d runs/corpus/*/ | wc -l)
#   sbatch -p <partition> --array=0-$((N-1))%4 curate_array.sbatch
#
# CORPUS holds one directory per study, as written by stage_corpus.py (the supplementary
# tables plus MANUSCRIPT.<ext>). Task i curates the i-th directory in sorted order, or the
# i-th key of the JSON list in QUEUE if that is set. Results go to OUT_ROOT/<study>.
#
# A job array rather than a driver script with background jobs, because the unit that
# fails is one study: an array task that dies takes nothing else with it, Slurm records
# its exit code, and `--array=<id>` reruns exactly that one. A study already finished
# (or being run by another task) is skipped — see claim.sh — so resubmitting is safe.
#
# CURATOR_ARGS adds flags to every `curator run`, e.g. the Anthropic backend:
#   CURATOR_ARGS="--backend anthropic" sbatch ...
# or the cheaper v3 flow on Claude:
#   CURATOR_ARGS="--backend anthropic --v3" sbatch ...
# (and export CURATOR_RESOLVE_MODEL=claude-sonnet-5-5 CURATOR_RESOLVE_EFFORT=low).
# Without it every study is curated with the defaults: the OpenAI backend, gpt-5.5
# (see README.md, Configurations).
#
# Concurrency is `%4` STUDIES, each with CURATOR_CONCURRENCY (default 6) sub-agent
# threads, so the API sees at most 4 x 6 requests in flight. Raising `%4` raises the
# token rate proportionally.

set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source env.sh >/dev/null || { echo "env.sh failed — run ./setup.sh from the repo root"; exit 3; }

export CORPUS=${CORPUS:-runs/corpus}
export OUT_ROOT=${OUT_ROOT:-runs/corpus_out}
KEY=$(python - <<'PY'
import json, os
from pathlib import Path
q = os.environ.get("QUEUE")
keys = (json.loads(Path(q).read_text()) if q
        else sorted(p.name for p in Path(os.environ["CORPUS"]).iterdir() if p.is_dir()))
print(keys[int(os.environ["SLURM_ARRAY_TASK_ID"])])
PY
)
OUT=$OUT_ROOT/$KEY
mkdir -p "$OUT_ROOT"

if ! ./claim.sh "$KEY"; then
  echo "[$KEY] skipped (already curated, or claimed by another task)"
  exit 0
fi
trap 'rm -f "$OUT_ROOT/$KEY.lock"' EXIT

# The key the chosen backend needs: OpenAI unless CURATOR_ARGS selects the Anthropic backend.
case " ${CURATOR_ARGS:-} " in
  *"--backend anthropic"*|*"--backend=anthropic"*) _need=ANTHROPIC_API_KEY ;;
  *) _need=OPENAI_API_KEY ;;
esac
[ -n "${!_need:-}" ] || { echo "$_need not set in the job"; exit 3; }

# Absolute interpreter, and no `srun`: a single-task array element does not need a step,
# and `srun python` can resolve `python` on the compute node before the venv PATH applies.
echo "[$KEY] start $(date -Is) on $(hostname)"
"$VIRTUAL_ENV/bin/python" -u -m curator.cli run \
  --sources "$CORPUS/$KEY" \
  --manuscript "$(ls "$CORPUS/$KEY"/MANUSCRIPT.* | head -1)" \
  --out "$OUT" ${CURATOR_ARGS:-}
rc=$?
echo "[$KEY] exit=$rc $(date -Is)"
exit $rc
