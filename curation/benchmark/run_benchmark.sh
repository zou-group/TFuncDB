#!/usr/bin/env bash
# Curate benchmark studies with the curator agent, score each against the reference, and print
# the result beside the published one.
#
#   bash benchmark/run_benchmark.sh                    # the 10 studies of the published comparison
#   bash benchmark/run_benchmark.sh carnevale roth     # a subset
#   bash benchmark/run_benchmark.sh all                # the 10 plus goodman
#
# Settings (environment variables, all optional):
#   PRESET       paper (default)  the configuration of the published comparison ("Curator v16"):
#                                 OpenAI backend, gpt-5.5 for the orchestrator, the metadata
#                                 sub-agents and gene resolution (low effort), the frozen
#                                 orchestrator brief prompts/brief_v16.md, pooled-screen scope
#                                 (the scope of the reference), full audit log.
#                                 Needs OPENAI_API_KEY.
#                claude           the same brief and flags on the Anthropic backend: claude-opus-4-8
#                                 orchestrator, claude-sonnet-5-5 sub-agents. Needs
#                                 ANTHROPIC_API_KEY. Not the configuration that was benchmarked.
#   BENCH_STUDIES  where the study folders are (default benchmark/studies). Two studies ship in
#                  the repository; see benchmark/README.md for the other nine.
#   JOBS         studies curated at the same time (default 4)
#   RUN_TAG      name of this batch of runs (default: the preset name)
#   EXTRA_ARGS   further flags appended to `curator run`
#   JUDGE=0      skip the LLM judge. Free-text fields are then not graded and the pooled F1 is not
#                comparable with the published one. The judge (claude-sonnet-5-5, as published)
#                needs ANTHROPIC_API_KEY.
#   SCORE_ONLY=1 re-score existing runs without calling the agent
#   FORCE=1      re-curate a study even if it already has a finished run
#
# Runs go to benchmark/runs/<RUN_TAG>/<study>/, scores to benchmark/runs/<RUN_TAG>/scores/<study>/.
# A study costs about $1-7 with the paper preset and takes 5-40 minutes. On a cluster, run this
# inside a batch or interactive job.
set -u

bench="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$bench/../agent/curator/env.sh" >/dev/null || exit 1   # activates the venv, cd's into agent/curator
on() { case "${1:-}" in ""|0|no|false|off) return 1 ;; *) return 0 ;; esac; }

preset="${PRESET:-paper}"
case "$preset" in
  paper)  args=(--backend openai --v3 --metadata-model gpt-5.5 --brief prompts/brief_v16.md --scope pooled --audit)
          export CURATOR_RESOLVE_MODEL="${CURATOR_RESOLVE_MODEL:-gpt-5.5}"
          export CURATOR_RESOLVE_EFFORT="${CURATOR_RESOLVE_EFFORT:-low}"
          need=OPENAI_API_KEY ;;
  claude) args=(--backend anthropic --v3 --metadata-model claude-sonnet-5-5 --brief prompts/brief_v16.md --scope pooled --audit)
          export CURATOR_RESOLVE_MODEL="${CURATOR_RESOLVE_MODEL:-claude-sonnet-5-5}"
          export CURATOR_RESOLVE_EFFORT="${CURATOR_RESOLVE_EFFORT:-low}"
          need=ANTHROPIC_API_KEY ;;
  *)      echo "unknown PRESET=$preset (paper | claude)"; exit 2 ;;
esac
# shellcheck disable=SC2206
args+=(${EXTRA_ARGS:-})

studies_dir="${BENCH_STUDIES:-$bench/studies}"
published=(belk blaeschke carnevale freimer garcia henriksson legut roth schmidt shifrut)
if [ $# -eq 0 ]; then studies=("${published[@]}")
elif [ "$1" = all ]; then studies=("${published[@]}" goodman)
else studies=("$@"); fi

run_tag="${RUN_TAG:-$preset}"
root="$bench/runs/$run_tag"
mkdir -p "$root/scores"
judge=1; on "${JUDGE-1}" || judge=0

if ! on "${SCORE_ONLY:-}" && [ -z "${!need:-}" ]; then
  echo "error: PRESET=$preset needs $need (see secrets.example.sh)"; exit 1
fi
if [ "$judge" = 1 ] && [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  echo "error: the judge needs ANTHROPIC_API_KEY; set it, or run with JUDGE=0"; exit 1
fi

curate_one() {
  local s="$1" sd="$studies_dir/$1" out="$root/$1"
  if [ ! -f "$sd/manuscript.md" ] || [ ! -d "$sd/sources" ] || [ -z "$(ls -A "$sd/sources" 2>/dev/null)" ]; then
    echo "    [$s] inputs missing in $sd (manuscript.md and sources/); see benchmark/README.md"; return 1
  fi
  if [ -f "$out/run.json" ] && ! on "${FORCE:-}"; then
    echo "    [$s] already curated (FORCE=1 to redo)"; return 0
  fi
  mkdir -p "$out"
  local t0; t0=$(date +%s)
  curator run --sources "$sd/sources" --manuscript "$sd/manuscript.md" --out "$out" --quiet \
    ${args[@]+"${args[@]}"} > "$out/stdout.json" 2> "$out/stderr.log"
  local rc=$?
  printf '{"study":"%s","preset":"%s","exit_code":%d,"wall_s":%d}\n' "$s" "$preset" "$rc" "$(( $(date +%s) - t0 ))" > "$out/wall.json"
  [ $rc -eq 0 ] && echo "    [$s] curated in $(( $(date +%s) - t0 )) s" \
               || echo "    [$s] curator exited $rc; see $out/stderr.log"
}

if ! on "${SCORE_ONLY:-}"; then
  echo "==> curating ${#studies[@]} studies (PRESET=$preset, ${JOBS:-4} at a time) -> $root"
  # Batches of JOBS, each waited for as a whole (portable to bash < 4.3, which has no `wait -n`).
  running=0
  for s in "${studies[@]}"; do
    curate_one "$s" &
    running=$((running + 1))
    if [ "$running" -ge "${JOBS:-4}" ]; then wait; running=0; fi
  done
  wait
fi

echo "==> scoring (scorer v4$([ "$judge" = 1 ] && echo ', judge claude-sonnet-5-5'))"
batch="$root/scores/batch.tsv"; : > "$batch"
for s in "${studies[@]}"; do
  [ -f "$root/$s/curated.json" ] || { echo "    [$s] no curated.json; not scored"; continue; }
  printf '%s\t%s\t%s\n' "$root/$s" "$s" "$root/scores/$s" >> "$batch"
done
if [ -s "$batch" ]; then
  judge_args=(); [ "$judge" = 1 ] && judge_args=(--judge --judge-models claude-sonnet-5-5)
  python "$bench/scoring/score_run.py" --batch "$batch" --workers "${JOBS:-4}" --scorer v4 \
    --config "$bench/config.yaml" ${judge_args[@]+"${judge_args[@]}"} \
    > "$root/scores/score.log" 2> "$root/scores/score.err" \
    || echo "    scoring failed; see $root/scores/score.err"
  grep -h '"error"' "$root/scores/score.log" | cut -c1-300
fi

echo
python "$bench/compare.py" --run-tag "$run_tag" --out "$root/comparison.md" | sed -n '/^## Your run/,$p'
echo "full tables: $root/comparison.md"
