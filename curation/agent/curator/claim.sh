#!/usr/bin/env bash
# claim <key> -> 0 if this runner may curate it, 1 if it is done or someone else has it.
#
# Used by curate_array.sbatch so that resubmitting an array, or running two arrays over
# the same corpus, never re-runs and clobbers a study that is finished or in flight.
# OUT_ROOT is the directory the runs are written under (default runs/corpus_out).
key="$1"; root="${OUT_ROOT:-runs/corpus_out}"
out="$root/$key"; lock="$root/$key.lock"
if [ -f "$out/run.json" ] && python -c "
import json,sys; d=json.load(open('$out/run.json'))
sys.exit(0 if d.get('stop')=='finished' and (d.get('database') or {}).get('status')=='ok' else 1)" 2>/dev/null; then
  echo "done"; exit 1
fi
# O_EXCL create is the claim; a lock older than 6h is treated as abandoned
if [ -f "$lock" ]; then
  age=$(( $(date +%s) - $(stat -c %Y "$lock" 2>/dev/null || echo 0) ))
  [ "$age" -lt 21600 ] && { echo "held by $(cat "$lock" 2>/dev/null)"; exit 1; }
  rm -f "$lock"
fi
if ( set -o noclobber; echo "$(hostname):$$ $(date -Is)" > "$lock" ) 2>/dev/null; then
  exit 0
fi
echo "race lost"; exit 1
