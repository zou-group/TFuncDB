# Source this before running the curator from a source checkout:
#
#     source agent/curator/env.sh
#
# It activates the virtual environment made by ../../setup.sh, puts this package on
# PYTHONPATH, loads your API key, and changes into agent/curator/ (the sbatch scripts
# and the paths in the README are relative to it).
#
# Overrides (all optional):
#   CURATOR_VENV       virtual environment to use      (default: <repo>/.venv)
#   CURATOR_KEYS_FILE  shell file exporting API keys    (default: ~/.immune_screen_keys.sh)
#   env.local.sh       site-specific setup sourced first, e.g. `module load` lines on an
#                      HPC cluster. Copy env.local.sh.example to start one; it is gitignored.

_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_repo="$(cd "$_here/../.." && pwd)"

[ -f "$_here/env.local.sh" ] && source "$_here/env.local.sh"

# No `source .../bin/activate`: `VIRTUAL_ENV` + `PATH` is all activation does that
# matters here, and doing it by hand means a missing venv fails loudly instead of
# leaving a stale interpreter on `PATH`.
export VIRTUAL_ENV="${CURATOR_VENV:-$_repo/.venv}"
if [ ! -x "$VIRTUAL_ENV/bin/python" ]; then
  echo "curator env: no virtual environment at $VIRTUAL_ENV — run ./setup.sh from the repo root first" >&2
  return 1 2>/dev/null || exit 1
fi
export PATH="$VIRTUAL_ENV/bin:$PATH"
unset PYTHONHOME

cd "$_here"
export PYTHONPATH="$_here${PYTHONPATH:+:$PYTHONPATH}"

_keys="${CURATOR_KEYS_FILE:-$HOME/.immune_screen_keys.sh}"
[ -f "$_keys" ] && source "$_keys"
echo "curator env ready: $(python --version 2>&1) | venv=$VIRTUAL_ENV | cwd=$PWD | OPENAI_API_KEY=$([ -n "${OPENAI_API_KEY:-}" ] && echo set || echo MISSING) | ANTHROPIC_API_KEY=$([ -n "${ANTHROPIC_API_KEY:-}" ] && echo set || echo MISSING)"
unset _here _repo _keys
