#!/usr/bin/env bash
# One-command environment setup.
#
#   ./setup.sh            the curator agent only (light: ~10 pure-Python/wheel packages)
#   ./setup.sh --all      + the discovery and retrieval packages
#                           (retrieval pulls in Docling, which brings PyTorch: several GB)
#
# Environment variables (optional):
#   PYTHON        interpreter to build the venv from    (default: python3; needs >= 3.10)
#   CURATOR_VENV  where to put the virtual environment   (default: ./.venv)
#
# Re-running is safe: an existing venv is reused and missing packages are added.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
venv="${CURATOR_VENV:-$repo/.venv}"
py="${PYTHON:-python3}"
all=0
case "${1:-}" in
  --all) all=1 ;;
  "") ;;
  -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
  *) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
esac

# Site-specific setup (e.g. `module load` on an HPC cluster) — see agent/curator/env.local.sh.example
[ -f "$repo/agent/curator/env.local.sh" ] && source "$repo/agent/curator/env.local.sh"

command -v "$py" >/dev/null || { echo "error: '$py' not found. Set PYTHON=/path/to/python3.10+" >&2; exit 1; }
"$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || {
  echo "error: $("$py" --version 2>&1) is too old; Python >= 3.10 is required (3.12 is what the results used)." >&2
  echo "       Set PYTHON=/path/to/python3.12 and re-run." >&2
  exit 1; }

if [ ! -x "$venv/bin/python" ]; then
  echo "==> creating virtual environment at $venv ($("$py" --version 2>&1))"
  "$py" -m venv "$venv"
fi
pip=("$venv/bin/python" -m pip)
"${pip[@]}" install --quiet --upgrade pip

# Wheels first: pip then picks the newest release that ships a prebuilt wheel for this
# platform instead of compiling a newer one. On older Linux (glibc < 2.28, e.g. CentOS 7
# clusters) the newest numpy, pandas and PyMuPDF have no wheel and their source builds
# fail. Only if no wheel-only solution exists are source builds allowed.
install() {
  "${pip[@]}" install --quiet --only-binary=:all: "$@" 2>/dev/null && return 0
  echo "    (no wheel-only solution; retrying with source builds allowed)"
  "${pip[@]}" install --quiet --prefer-binary "$@"
}

echo "==> installing the curator agent"
install -e "$repo/agent/curator[dev]"

if [ "$all" = 1 ]; then
  for pkg in discovery retrieval; do
    echo "==> installing agent/$pkg"
    install -e "$repo/agent/$pkg[dev]"
  done
fi

echo "==> checking the install (offline tests, no API calls)"
if ! ( cd "$repo/agent/curator" && "$venv/bin/python" -m pytest tests -q -p no:cacheprovider > "$venv/setup_tests.log" 2>&1 ); then
  tail -n 30 "$venv/setup_tests.log"
  echo "error: the curator's tests failed; full output in $venv/setup_tests.log" >&2
  exit 1
fi
tail -n 1 "$venv/setup_tests.log"

keys="$HOME/.immune_screen_keys.sh"
cat <<EOF

Done. Next:

  1. Put your API keys where env.sh will find them (once):
       cp $repo/secrets.example.sh $keys && chmod 600 $keys
       \$EDITOR $keys
  2. In every new shell:
       source $repo/agent/curator/env.sh
  3. Curate a study:
       curator run --sources <dir of supplementary tables> --manuscript <paper.pdf|.md> --out runs/my_study

See README.md for a worked example and for the benchmark.
EOF
