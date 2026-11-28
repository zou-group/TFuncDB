"""Redraw every main figure into figures/out/ (or --out DIR).

Each figure script runs in its own Python process, so styles and module names never
leak between figures. All inputs are files inside this repository.

Run:  python figures/make_all.py [--out DIR] [--only 1 4 6]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGURES = [1, 2, 3, 4, 5, 6]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--only", nargs="*", type=int, default=FIGURES)
    args = ap.parse_args()
    failed = []
    for n in args.only:
        print(f"== Figure {n}", flush=True)
        r = subprocess.run([sys.executable, str(HERE / f"figure{n}.py"), "--out", args.out])
        if r.returncode != 0:
            failed.append(n)
    if failed:
        sys.exit(f"failed: figure(s) {failed}")
    print(f"all figures written to {args.out}")
