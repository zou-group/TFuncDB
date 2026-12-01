"""MAINTAINER-ONLY. Not needed to redraw the figures.

Regenerates figures/source_data/ from files in this repository: the released database
(downloaded into t_cell_db/, see maintainer/figure1_source_data.py), the benchmark strata in
../funcmap/benchmark/results/strata/ and the Figure 6 pipeline outputs in maintainer/inputs/.
Reviewers and users do not need this: the shipped source_data/ files and
../funcmap/benchmark/results/ are the inputs of record. Figures 2, 3 and 4 have no source_data/ files (Figure 2 reads
../curation/benchmark/published/, Figure 4 reads ../funcmap/benchmark/results/, Figure 3 is
artwork).

Run:  python figures/make_source_data.py      (needs duckdb for Figure 1)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ["figure1_source_data.py", "figure5_source_data.py", "figure6_source_data.py"]

if __name__ == "__main__":
    failed = [s for s in SCRIPTS
              if subprocess.run([sys.executable, str(HERE / "maintainer" / s)]).returncode != 0]
    if failed:
        sys.exit(f"failed: {failed}")
