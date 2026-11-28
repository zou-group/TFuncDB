"""Figure 3 -- FuncMap architecture (schematic).

Not redrawn from data: Figure 3 is an illustration with no plotted numbers. This script
copies the published artwork (assets/figure3.png, assets/figure3.pdf) into the output
folder so that `make_all.py` produces a complete set.

Run:  python figures/figure3.py [--out DIR]      (default DIR = figures/out)
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(out_dir: Path | str = HERE / "out") -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        shutil.copyfile(HERE / "assets" / f"figure3.{ext}", out_dir / f"Figure3.{ext}")
    print(f"Figure 3 (artwork copied) -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(HERE / "out"))
    main(ap.parse_args().out)
