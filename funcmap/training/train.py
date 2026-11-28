"""Train FuncMap from start to finish: H, then the E expert, then the weights folder that `funcmap predict` reads.

    export FUNCMAP_ASSETS=/path/to/assets          # the database to train on (the released one, or one you extended)
    python training/train.py --out runs/

The four stages run one after another. Each writes into the output folder, and a stage whose result is already
there is skipped, so an interrupted run continues when the same command is given again.

    1. select   H is trained with some studies held back, to choose its settings and how long to train
    2. refit    H is trained again on every study with those settings                      -> runs/refit/all_studies.pt
    3. expert   the enriched-hit expert is trained from that H                    -> runs/expert/all_studies_expert.pt
    4. export   both are written as the weights folder                                          -> runs/weights/

`--quick` runs the same stages with short schedules (about 25 minutes on an 80 GB GPU). It checks that everything
works on your machine; it does not produce the released model.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUICK_H = ["--stage1-steps", "60", "--stage2-steps", "150", "--eval-every", "50", "--min-steps", "50", "--warmup", "20", "--top", "2"]
QUICK_EXPERT = ["--steps", "40"]


def run_stage(number: int, name: str, what: str, result: Path, command: list[str]) -> None:
    if result.exists():
        print(f"[{number}/4 {name}] already done ({result}); skipped", flush=True)
        return
    print(f"\n[{number}/4 {name}] {what}\n    {' '.join(command)}", flush=True)
    start = time.time()
    code = subprocess.call(command)
    if code != 0 or not result.exists():
        raise SystemExit(f"[{number}/4 {name}] failed (exit code {code}). Fix the cause and run the same command again: "
                         f"finished stages are kept.")
    print(f"[{number}/4 {name}] done in {(time.time() - start) / 60:.1f} min -> {result}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--assets", help="assets folder holding the database (default: $FUNCMAP_ASSETS)")
    ap.add_argument("--quick", action="store_true", help="short schedules, to test an installation (not the released recipe)")
    ap.add_argument("--top", type=int, default=6,
                    help="configurations of the 16-point search that get the long run in stage 1 (default 6, as for "
                         "the released weights)")
    a = ap.parse_args()
    if a.assets:
        os.environ["FUNCMAP_ASSETS"] = str(Path(a.assets).resolve())
    if not os.environ.get("FUNCMAP_ASSETS"):
        raise SystemExit("set FUNCMAP_ASSETS (or give --assets) to the assets folder that holds the database")
    assets = Path(os.environ["FUNCMAP_ASSETS"])
    if not (assets / "corpus/obs.csv").exists():
        raise SystemExit(f"{assets} has no database (corpus/obs.csv); see the main README for how to get the assets")
    out = Path(a.out)
    py = sys.executable
    h_select, h_refit = out / "select/all_studies.done.json", out / "refit/all_studies.pt"
    expert = out / "expert/all_studies_expert.pt"
    print(f"database: {assets}\noutput:   {out.resolve()}\nschedule: {'quick test' if a.quick else 'released recipe'}", flush=True)
    start = time.time()
    run_stage(1, "select", "choosing H's settings and training length on held-back studies", h_select,
              [py, str(HERE / "train_h.py"), "--out", str(out)] + (QUICK_H if a.quick else ["--top", str(a.top)]))
    run_stage(2, "refit", "training H on every study with the chosen settings", h_refit,
              [py, str(HERE / "train_h.py"), "--out", str(out), "--refit-from", str(h_select)])
    run_stage(3, "expert", "training the enriched-hit expert from H", expert,
              [py, str(HERE / "train_expert.py"), "--h-checkpoint", str(h_refit), "--out", str(out / "expert")]
              + (QUICK_EXPERT if a.quick else []))
    run_stage(4, "export", "writing the weights folder", out / "weights/config.json",
              [py, str(HERE / "export_weights.py"), "--h", str(h_refit), "--expert", str(expert), "--out", str(out / "weights")])
    print(f"\nfinished in {(time.time() - start) / 60:.1f} min. Predict with the new weights:\n"
          f"    funcmap predict --assets {assets} --weights {out / 'weights'} --screen screen.yaml --measured measured.csv --out results/",
          flush=True)


if __name__ == "__main__":
    main()
