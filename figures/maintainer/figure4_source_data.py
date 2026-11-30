"""Write figures/source_data/figure4/ from the benchmark tables (../funcmap/benchmark/results/summary/).

Keeps the rows of Figure 4's family (figure == "overall": Spearman rho and pooled hit AUROC). No cluster paths.

    python figures/maintainer/figure4_source_data.py

  summary.csv   bar values: mean and s.d. over the five runs, per task, setting, metric and method
  runs.csv      the study-equal mean of each run (the five values behind each bar)
  paired.csv    FuncMap minus each method: paired difference over studies, bootstrap interval, BH q (the stars)
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
SRC = HERE.parent / "funcmap" / "benchmark" / "results" / "summary"
OUT = HERE / "source_data" / "figure4"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("summary", "runs", "paired"):
        t = pd.read_csv(SRC / f"{name}.csv", keep_default_na=False, na_values=[""])
        t[t.figure.eq("overall")].to_csv(OUT / f"{name}.csv", index=False)
        print("wrote", OUT / f"{name}.csv")


if __name__ == "__main__":
    main()
