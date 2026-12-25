"""Write figures/source_data/figure2/ from ../curation/benchmark/published/figure2_per_study.json.

Uses the statistics code that produced the published tables (../curation/benchmark/compare.py, via
figure2.benchmark_statistics), so the files hold exactly the plotted values. No cluster paths.

    python figures/maintainer/figure2_source_data.py

  per_study.csv     study, arm, metric, value: the per-study benchmark values of the three systems
  panel_c.csv       metric, arm, estimate, ci_low, ci_high: pooled score with 95% cluster-bootstrap interval
  panel_d.csv       metric, baseline, difference, ci_low, ci_high, p_wilcoxon_one_sided: Curator minus baseline
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import figure2 as F  # noqa: E402

OUT = HERE / "source_data" / "figure2"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cmp = F.load_compare_module()
    pub = cmp.load_published()
    pub_pb = cmp.load_published("nocache")   # the basis the paper used, for comparison
    with open(OUT / "per_study.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["study", "arm", "metric", "value"])
        for arm in F.ARMS:
            for study in cmp.STUDIES:
                for label, key in F.METRIC_KEY.items():
                    w.writerow([study, arm, label, repr(float(pub[arm][1][study][F.PER_STUDY_KEY[key]]))])
                w.writerow([study, arm, F.COST_PUBLISHED, repr(float(pub_pb[arm][1][study]["cost"]))])
    t1, t2 = F.benchmark_statistics()
    with open(OUT / "panel_c.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["metric", "arm", "estimate", "ci_low", "ci_high"])
        for metric, arms in t1.items():
            for arm, (est, lo, hi) in arms.items():
                w.writerow([metric, arm, repr(float(est)), repr(float(lo)), repr(float(hi))])
    with open(OUT / "panel_d.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["metric", "baseline", "difference", "ci_low", "ci_high", "p_wilcoxon_one_sided"])
        for metric, bases in t2.items():
            for base, (d, lo, hi, p) in bases.items():
                w.writerow([metric, base, repr(float(d)), repr(float(lo)), repr(float(hi)), repr(float(p))])
    print("wrote", *(OUT / n for n in ("per_study.csv", "panel_c.csv", "panel_d.csv")), sep="\n")


if __name__ == "__main__":
    main()
