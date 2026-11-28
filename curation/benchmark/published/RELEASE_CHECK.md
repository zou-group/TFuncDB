# Release check: a fresh run of the benchmarked configuration

On 2026-11-17 the repository was cloned afresh, installed with `./setup.sh`, and `bash benchmark/run_benchmark.sh` was run on the 10 studies of the published comparison (`PRESET=paper`, one run per study). Package versions: Python 3.12.1, openai 3.53.0, anthropic 2.10.0, pandas 2.3.2, numpy 2.2.6, duckdb 1.2.2. Scorer v4, judge claude-sonnet-5-5.

The published run was made on 2026-10-15 with an earlier snapshot of the agent. The code in this repository is later: among other changes its default scope also admits arrayed screens. `--scope pooled`, which the `paper` preset passes, restores the scope of the published run and of the reference.

## This repository (`PRESET=paper`, pooled scope) beside the published run

| Metric | This run (95% CI) | Published Curator v16 (95% CI) | Difference (95% CI) | Studies where this run is higher |
|---|---|---|---|---|
| Micro-averaged F1 | 0.920 (0.896–0.964) | 0.915 (0.891–0.963) | +0.005 (-0.008 – +0.018) | 3/10 |
| Micro-averaged precision | 0.912 (0.863–0.964) | 0.911 (0.867–0.970) | +0.001 (-0.009 – +0.005) | 2/10 |
| Micro-averaged recall | 0.928 (0.912–0.969) | 0.919 (0.895–0.968) | +0.009 (-0.008 – +0.040) | 3/10 |
| Exact field accuracy | 0.984 (0.972–0.995) | 0.980 (0.968–0.994) | +0.004 (-0.009 – +0.016) | 3/10 |
| Descriptive field conformance | 0.873 (0.843–0.944) | 0.875 (0.838–0.966) | -0.003 (-0.031 – +0.006) | 3/10 |
| Descriptive field information recovery | 0.931 (0.912–0.980) | 0.919 (0.894–0.979) | +0.012 (-0.011 – +0.019) | 3/10 |
| Cost per study (USD) | 1.41 (0.87–2.29) | 2.00 (1.21–3.15) | -0.59 (-0.95 – -0.29) | 0/10 |

| Study | records emitted / reference | F1, this run | F1, published | difference | precision | recall | cost (USD) |
|---|---|---|---|---|---|---|---|
| belk | 308 / 308 values | 0.976 | 0.984 | -0.008 | 0.976 | 0.976 | 1.43 |
| blaeschke | 1320 / 1320 values | 0.907 | 0.900 | +0.007 | 0.907 | 0.907 | 5.12 |
| carnevale | 132 / 132 values | 0.982 | 0.985 | -0.003 | 0.982 | 0.982 | 1.18 |
| freimer | 88 / 88 values | 0.907 | 0.893 | +0.014 | 0.907 | 0.907 | 0.87 |
| garcia | 21 / 21 values | 0.972 | 1.000 | -0.028 | 0.972 | 0.972 | 0.55 |
| henriksson | 105 / 105 values | 0.988 | 0.989 | -0.001 | 0.988 | 0.988 | 0.83 |
| legut | 44 / 44 values | 0.977 | 0.977 | +0.000 | 0.977 | 0.977 | 0.59 |
| roth | 176 / 132 values | 0.801 | 0.812 | -0.011 | 0.701 | 0.934 | 1.00 |
| schmidt | 198 / 198 values | 0.906 | 0.918 | -0.012 | 0.906 | 0.906 | 1.28 |
| shifrut | 132 / 132 values | 0.947 | 0.872 | +0.075 | 0.947 | 0.947 | 1.27 |

Each arm is one run per study. A single study's F1 moves by up to 0.2 between runs of the same configuration, so read a pooled difference below about 0.03 as run-to-run noise.

**Cost.** Token volume was the same as in the published run (about 20 M input tokens over the 10 studies), but 85% of the input was served from the provider's prompt cache here against 63% then, because a second run of the same studies was in progress at the same time. Expect about $1.4 to $2.3 per study.

## The same run at the agent's default scope

Without `--scope pooled` the agent also curates arrayed screens, which the reference excludes, and they count as extra records. Nine studies are unaffected; Garcia 2024, which reports two arrayed panels beside its pooled screen, accounts for the difference.

### Default scope beside the published run

| Metric | This run (95% CI) | Published Curator v16 (95% CI) | Difference (95% CI) | Studies where this run is higher |
|---|---|---|---|---|
| Micro-averaged F1 | 0.847 (0.623–0.930) | 0.915 (0.891–0.963) | -0.068 (-0.316 – +0.008) | 3/10 |
| Micro-averaged precision | 0.783 (0.466–0.929) | 0.911 (0.867–0.970) | -0.128 (-0.458 – +0.001) | 2/10 |
| Micro-averaged recall | 0.922 (0.911–0.955) | 0.919 (0.895–0.968) | +0.003 (-0.030 – +0.034) | 3/10 |
| Exact field accuracy | 0.977 (0.969–0.985) | 0.980 (0.968–0.994) | -0.002 (-0.016 – +0.012) | 2/10 |
| Descriptive field conformance | 0.866 (0.847–0.926) | 0.875 (0.838–0.966) | -0.009 (-0.061 – +0.011) | 2/10 |
| Descriptive field information recovery | 0.926 (0.913–0.965) | 0.919 (0.894–0.979) | +0.007 (-0.028 – +0.022) | 3/10 |
| Cost per study (USD) | 2.27 (1.39–3.75) | 2.00 (1.21–3.15) | +0.27 (-0.15 – +0.72) | 9/10 |

| Study | records emitted / reference | F1, this run | F1, published | difference | precision | recall | cost (USD) |
|---|---|---|---|---|---|---|---|
| belk | 308 / 308 values | 0.926 | 0.984 | -0.058 | 0.926 | 0.926 | 2.02 |
| blaeschke | 1320 / 1320 values | 0.908 | 0.900 | +0.008 | 0.908 | 0.908 | 8.57 |
| carnevale | 132 / 132 values | 0.975 | 0.985 | -0.009 | 0.975 | 0.975 | 1.74 |
| freimer | 88 / 88 values | 0.904 | 0.893 | +0.011 | 0.904 | 0.904 | 1.13 |
| garcia | 395 / 21 values | 0.099 | 1.000 | -0.901 | 0.052 | 0.975 | 1.70 |
| henriksson | 105 / 105 values | 0.988 | 0.989 | -0.001 | 0.988 | 0.988 | 1.22 |
| legut | 44 / 44 values | 0.977 | 0.977 | +0.000 | 0.977 | 0.977 | 0.89 |
| roth | 198 / 132 values | 0.754 | 0.812 | -0.058 | 0.628 | 0.942 | 1.58 |
| schmidt | 198 / 198 values | 0.897 | 0.918 | -0.021 | 0.897 | 0.897 | 2.22 |
| shifrut | 132 / 132 values | 0.947 | 0.872 | +0.075 | 0.947 | 0.947 | 1.67 |

Each arm is one run per study. A single study's F1 moves by up to 0.2 between runs of the same configuration, so read a pooled difference below about 0.03 as run-to-run noise.

