# Genome-wide CRISPR Screens in Primary Human T Cells Reveal Key Regulators of Immune Function

Cell (2018) · DOI [10.1016/j.cell.2018.10.024](https://doi.org/10.1016/j.cell.2018.10.024) · PMID 30449619 · PMC6689405

**Not included in this repository.** This article and its supplementary files are not openly licensed for redistribution (publisher copyright; the PubMed Central copy is licensed for text and data mining only). Obtain the files listed below yourself, under the terms that apply to you, and place them in this folder with exactly these names. `python benchmark/prepare_studies.py` checks them against the checksums and can download the ones that have a direct link.

## Benchmark inputs

These are the files the agent is given: `manuscript.md` as `--manuscript` and the `sources/` folder as `--sources`. Every published number used exactly these files.

| file | bytes | SHA-256 | what it is |
|---|---:|---|---|
| `manuscript.md` | 121,650 | `9968aba1bde83b7f345ad6fb66787f075310f5e02364f094fb72b710977fd3a8` | the article full text as Markdown: publisher version of record, converted with Docling |
| `sources/1-s2.0-S0092867418313333-mmc2.xlsx` | 1,167,060 | `2a254660e4e37351be1a4987ea7488de7f3ad09970551096ac3d4e0226f0ea07` | publisher supplementary file `1-s2.0-S0092867418313333-mmc2.xlsx` ([direct link](https://ars.els-cdn.com/content/image/1-s2.0-S0092867418313333-mmc2.xlsx)) |
| `sources/1-s2.0-S0092867418313333-mmc3.xlsx` | 12,827,795 | `9f9f293be32b71f18827c68c798b6a3c7bd8d30d37aebd001427ca99b44af16d` | publisher supplementary file `1-s2.0-S0092867418313333-mmc3.xlsx` ([direct link](https://ars.els-cdn.com/content/image/1-s2.0-S0092867418313333-mmc3.xlsx)) |
| `sources/1-s2.0-S0092867418313333-mmc4.xlsx` | 13,730,303 | `ba238488244cf93a12bda3473cb9b5d1764eb588b54a9ed22103f2e9f4314d8c` | publisher supplementary file `1-s2.0-S0092867418313333-mmc4.xlsx` ([direct link](https://ars.els-cdn.com/content/image/1-s2.0-S0092867418313333-mmc4.xlsx)) |
| `sources/1-s2.0-S0092867418313333-mmc6.xlsx` | 25,236,456 | `34559f99bfce38c26a171cb5b8c2c166e37920355b11dcc49a596b3985043b2e` | publisher supplementary file `1-s2.0-S0092867418313333-mmc6.xlsx` ([direct link](https://ars.els-cdn.com/content/image/1-s2.0-S0092867418313333-mmc6.xlsx)) |

`manuscript.md` cannot be downloaded: make it from the article you have access to. The checksum above identifies the exact text the benchmark used; a different conversion of the same article is a legitimate input but is not that text, so expect small differences in the result. The PubMed Central XML of the article is at https://pmc-oa-opendata.s3.amazonaws.com/PMC6689405.1/PMC6689405.1.xml (text-mining licence).

## Data deposits (records only; raw data not downloaded)

- GEO record GSE119450: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE119450
- GEO GSE119450 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE119nnn/GSE119450/suppl/
- PRJNA489369 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA489369
