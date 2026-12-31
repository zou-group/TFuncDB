# Modular pooled discovery of synthetic knockin sequences to program durable cell therapies

Cell (2023) · DOI [10.1016/j.cell.2023.08.013](https://doi.org/10.1016/j.cell.2023.08.013) · PMID 37714135 · PMC10508323

**Not included in this repository.** This article and its supplementary files are not openly licensed for redistribution (publisher copyright; the PubMed Central copy is licensed for text and data mining only). Obtain the files listed below yourself, under the terms that apply to you, and place them in this folder with exactly these names. `python benchmark/prepare_studies.py` checks them against the checksums and can download the ones that have a direct link.

## Benchmark inputs

These are the files the agent is given: `manuscript.md` as `--manuscript` and the `sources/` folder as `--sources`. Every published number used exactly these files.

| file | bytes | SHA-256 | what it is |
|---|---:|---|---|
| `manuscript.md` | 156,053 | `b984c059b322a78a1173fb4b7db58a128a313fa896ba00a31636948f8d98de21` | the article full text as Markdown: PMC author manuscript (JATS XML), converted to Markdown |
| `sources/1-s2.0-S0092867423009029-mmc1.xlsx` | 1,603,623 | `ca4e4d2595ff8162dc4d3238ebb59913c77dc2c48d50b94d2c05fa375eddb402` | publisher supplementary file `1-s2.0-S0092867423009029-mmc1.xlsx` ([direct link](https://ars.els-cdn.com/content/image/1-s2.0-S0092867423009029-mmc1.xlsx)) |
| `sources/1-s2.0-S0092867423009029-mmc2.xlsx` | 1,055,074 | `693df316c11b97cea8c96badd1b5148390c252fd7afc98392dc3ab889d9aa646` | publisher supplementary file `1-s2.0-S0092867423009029-mmc2.xlsx` ([direct link](https://ars.els-cdn.com/content/image/1-s2.0-S0092867423009029-mmc2.xlsx)) |

`manuscript.md` cannot be downloaded: make it from the article you have access to. The checksum above identifies the exact text the benchmark used; a different conversion of the same article is a legitimate input but is not that text, so expect small differences in the result. The PubMed Central XML of the article is at https://pmc-oa-opendata.s3.amazonaws.com/PMC10508323.319/PMC10508323.319.xml (text-mining licence).

## Data deposits (records only; raw data not downloaded)

- GEO record GSE232824: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE232824
- GEO GSE232824 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE232nnn/GSE232824/suppl/
- GEO GSE232822 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE232nnn/GSE232822/suppl/
- GEO GSE232821 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE232nnn/GSE232821/suppl/
- GEO GSE232818 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE232nnn/GSE232818/suppl/
- GEO GSE232817 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE232nnn/GSE232817/suppl/
- GEO GSE232816 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE232nnn/GSE232816/suppl/
- GEO GSE232815 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE232nnn/GSE232815/suppl/
- PRJNA974015 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA974015
- PRJNA974027 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA974027
- PRJNA974028 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA974028
- PRJNA974029 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA974029
- PRJNA974025 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA974025
- PRJNA974026 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA974026
- PRJNA974024 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA974024
