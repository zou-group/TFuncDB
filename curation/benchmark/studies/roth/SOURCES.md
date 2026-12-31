# Pooled Knockin Targeting for Genome Engineering of Cellular Immunotherapies

Cell (2020) · DOI [10.1016/j.cell.2020.03.039](https://doi.org/10.1016/j.cell.2020.03.039) · PMID 32302591 · PMC7219528

**Not included in this repository.** This article and its supplementary files are not openly licensed for redistribution (publisher copyright; the PubMed Central copy is licensed for text and data mining only). Obtain the files listed below yourself, under the terms that apply to you, and place them in this folder with exactly these names. `python benchmark/prepare_studies.py` checks them against the checksums and can download the ones that have a direct link.

## Benchmark inputs

These are the files the agent is given: `manuscript.md` as `--manuscript` and the `sources/` folder as `--sources`. Every published number used exactly these files.

| file | bytes | SHA-256 | what it is |
|---|---:|---|---|
| `manuscript.md` | 112,721 | `3e6b7a0ae7990009c1ee612372ac2b3e403c6de7c56eeb9e179c66fb10626253` | the article full text as Markdown: PMC author manuscript (JATS XML), converted to Markdown |
| `sources/1-s2.0-S0092867420303329-mmc1.xlsx` | 99,312 | `efabb0cb4dde9e3721a66a141727427af57236f2e5e041b134bbb099186d0f02` | publisher supplementary file `1-s2.0-S0092867420303329-mmc1.xlsx` ([direct link](https://ars.els-cdn.com/content/image/1-s2.0-S0092867420303329-mmc1.xlsx)) |

`manuscript.md` cannot be downloaded: make it from the article you have access to. The checksum above identifies the exact text the benchmark used; a different conversion of the same article is a legitimate input but is not that text, so expect small differences in the result. The PubMed Central XML of the article is at https://pmc-oa-opendata.s3.amazonaws.com/PMC7219528.1/PMC7219528.1.xml (text-mining licence).

## Data deposits (records only; raw data not downloaded)

- GEO record GSE143417: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE143417
- GEO GSE143417 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE143nnn/GSE143417/suppl/
- PRJNA600416 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA600416
