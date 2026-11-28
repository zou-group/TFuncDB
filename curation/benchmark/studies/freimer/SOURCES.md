# Systematic discovery and perturbation of regulatory genes in human T cells reveals the architecture of immune networks

Nature genetics (2022) · DOI [10.1038/s41588-022-01106-y](https://doi.org/10.1038/s41588-022-01106-y) · PMID 35817986 · PMC10035359

**Not included in this repository.** This article and its supplementary files are not openly licensed for redistribution (publisher copyright; the PubMed Central copy is licensed for text and data mining only). Obtain the files listed below yourself, under the terms that apply to you, and place them in this folder with exactly these names. `python benchmark/prepare_studies.py` checks them against the checksums and can download the ones that have a direct link.

## Benchmark inputs

These are the files the agent is given: `manuscript.md` as `--manuscript` and the `sources/` folder as `--sources`. Every published number used exactly these files.

| file | bytes | SHA-256 | what it is |
|---|---:|---|---|
| `manuscript.md` | 90,103 | `aa850dd0abeb0ea0546e853719586129e15c14c2b773412523f8ad6baad3a1f0` | the article full text as Markdown: publisher version of record, converted with Docling |
| `sources/41588_2022_1106_MOESM3_ESM (1).xlsx` | 3,165,716 | `a25ab86ed34df23af5b91da7447b721f6e7519940c02d698c4814218bf8bba6f` | publisher supplementary file `41588_2022_1106_MOESM3_ESM.xlsx`, saved as `41588_2022_1106_MOESM3_ESM (1).xlsx` ([direct link](https://static-content.springer.com/esm/art%3A10.1038%2Fs41588-022-01106-y/MediaObjects/41588_2022_1106_MOESM3_ESM.xlsx)) |

`manuscript.md` cannot be downloaded: make it from the article you have access to. The checksum above identifies the exact text the benchmark used; a different conversion of the same article is a legitimate input but is not that text, so expect small differences in the result. The PubMed Central XML of the article is at https://pmc-oa-opendata.s3.amazonaws.com/PMC10035359.1/PMC10035359.1.xml (text-mining licence).

## Data deposits (records only; raw data not downloaded)

- GEO record GSE189523: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE189523
- GEO GSE189523 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE189nnn/GSE189523/suppl/
- GEO GSE189522 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE189nnn/GSE189522/suppl/
- GEO GSE171737 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE171nnn/GSE171737/suppl/
- GEO GSE171736 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE171nnn/GSE171736/suppl/
- GEO GSE171678 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE171nnn/GSE171678/suppl/
- GEO GSE171677 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE171nnn/GSE171677/suppl/
- GEO GSE171674 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE171nnn/GSE171674/suppl/
- PRJNA783317 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA783317
- PRJNA783318 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA783318
- PRJNA720685 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA720685
- PRJNA720689 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA720689
- PRJNA720559 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA720559
- PRJNA720558 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA720558
- PRJNA720549 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA720549
