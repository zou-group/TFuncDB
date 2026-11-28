# A genome-scale screen for synthetic drivers of T cell proliferation

Nature (2022) · DOI [10.1038/s41586-022-04494-7](https://doi.org/10.1038/s41586-022-04494-7) · PMID 35296855 · PMC9908437

**Not included in this repository.** This article and its supplementary files are not openly licensed for redistribution (publisher copyright; the PubMed Central copy is licensed for text and data mining only). Obtain the files listed below yourself, under the terms that apply to you, and place them in this folder with exactly these names. `python benchmark/prepare_studies.py` checks them against the checksums and can download the ones that have a direct link.

## Benchmark inputs

These are the files the agent is given: `manuscript.md` as `--manuscript` and the `sources/` folder as `--sources`. Every published number used exactly these files.

| file | bytes | SHA-256 | what it is |
|---|---:|---|---|
| `manuscript.md` | 96,938 | `4714cb75f9eee49128776f6f86048afa74b553b37922361f46dc80025a524cb2` | the article full text as Markdown: PMC author manuscript (JATS XML), converted to Markdown |
| `sources/41586_2022_4494_MOESM3_ESM.xlsx` | 22,682,871 | `e67fec27aa91948bf0e63fbde7d2b3583fb0eda7cd23e7bb2c59ea308cd16515` | publisher supplementary file `41586_2022_4494_MOESM3_ESM.xlsx` ([direct link](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-022-04494-7/MediaObjects/41586_2022_4494_MOESM3_ESM.xlsx)) |

`manuscript.md` cannot be downloaded: make it from the article you have access to. The checksum above identifies the exact text the benchmark used; a different conversion of the same article is a legitimate input but is not that text, so expect small differences in the result. The PubMed Central XML of the article is at https://pmc-oa-opendata.s3.amazonaws.com/PMC9908437.1/PMC9908437.1.xml (text-mining licence).

## Data deposits (records only; raw data not downloaded)

- GEO record GSE193736: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193736
- GEO GSE193736 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193736/suppl/
- PRJNA797432 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA797432
