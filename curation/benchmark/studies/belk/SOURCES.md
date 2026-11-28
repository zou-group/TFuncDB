# Genome-wide CRISPR screens of T cell exhaustion identify chromatin remodeling factors that limit T cell persistence

Cancer cell (2022) · DOI [10.1016/j.ccell.2022.06.001](https://doi.org/10.1016/j.ccell.2022.06.001) · PMID 35750052 · PMC9949532

**Not included in this repository.** This article and its supplementary files are not openly licensed for redistribution (publisher copyright; the PubMed Central copy is licensed for text and data mining only). Obtain the files listed below yourself, under the terms that apply to you, and place them in this folder with exactly these names. `python benchmark/prepare_studies.py` checks them against the checksums and can download the ones that have a direct link.

## Benchmark inputs

These are the files the agent is given: `manuscript.md` as `--manuscript` and the `sources/` folder as `--sources`. Every published number used exactly these files.

| file | bytes | SHA-256 | what it is |
|---|---:|---|---|
| `manuscript.md` | 119,103 | `e9b948514b78339fd08c427a0010584c9d4b1c857d9e5b50bc383739901fa2b2` | the article full text as Markdown: publisher version of record, converted with Docling |
| `sources/1-s2.0-S1535610822002318-mmc2.xlsx` | 5,618,272 | `f58aa8cd7f864ed1b2098a665b5d9a25ba07ad66f16c3e9afad20cb0b967fb89` | publisher supplementary file `1-s2.0-S1535610822002318-mmc2.xlsx` ([direct link](https://ars.els-cdn.com/content/image/1-s2.0-S1535610822002318-mmc2.xlsx)) |
| `sources/1-s2.0-S1535610822002318-mmc4.xlsx` | 446,485 | `61a9c05f01367f59a7609f4a1d84849961104ecd7f848056616cc94b76e55c82` | publisher supplementary file `1-s2.0-S1535610822002318-mmc4.xlsx` ([direct link](https://ars.els-cdn.com/content/image/1-s2.0-S1535610822002318-mmc4.xlsx)) |
| `sources/1-s2.0-S1535610822002318-mmc5.xlsx` | 35,570 | `73a3e78ba2357cc44a27c60ab86e1292e2eb05bfa2c07dda92c98b9f2494f0af` | publisher supplementary file `1-s2.0-S1535610822002318-mmc5.xlsx` ([direct link](https://ars.els-cdn.com/content/image/1-s2.0-S1535610822002318-mmc5.xlsx)) |
| `sources/1-s2.0-S1535610822002318-mmc6.csv` | 4,369 | `08bfa3eff057452df9dcad60f05d8b36227de955e5941ce66e703f88fb4db8f8` | publisher supplementary file `1-s2.0-S1535610822002318-mmc6.csv` ([direct link](https://ars.els-cdn.com/content/image/1-s2.0-S1535610822002318-mmc6.csv)) |

`manuscript.md` cannot be downloaded: make it from the article you have access to. The checksum above identifies the exact text the benchmark used; a different conversion of the same article is a legitimate input but is not that text, so expect small differences in the result. The PubMed Central XML of the article is at https://pmc-oa-opendata.s3.amazonaws.com/PMC9949532.1/PMC9949532.1.xml (text-mining licence).

## Data deposits (records only; raw data not downloaded)

- GEO record GSE203593: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE203593
- GEO GSE203593 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE203nnn/GSE203593/suppl/
- GEO GSE203592 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE203nnn/GSE203592/suppl/
- GEO GSE203591 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE203nnn/GSE203591/suppl/
- GSM6176572_d0_x_1-coverage-tss-norm.bw: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6176nnn/GSM6176572/suppl/GSM6176572_d0_x_1-coverage-tss-norm.bw
- GSM6176573_d0_x_2-coverage-tss-norm.bw: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6176nnn/GSM6176573/suppl/GSM6176573_d0_x_2-coverage-tss-norm.bw
- GSM6176574_d0_x_3-coverage-tss-norm.bw: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6176nnn/GSM6176574/suppl/GSM6176574_d0_x_3-coverage-tss-norm.bw
- GSM6176575_d2_x_1-coverage-tss-norm.bw: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6176nnn/GSM6176575/suppl/GSM6176575_d2_x_1-coverage-tss-norm.bw
- GSM6176576_d2_x_2-coverage-tss-norm.bw: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6176nnn/GSM6176576/suppl/GSM6176576_d2_x_2-coverage-tss-norm.bw
- GSM6176577_d2_x_3-coverage-tss-norm.bw: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6176nnn/GSM6176577/suppl/GSM6176577_d2_x_3-coverage-tss-norm.bw
- GSM6176578_d4_chronic_1-coverage-tss-norm.bw: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6176nnn/GSM6176578/suppl/GSM6176578_d4_chronic_1-coverage-tss-norm.bw
- GSM6176579_d4_chronic_2-coverage-tss-norm.bw: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6176nnn/GSM6176579/suppl/GSM6176579_d4_chronic_2-coverage-tss-norm.bw
- GSM6176580_d4_chronic_3-coverage-tss-norm.bw: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6176nnn/GSM6176580/suppl/GSM6176580_d4_chronic_3-coverage-tss-norm.bw
- GSM6176581_d6_chronic_1-coverage-tss-norm.bw: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6176nnn/GSM6176581/suppl/GSM6176581_d6_chronic_1-coverage-tss-norm.bw
- GSM6176582_d6_chronic_2-coverage-tss-norm.bw: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6176nnn/GSM6176582/suppl/GSM6176582_d6_chronic_2-coverage-tss-norm.bw
- GSM6176583_d6_chronic_3-coverage-tss-norm.bw: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6176nnn/GSM6176583/suppl/GSM6176583_d6_chronic_3-coverage-tss-norm.bw
- GSM6176584_d8_chronic_1-coverage-tss-norm.bw: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6176nnn/GSM6176584/suppl/GSM6176584_d8_chronic_1-coverage-tss-norm.bw
- GSM6176585_d8_chronic_2-coverage-tss-norm.bw: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6176nnn/GSM6176585/suppl/GSM6176585_d8_chronic_2-coverage-tss-norm.bw
- GSM6176586_d8_chronic_3-coverage-tss-norm.bw: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6176nnn/GSM6176586/suppl/GSM6176586_d8_chronic_3-coverage-tss-norm.bw
- GSM6176587_d10_chronic_1-coverage-tss-norm.bw: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6176nnn/GSM6176587/suppl/GSM6176587_d10_chronic_1-coverage-tss-norm.bw
