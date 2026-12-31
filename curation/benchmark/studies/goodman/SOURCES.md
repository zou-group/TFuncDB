# Pooled screening of CAR T cells identifies diverse immune signaling domains for next-generation immunotherapies

Science translational medicine (2022) · DOI [10.1126/scitranslmed.abm1463](https://doi.org/10.1126/scitranslmed.abm1463) · PMID 36350984 · PMC9939256

**Not included in this repository.** This article and its supplementary files are not openly licensed for redistribution (publisher copyright; the PubMed Central copy is licensed for text and data mining only). Obtain the files listed below yourself, under the terms that apply to you, and place them in this folder with exactly these names. `python benchmark/prepare_studies.py` checks them against the checksums and can download the ones that have a direct link.

## Benchmark inputs

These are the files the agent is given: `manuscript.md` as `--manuscript` and the `sources/` folder as `--sources`. Every published number used exactly these files.

| file | bytes | SHA-256 | what it is |
|---|---:|---|---|
| `manuscript.md` | 114,250 | `dc64147868951721b9ade7bec997a7ef0b08772a07859a64fa1792126b81a481` | the article full text as Markdown: publisher version of record, converted with Docling |
| `sources/goodman_scitranslmed.abm1463_sm.pdf` | 1,019,837 | `c96adc1ef7c0e89b2de875c2f0eed46606c65d19f71d2d702398125a4613c2db` | the Supplementary Materials PDF of the article at https://doi.org/10.1126/scitranslmed.abm1463, saved as `goodman_scitranslmed.abm1463_sm.pdf` |
| `sources/scitranslmed.abm1463_data_file_s1.xlsx` | 6,952,611 | `6d6c65a14518518885f1667b8d22b3df380b78d7daa7a27fbfa086a0ca781837` | supplementary material of the article at https://doi.org/10.1126/scitranslmed.abm1463 (`scitranslmed.abm1463_data_file_s1.xlsx`) |

`manuscript.md` cannot be downloaded: make it from the article you have access to. The checksum above identifies the exact text the benchmark used; a different conversion of the same article is a legitimate input but is not that text, so expect small differences in the result. The PubMed Central XML of the article is at https://pmc-oa-opendata.s3.amazonaws.com/PMC9939256.1/PMC9939256.1.xml (text-mining licence).

## Data deposits (records only; raw data not downloaded)

- PRJNA878854: https://www.ncbi.nlm.nih.gov/bioproject/PRJNA878854
