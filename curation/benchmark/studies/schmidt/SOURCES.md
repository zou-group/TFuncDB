# CRISPR activation and interference screens decode stimulation responses in primary human T cells

Science (New York, N.Y.) (2022) · DOI [10.1126/science.abj4008](https://doi.org/10.1126/science.abj4008) · PMID 35113687 · PMC9307090

**Not included in this repository.** This article and its supplementary files are not openly licensed for redistribution (publisher copyright; the PubMed Central copy is licensed for text and data mining only). Obtain the files listed below yourself, under the terms that apply to you, and place them in this folder with exactly these names. `python benchmark/prepare_studies.py` checks them against the checksums and can download the ones that have a direct link.

## Benchmark inputs

These are the files the agent is given: `manuscript.md` as `--manuscript` and the `sources/` folder as `--sources`. Every published number used exactly these files.

| file | bytes | SHA-256 | what it is |
|---|---:|---|---|
| `manuscript.md` | 103,696 | `f4d7ac888a91a439b3a9d58f28693ee0f0392b6f7a95fd73bfc5c36241d9ed1b` | the article full text as Markdown: publisher version of record, converted with Docling |
| `sources/GSE190846_series_matrix.txt` | 71,740 | `2ef26e5fb1aa14d84d9350b7e498bf77b46a9a93e67814e8a79acc6f3520ce7d` | GEO series matrix of GSE190846, gunzipped (https://ftp.ncbi.nlm.nih.gov/geo/series/GSE190nnn/GSE190846/matrix/). GEO regenerates this file, so a fresh download can differ from the checksum in its header lines; the sample table is the part the benchmark relies on |
| `sources/schmidt_science.abj4008_sm.pdf` | 11,987,168 | `d70bfa4b9ed560b54f5993b9066682c10bb21cdc3f1b227cffd23d5e7cf60f07` | the Supplementary Materials PDF of the article at https://doi.org/10.1126/science.abj4008, saved as `schmidt_science.abj4008_sm.pdf` |
| `sources/science.abj4008_tables_s1_to_s6/science.abj4008_table_captions.pdf` | 83,450 | `e8e68dd3f959d0403262a3a2780a40825a72788802310c80811484763f3a0e1e` | supplementary material of the article at https://doi.org/10.1126/science.abj4008 (`science.abj4008_table_captions.pdf`) |
| `sources/science.abj4008_tables_s1_to_s6/science.abj4008_table_s1.xlsx` | 12,827,730 | `0b8f3413244716d7f788e7f07faf197af245277830a7bb72c0d643b65e8be603` | supplementary material of the article at https://doi.org/10.1126/science.abj4008 (`science.abj4008_table_s1.xlsx`) |
| `sources/science.abj4008_tables_s1_to_s6/science.abj4008_table_s2.xlsx` | 9,038,947 | `4492cf303214c0f188e8b7cd653bccfa383a304b1e63372d6770482af6c7e55b` | supplementary material of the article at https://doi.org/10.1126/science.abj4008 (`science.abj4008_table_s2.xlsx`) |
| `sources/science.abj4008_tables_s1_to_s6/science.abj4008_table_s3.xlsx` | 13,346 | `5d680b6da338346c230cffdaf586191545e31b06c737b29659c215c57929cbc1` | supplementary material of the article at https://doi.org/10.1126/science.abj4008 (`science.abj4008_table_s3.xlsx`) |
| `sources/science.abj4008_tables_s1_to_s6/science.abj4008_table_s4.xlsx` | 11,160 | `639597382fcca5b5877c23cfeb962076c8b66d06627b319eb5e0cf807ff1d32a` | supplementary material of the article at https://doi.org/10.1126/science.abj4008 (`science.abj4008_table_s4.xlsx`) |
| `sources/science.abj4008_tables_s1_to_s6/science.abj4008_table_s5.xlsx` | 10,277 | `064ee2704553eaee57078d7d55a67c761412c25140790820f6d1fade83ecc565` | supplementary material of the article at https://doi.org/10.1126/science.abj4008 (`science.abj4008_table_s5.xlsx`) |
| `sources/science.abj4008_tables_s1_to_s6/science.abj4008_table_s6.xlsx` | 28,606 | `9837425fc09287647d218dc7ec00db04808196e0e9e5a2ccebfb8369762e5ff9` | supplementary material of the article at https://doi.org/10.1126/science.abj4008 (`science.abj4008_table_s6.xlsx`) |

`manuscript.md` cannot be downloaded: make it from the article you have access to. The checksum above identifies the exact text the benchmark used; a different conversion of the same article is a legitimate input but is not that text, so expect small differences in the result. The PubMed Central XML of the article is at https://pmc-oa-opendata.s3.amazonaws.com/PMC9307090.1/PMC9307090.1.xml (text-mining licence).

## Data deposits (records only; raw data not downloaded)

- GEO record GSE190846: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE190846
- GEO GSE190846 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE190nnn/GSE190846/suppl/
- GEO GSE190604 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE190nnn/GSE190604/suppl/
- GEO GSE174292 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE174nnn/GSE174292/suppl/
- GEO GSE174284 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE174nnn/GSE174284/suppl/
- GEO GSE174255 supplementary directory: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE174nnn/GSE174255/suppl/
- PRJNA788572 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA788572
- PRJNA787633 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA787633
- PRJNA729110 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA729110
- PRJNA729100 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA729100
- PRJNA728974 (raw reads — see SRA/ENA): https://www.ncbi.nlm.nih.gov/bioproject/PRJNA728974
