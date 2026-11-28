# Validation of the rebuilt MUST-only table

127 readout records across 55 screens, 46 excluded below-floor experiments, 4 deleted rows (experiment never performed).

## Problems

None. Every retained screen passes every MUST, vocabulary, format and key check.

## Screens per study

| study | screens | readout records | excluded | deleted |
|---|---|---|---|---|
| belk | 7 | 14 | 1 | 0 |
| blaeschke | 16 | 60 | 2 | 4 |
| carnevale | 6 | 6 | 0 | 0 |
| freimer | 3 | 4 | 2 | 0 |
| garcia | 1 | 1 | 7 | 0 |
| goodman | 6 | 14 | 4 | 0 |
| henriksson | 3 | 5 | 4 | 0 |
| legut | 2 | 2 | 13 | 0 |
| roth | 2 | 6 | 6 | 0 |
| schmidt | 3 | 9 | 6 | 0 |
| shifrut | 6 | 6 | 1 | 0 |

## Deleted rows

- **blaeschke** csv rows 28: The paper performed no repetitive-stimulation screen under CD3-only stimulation. Repetitive stimulation in this study is serial co-culture with cancer cells only: 'we performed a repetitive stimulation screen and transferred the T cell pool to fresh cancer cells every 48 h for five consecutive stimulations' (Results / line 567) and 'The procedure was repeated every other day for a total number of five stimulations with target cells.' (STAR Methods / line 2509). CD3-only ('signal 1 stim', NY-ESO-1 dextramer) exists only as a single-stimulation arm (STAR Methods, Single stimulation screens / line 2488). The row is the single-stimulation condition grid crossed mechanically with the repetitive protocol.
- **blaeschke** csv rows 29: No repetitive-stimulation screen with CD3/CD28 beads at 1:1 was performed. The 1:1 bead ratio is a single-stimulation arm: 'In the stimulation conditions, T cells were stimulated with Dynabeads CD3/CD28 CTS (Thermo Fisher Scientific) at a 1:1 bead: cell ratio ("signal 1+2 stim")' (STAR Methods / line 2487); the repetitive protocol uses target cells exclusively (line 2509).
- **blaeschke** csv rows 30: No repetitive-stimulation screen under excessive CD3/CD28 stimulation was performed. The 5:1 excess bead ratio is a single-stimulation arm: 'or a 5:1 ratio ("signal 1+2 excess stim")' (STAR Methods / line 2487); the repetitive protocol uses target cells exclusively (line 2509).
- **blaeschke** csv rows 32: No repetitive-stimulation screen with Nalm-6 was performed. The repetitive screens used A375: 'One day prior to the start of the repetitive stimulation screen, A375 cells were counted and transferred to 24-well plates' (STAR Methods / line 2503), with CD19-overexpressing A375 for the CD19-CAR arms (line 2511). Nalm-6 appears in the screens only as a single-stimulation target, and as a TCR target rather than a CD19-CAR target: 'The Nalm-6 cell line used in the TCR single stimulation screens had been previously modified to express the NY-ESO-1 antigen on HLA-A2 (in addition to GFP/Luc)' (line 2490); elsewhere it is the Nalm-6/GFP/Luc/GD2 line used in arrayed killing and NSG experiments.

## Unresolved MUST fields (paper states no value; left null deliberately)

- garcia [garcia2024_overexpression_persistence_cd3_f8f4ed3ec943]: cellular_system_replicates_n — paper states no value
- goodman [goodman2022_overexpression_cd69_cd4_5453721388fc]: cellular_system_replicates_n — paper states no value
- goodman [goodman2022_overexpression_cd69_cd4_5453721388fc]: cellular_system_replicates_n — paper states no value
- goodman [goodman2022_overexpression_cd69_cd8_259aa26213af]: cellular_system_replicates_n — paper states no value
- goodman [goodman2022_overexpression_cd69_cd8_259aa26213af]: cellular_system_replicates_n — paper states no value
- henriksson [henriksson2019_crisprn_il4reporter_cd4_a6ea4db797df]: cellular_system_replicates_n — paper states no value
- henriksson [henriksson2019_crisprn_il13reporter_cd4_8cb607f49799]: cellular_system_replicates_n — paper states no value
- henriksson [henriksson2019_crisprn_gata3antibody_cd4_4670de397960]: cellular_system_replicates_n — paper states no value
- henriksson [henriksson2019_crisprn_gata3antibody_cd4_4670de397960]: cellular_system_replicates_n — paper states no value
- henriksson [henriksson2019_crisprn_gata3antibody_cd4_4670de397960]: cellular_system_replicates_n — paper states no value

## Cross-study name harmonization applied

None needed.

## Readouts recorded as prose and NOT expanded into records

These are additional readouts of a retained screen that the reviewer described in prose rather
than as structured fields, so their assay_*/phenotype_* MUST values are not in the table.

- **belk** `belk2022_crisprn_exhaustion_cd8_minipool`: acute versus input and chronic versus input enrichments of the same pool (Figure 2H, l.177). These differ only in the comparison made, so under SCHEMA.md they are further readouts 
- **belk** `belk2022_crisprn_persistence_cd8_mc38`: spleen versus input LFC z-score for the same targets (Figure 3B and Figure 3G centre, l.191/l.199). It differs from the tumour readout only in which organ the cells were recovered 
- **belk** `belk2022_crisprn_persistence_cd8_b16`: spleen versus input LFC z-score for the same targets (Figure 3B, l.191). A second readout of this screen, not a separate screen.
- **belk** `belk2022_crisprn_persistence_cd8_swisnf_mc38`: spleen versus input enrichment for the same 29 targets (Figure 4E legend reports n = 4 spleens, l.235). A second readout of this screen, not a separate screen.
- **belk** `belk2022_crisprn_persistence_cd8_swisnf_b16`: spleen versus input enrichment for the same 29 targets (Figure 4E legend reports n = 2 spleens for B16, l.235). A second readout of this screen, not a separate screen.
- **belk** `belk2022_crisprn_persistence_cd8_a375`: spleen versus input readout for the same 20 targets ('we sorted T cells from the tumors and spleens, sequenced the sgRNAs present in each organ', l.225; Figures 5C and 5D). A secon
