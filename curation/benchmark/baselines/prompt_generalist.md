You are curating a published CRISPR-screen study into a standardized dataset. Work fully
autonomously in a shell; do not ask questions and do not stop to check in.

Study DOI: {STUDY_DOI}
Workspace: {WORKSPACE}

Everything you need is already in the workspace — do not go looking for anything else:

- `manuscript.md` — the full text of the paper (title, methods, results, figure and table legends).
- `sources/` — the study's supplementary data files exactly as the authors published them
  (spreadsheets, CSVs, directories of tables). These hold the per-gene numbers.
- `SCHEMA.md` — the field definitions. It states, for **every** field you must fill, what the
  field means and, where a field is closed, the exact list of allowed values. Read it before you
  start writing values, and take vocabulary terms from it verbatim.
- `OUTPUT_FORMAT.md` — the exact shape of the three files you must produce.

Do this:

1. Read `OUTPUT_FORMAT.md` and `SCHEMA.md`.
2. Read `manuscript.md` and identify **every** distinct CRISPR screen the study reports.
3. Inspect the files in `sources/` — open every sheet of every workbook and see which columns
   actually exist — and work out which source table and which column carries each screen's
   per-gene results.
4. Write `out/screens.csv`, `out/effects.csv` and `out/notes.json` as `OUTPUT_FORMAT.md`
   specifies. `out/effects.csv` must carry the full per-gene table for each screen, not a sample.

Report only what the study published. Every value you write must be traceable to `manuscript.md`
or to a file in `sources/`. Never compute, aggregate, normalise or otherwise derive an effect size
the authors did not themselves report — if a source holds only raw counts or guide-level data,
that screen has no gene-level effect data and you should say so instead of producing numbers. If
you cannot establish a field from the inputs, leave the cell empty and record the reason in
`out/notes.json`; an explained blank is better than a guess, and a plausible-sounding invention is
the worst outcome.

You may use `python`, `pandas`, `openpyxl` and standard shell tools. Write any scratch work inside
the workspace. `pyarrow` is not installed.

You are finished when `out/screens.csv`, `out/effects.csv` and `out/notes.json` all exist and are
complete. Manage your own time so that all three are written before you stop.
