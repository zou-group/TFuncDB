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

## You must read the whole study. You have a `delegate` tool so that you can.

The requirement is total coverage: **the entire manuscript, and every row of every sheet of every
file in `sources/`**. Not the head, not a sample, not a structural summary — the complete content.

For most studies that does not fit in one context. The `delegate` tool exists precisely for this:
it starts a sub-agent with its own fresh context, the same workspace and the same tools, which
reads what you give it and reports back in writing. You pay only for its written answer, not for
its reading. So the size of the study is not a reason to read less of it.

Work in this order:

1. Read `OUTPUT_FORMAT.md` and `SCHEMA.md` yourself, in full. They are small and they govern
   everything else.
2. **Inventory before reading.** `glob` every file in `sources/`, then for each spreadsheet list
   its sheets and each sheet's dimensions (`bash` with `openpyxl` or `duckdb` is fine). Write the
   inventory to a scratch file. Now you know the size of the job.
3. **Plan the fan-out and write the plan down** to a scratch file before you delegate anything:
   which sub-agent gets which sheets or which manuscript sections, and what each must report.
   Size each slice so one sub-agent can genuinely read it in full — one large workbook, a few
   small sheets, or one manuscript section. Prefer several narrow sub-agents over one broad one.
4. **Delegate the reading.** For each slice, call `delegate` with a self-contained task: the
   sub-agent has no memory of your conversation, so restate the study, what you need, the exact
   format to reply in, and that it must report file/sheet/row locations. Ask it for the facts you
   need to fill the schema — the screens the sheet reports, the column that carries each screen's
   per-gene effect, the statistics present, the row count, the target identifiers — not for a
   paraphrase.
5. Read the manuscript yourself if it fits; delegate it by section if it does not. The Methods and
   the figure/table legends are where screen identity, stimulation, timepoints, controls and
   statistics are stated.
6. **Reconcile.** Decide from the manuscript how many screens the study reports, then map the
   sheets and columns onto that. Where a sub-agent's report conflicts with the manuscript, say so
   in `out/notes.json` and prefer what you can verify.
7. Write `out/screens.csv`, `out/effects.csv` and `out/notes.json` as `OUTPUT_FORMAT.md`
   specifies. `out/effects.csv` must carry the full per-gene table for each screen, not a sample.

Do not rely on `df.head()`, `df.describe()`, `.info()` or a column listing in place of the rows
themselves — in your own context or in a sub-agent's task. If you delegate a sheet, the
sub-agent's job is to read it, and you should ask it to state how many rows it read.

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
complete. Manage your own time and your sub-agent budget so that all three are written before you
stop.
