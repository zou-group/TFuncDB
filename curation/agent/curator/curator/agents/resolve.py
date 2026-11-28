"""Target-resolution sub-agent — judgement on the symbols the lookup could not place.

Runs after curation, because it needs each screen's curated organism: capitalisation
cannot decide species (the identifier service returns a human accession for `Cd4` and a
mouse one for `CD4`, following whichever species it is told), so the organism has to come
from the record rather than from how the symbols look.

The deterministic lookup in `genes.py` handles the bulk — tens of thousands of symbols in
a few batched calls. This agent only ever sees the residue it could not place, typically
a few hundred strings, and decides what each one *is*: another spelling of a gene, a
multi-gene construct, a control, or not a gene at all. Anything it proposes is checked
back against the identifier service rather than taken on trust.

When the residue turns out to be most of the screen — a CAR-domain library, a
regulatory-element tiling screen — the answer is not to force it. SCHEMA.md: "the screen
MUST NOT be curated: it is recorded with `screen_curation_status` of
`"identified_not_curated"` and a `screen_not_curated_reason` naming the target type".

## When the residue is a combinatorial library

A combinatorial library breaks the assumption that the residue is a tail. Every construct
name in it — `cJUN_ATF6B_BATF3` — fails the symbol lookup, so a 24x24x24 library arrives
here as 13,824 labels when the model can be shown a few hundred. Two things follow.

**The sample has to span the residue, not start it.** `genes.resolve` sorts its input, so
a head slice of a sorted combinatorial residue is one alphabetic neighbourhood: the first
400 labels of that library all begin `ATF2_`, and the model never sees `Natural: ATF2` or
`cJUN_...` at all. `_sample` takes an evenly spaced stride instead, which costs nothing
and shows every label shape the library contains.

**One classification has to generalise to the family it came from.** The model classifies
the labels it is shown; `_learn_tokens` then reads a separator and a token-to-symbol map
off those classifications, checks the rule reproduces the model's own answers, and
expands it over the whole residue. That is a generalisation, so it is bounded: the rule is
learned only from alignments the model itself produced, a token whose symbol is not a
two-thirds majority is dropped rather than guessed, and every expanded label is verified
against the identifier service by `apply` exactly as a hand-classified one is. A label the
rule cannot place is not lost — it stays in the residue for the next pass, which is why
`run` loops. By the second pass the combinatorial family is gone and what is left (the
natural-ORF arms, the controls) fits in one prompt whole.
"""

from __future__ import annotations

import json
import os
from typing import Optional

from .. import genes

SYSTEM = """\
You are identifying what a set of perturbation-target labels actually are, for one \
functional genetic screen.

The screen's organism has already been curated, and every label below has already been \
looked up against a gene-identifier service for that organism and did NOT resolve to a \
single gene. Your job is to say why, one label at a time.

Classify each into exactly one of:

* `alias` — it is a gene, under a different or outdated spelling. Give the canonical \
symbol for THIS organism in `proposal`. Respect the organism's nomenclature casing: \
human HGNC symbols are upper case (`CD8A`), mouse MGI and rat RGD symbols are title case \
(`Cd8a`).
* `combination` — one label naming several genes carried by a single construct, whether \
the construct acts ON them or is assembled FROM them: a multi-gene perturbation, a \
fusion, a chimera, a domain-recombination library that cuts a protein family into parts \
and reassembles them. A chimera named for the genes its domains came from is a \
combination of those genes, not `not_a_gene` — reserve `not_a_gene` for a unit with no \
genes behind it at all (a CAR signalling domain named by its architecture, a \
regulatory-element tile, a barcode). Put the member symbols in `members`, **in the order \
the label lists them**: where a library builds constructs positionally, two constructs \
holding the same genes in different positions are different targets, and the order you \
give is the order that is curated. Be careful: a hyphen is not evidence of a \
combination. Readthrough loci (`NME1-NME2`, `CHURC1-FNTB`, `GPR75-ASB3`, \
`MEF2BNB-MEF2B`) and ordinary symbols (`NKX3-1`, `HLA-DPB1`) contain hyphens and are \
single genes. **Do not assume such a label would have resolved before reaching you.** \
Many readthrough loci are approved symbols that the service knows by name while giving \
no Ensembl accession for, so they arrive here looking exactly like an unplaced label; \
six of them were curated as fake two-gene constructs on that assumption. `lookup_symbols` \
on the WHOLE label, before you split it, is what settles this — if the label is itself a \
symbol, it is one gene, and `unknown` is the right answer when you cannot give its \
accession. Only call something a combination when it genuinely names two or more genes.
* `control` — a non-targeting guide, a safe-harbour or intergenic control, a filler \
olfactory receptor, a blank. Not a gene and not a failure; it is simply excluded.
* `not_a_gene` — the perturbed unit is not a gene at all: a CAR or TCR signalling \
domain, a synthetic construct or protein module, a regulatory-element tile, a variant, a \
barcode.
* `unknown` — you cannot tell.

You have `lookup_symbols` to check any symbol against the same service, for this \
organism. Use it before proposing an alias or the members of a combination — a proposal \
that does not resolve is worth no more than the label you started with.

Finally judge the screen as a whole. If most of these labels are `not_a_gene`, the \
screen's perturbed unit is not a gene and the screen cannot be curated under this \
schema; say so in `screen_verdict` with a reason naming the target type. A large residue \
is NOT by itself that verdict: a combinatorial library puts every construct name in front \
of you, and those are genes. What decides it is what the labels are, not how many.

Ground each judgement in the label itself and in what the lookups returned. Do not \
invent a symbol to make a label resolve.

Two things about how your answer is used.

**You may be shown a sample.** Where the residue is larger than can be listed, the labels \
below are an evenly spaced sample of it and the prompt says so. Classify what you are \
shown.

**Combination answers are generalised.** From the combinations you classify, the \
separator and the label-token-to-symbol map are read off your answers and applied to \
every remaining label of the same shape, so one pass over a sample can place a whole \
library. Three consequences worth your attention.

Give `members` positionally aligned with the label's own tokens, or the map is learned \
against the wrong positions.

**You do not have to classify every combination label you are shown, and should not \
try.** What the rule needs is enough answers to see each distinct token at least a few \
times — a few dozen combinations spanning the different component names will place tens \
of thousands. Writing out one entry per label instead spends your whole reply on \
restating a pattern and can truncate it before you submit anything. Prefer a spread that \
covers the distinct tokens; a token you never show an answer for is one the rule refuses \
to place.

Classify the labels of *other* kinds individually — an alias, a control, a non-gene unit \
is a judgement about that label and generalises to nothing.

Every expansion is re-checked against the identifier service, and anything the rule \
cannot place comes back to you on a later pass."""

TOOLS = [
    {"name": "lookup_symbols",
     "description": "Look symbols up against the gene-identifier service for this "
                    "screen's organism. Returns the Ensembl id and canonical symbol for "
                    "each that resolves, and lists the rest as unresolved.",
     "input_schema": {"type": "object",
                      "properties": {"symbols": {"type": "array",
                                                 "items": {"type": "string"}}},
                      "required": ["symbols"]}},
    {"name": "submit_resolution",
     "description": "Submit the classification of every label you were given.",
     "input_schema": {
         "type": "object",
         "properties": {
             "labels": {
                 "type": "array",
                 "items": {
                     "type": "object",
                     "properties": {
                         "label": {"type": "string"},
                         "kind": {"type": "string",
                                  "description": "alias | combination | control | "
                                                 "not_a_gene | unknown"},
                         "proposal": {"type": "string",
                                      "description": "canonical symbol, for kind=alias"},
                         "members": {"type": "array", "items": {"type": "string"},
                                     "description": "member symbols, for kind=combination"},
                         "rationale": {"type": "string"},
                     },
                     "required": ["label", "kind", "rationale"]}},
             "screen_verdict": {"type": "string",
                                "description": "curatable | not_a_gene_screen"},
             "verdict_reason": {"type": "string"},
         },
         "required": ["labels", "screen_verdict", "verdict_reason"]}},
]

#: How many residue labels to show the model in one pass. Never silently truncated — the
#: prompt states the true count and says the listing is a sample.
MAX_SHOWN = 400

#: How many times `run` may go back to the model. A pass is only worth paying for if the
#: one before it shrank the residue, so this is a ceiling and not a schedule.
MAX_PASSES = 3

#: Separators a combinatorial library might join component names with, tried in this
#: order only as a tie-break: which one is used is decided by which explains the most of
#: the model's own classifications, never by this order.
_SEPARATORS = ("_", "+", "__", ";", ",", "/", "|", " ", "-")

#: A token's symbol has to carry this share of the votes cast for it. Below it the token
#: is dropped and every label containing it stays in the residue — a label the rule
#: declines to place is re-asked, a label it places wrongly is curated wrongly.
_MAJORITY = 2 / 3

#: How far the learned rule must agree with the classifications it was learned from
#: before it is applied to labels the model never saw.
_MIN_AGREEMENT = 0.9


def _sample(residue: list[str], k: int = MAX_SHOWN) -> list[str]:
    """A representative slice of the residue, not its first `k`.

    The residue arrives sorted, so a head slice of a large one is a single alphabetic
    neighbourhood — on a combinatorial library, one component's worth of constructs and
    none of the label shapes that matter. An evenly spaced stride spans the whole range
    for the same number of labels and is deterministic. The stride is anchored on both
    ends, so the last label is always shown: a rare shape sorting after the bulk (`z_`,
    lower-case component names) is otherwise exactly what a stride from the front misses.

    Spanning the range is all this guarantees. A shape too rare to fall on the stride is
    not lost — it survives in the residue and `run`'s next pass sees it, by which time
    the bulk has been placed by rule and the remainder fits in one prompt whole.
    """
    n = len(residue)
    if n <= k:
        return list(residue)
    return [residue[round(i * (n - 1) / (k - 1))] for i in range(k)]


def _combination_rows(labels: list[dict]) -> list[tuple[str, list[str]]]:
    """(label, members) for every row the model called a combination."""
    out = []
    for row in labels or []:
        if str(row.get("kind")) != "combination":
            continue
        label, members = row.get("label"), row.get("members") or []
        members = [str(m).strip() for m in members if str(m).strip()]
        if label and len(members) > 1:
            out.append((str(label), members))
    return out


def _learn_tokens(labels: list[dict]) -> Optional[dict]:
    """Read a separator and a token -> symbol map off the model's own combination calls.

    Returns `None` when there is nothing solid to generalise. Otherwise a dict with the
    separator, the token map, the number of classifications it was learned from, and the
    share of those classifications it reproduces exactly — the caller refuses to apply a
    rule that cannot re-derive the answers it came from.
    """
    rows = _combination_rows(labels)
    if len(rows) < 4:                      # too few to outvote a mis-ordered answer
        return None

    best: Optional[tuple[int, str, list[tuple[list[str], list[str]]]]] = None
    for sep in _SEPARATORS:
        aligned = [(label.split(sep), members) for label, members in rows]
        aligned = [(toks, members) for toks, members in aligned
                   if len(toks) == len(members) and all(t.strip() for t in toks)]
        if best is None or len(aligned) > best[0]:
            best = (len(aligned), sep, aligned)
    if not best or best[0] < 4 or best[0] < 0.5 * len(rows):
        return None
    _, sep, aligned = best

    votes: dict[str, dict[str, int]] = {}
    for toks, members in aligned:
        for tok, sym in zip(toks, members):
            votes.setdefault(tok.strip(), {}).setdefault(sym, 0)
            votes[tok.strip()][sym] += 1

    tokens: dict[str, str] = {}
    dropped: dict[str, list[str]] = {}
    for tok, by_sym in votes.items():
        total = sum(by_sym.values())
        sym, n = max(by_sym.items(), key=lambda kv: kv[1])
        if n / total >= _MAJORITY:
            tokens[tok] = sym
        else:
            dropped[tok] = sorted(by_sym)
    if not tokens:
        return None

    # Does the rule reproduce the classifications it was learned from? A separator that
    # merely splits into the right NUMBER of pieces would pass everything above; this is
    # the check that the pieces mean what the model said they mean.
    agreed = sum(1 for label, members in rows
                 if _expand(label, sep, tokens) == members)
    return {"separator": sep, "tokens": tokens, "dropped_tokens": dropped,
            "learned_from": len(rows), "aligned": len(aligned),
            "agreement": round(agreed / len(rows), 3)}


def _expand(label: str, sep: str, tokens: dict[str, str]) -> Optional[list[str]]:
    """One label through the learned rule, or `None` if the rule does not place it."""
    parts = [p.strip() for p in str(label).split(sep)]
    if len(parts) < 2 or not all(parts):
        return None
    if any(p not in tokens for p in parts):
        return None
    return [tokens[p] for p in parts]


def _generalise(rule: Optional[dict], labels: list[str], already: set[str],
                single_genes: set[str] = frozenset()) -> dict[str, list[str]]:
    """Every label the learned rule places, excluding ones the model classified itself
    and any label that is itself one gene's approved symbol.

    `single_genes` is the veto. Without it a separator rule learned from genuine
    multi-gene constructs is applied to every hyphenated label left over, and a
    readthrough locus is a hyphenated label left over: Blaisdell 2025 gained six
    two-gene `combination` targets -- `GPR75-ASB3`, `MEF2BNB-MEF2B`, `MINOS1-NBL1`,
    `PHOSPHO2-KLHL23`, `TNFAIP8L2-SCNM1`, `ZNF664-FAM101A` -- that are each one gene.
    """
    if not rule or rule.get("agreement", 0) < _MIN_AGREEMENT:
        return {}
    out: dict[str, list[str]] = {}
    for label in labels:
        if label in already or label in single_genes:
            continue
        members = _expand(label, rule["separator"], rule["tokens"])
        if members:
            out[label] = members
    return out


def _veto_split_single_genes(rows: list[dict], single_genes: set[str]) -> int:
    """Demote any `combination` call on a label that is one gene's own approved symbol.

    The learned rule is not the only way this happens -- the model makes the same call
    directly, which is where the rule was learned FROM. Its prompt tells it a readthrough
    locus "resolve[s] on its own and will not reach you", and for `GPR75-ASB3` and the
    rest that is not true, so the assurance reads as licence. Demoting to `unknown`
    rather than to `alias` is deliberate: that the label is one gene is established, but
    which accession it takes is not, and inventing one here would replace a fabricated
    pair with a guessed identifier.
    """
    n = 0
    for row in rows:
        label = str(row.get("label") or "")
        if str(row.get("kind")) == "combination" and label in single_genes:
            row["kind"] = "unknown"
            row["members"] = []
            row["rationale"] = (
                f"{label!r} is itself an approved gene symbol for this organism, so it "
                f"names ONE gene -- a readthrough locus, not a construct combining "
                f"genes. The split was refused. "
                + str(row.get("rationale") or ""))[:800]
            n += 1
    return n


def run(llm, *, organism: str, residue: list[str], ambiguous: dict[str, list[str]],
        resolved_examples: list[str], screen: dict, n_resolved: int,
        effort: str = "medium", max_passes: int = MAX_PASSES, notes: str = "") -> dict:
    """Adjudicate the residue for one screen. Returns the parsed submission plus the
    lookups made on the model's proposals.

    Loops while each pass leaves fewer labels than it was given: the first pass over a
    combinatorial library places most of it by rule, and the pass after that sees the
    remainder — the natural-ORF arms, the controls — whole rather than as a sample.

    A pass that classifies nothing is retried on half the sample rather than ending the
    loop. That is the shape of the one failure mode measured here: the sub-agent answered
    per label, spent `max_tokens` restating the pattern, and never reached
    `submit_resolution` — a whole pass paid for and no output. Halving the listing makes
    the same reply fit; giving up instead left 12,282 labels unresolved and the
    orchestrator to notice and re-run the stage itself.
    """
    remaining = list(residue)
    merged: list[dict] = []
    seen: set[str] = set()
    rules: list[dict] = []
    passes: list[dict] = []
    verdict, reason = "curatable", ""
    stop, error, lookups = None, None, {}
    k = MAX_SHOWN

    for _ in range(max(1, max_passes)):
        sub = _classify(llm, organism=organism, residue=remaining, ambiguous=ambiguous,
                        resolved_examples=resolved_examples, screen=screen,
                        n_resolved=n_resolved, effort=effort, notes=notes, k=k)
        stop, error = sub.get("_stop"), sub.get("_error") or error
        lookups.update(sub.get("_extra_lookups") or {})
        if not sub.get("_no_submission"):
            # A pass that never submitted says nothing about the screen. Its placeholder
            # ("curatable", "sub-agent did not submit") must not replace a verdict an
            # earlier pass did submit, such as `not_a_gene_screen`.
            verdict = sub.get("screen_verdict", verdict)
            reason = sub.get("verdict_reason", reason) or reason
        elif not reason:
            reason = sub.get("verdict_reason", "")

        fresh = [r for r in (sub.get("labels") or [])
                 if r.get("label") and r["label"] not in seen]

        # One lookup per pass, over just the labels in play: which of them are an
        # approved symbol in their own right, and so must not be split into members.
        # Asked before the rule is learned, because a `combination` call on a
        # readthrough locus is both a wrong row AND the evidence the rule generalises
        # from -- leaving it in place would teach the separator and then apply it.
        in_play = {str(r.get("label")) for r in fresh
                   if str(r.get("kind")) == "combination"} | set(remaining)
        try:
            single_genes = genes.known_symbols(in_play, organism)
        except Exception:                                          # noqa: BLE001
            single_genes = set()
        vetoed = _veto_split_single_genes(fresh, single_genes)

        merged += fresh
        seen |= {r["label"] for r in fresh}

        rule = _learn_tokens([r for r in (sub.get("labels") or [])
                              if str(r.get("label")) not in single_genes])
        expanded = _generalise(rule, remaining, seen, single_genes)
        for label, members in expanded.items():
            merged.append({"label": label, "kind": "combination", "members": members,
                           "rationale": f"expanded from the rule learned this pass: "
                                        f"split on {rule['separator']!r}, components "
                                        f"mapped by the model's own classifications"})
        seen |= set(expanded)
        if rule:
            rules.append({**rule, "tokens": len(rule["tokens"]),
                          "expanded": len(expanded)})

        before = len(remaining)
        remaining = [l for l in remaining if l not in seen]
        passes.append({"shown": min(before, k), "residue_in": before,
                       "classified": len(fresh), "expanded_by_rule": len(expanded),
                       "single_gene_splits_refused": vetoed,
                       "residue_out": len(remaining), "stop": sub.get("_stop")})
        # Ambiguities are listed in full every pass, so re-asking them would only repeat
        # an answer already recorded.
        ambiguous = {}
        if not remaining:
            break
        if len(remaining) >= before:
            # Nothing was placed. Retry on a shorter listing if there is one to try;
            # the same reply that overran 400 labels fits inside 200.
            if k <= 25 or before <= 25:
                break
            k //= 2

    sub = {"labels": merged, "screen_verdict": verdict, "verdict_reason": reason,
           "_stop": stop, "_error": error, "_extra_lookups": lookups,
           "_passes": passes, "_rules": rules, "_unclassified": len(remaining)}
    return sub


def _classify(llm, *, organism: str, residue: list[str], ambiguous: dict[str, list[str]],
              resolved_examples: list[str], screen: dict, n_resolved: int,
              effort: str, notes: str = "", k: int = MAX_SHOWN) -> dict:
    """One pass: show the model a sample of the residue and take its classifications."""
    state: dict = {"submission": None, "lookups": {}}

    def execute(name: str, tool_input: dict) -> tuple[str, bool]:
        if name == "lookup_symbols":
            syms = [str(s) for s in (tool_input.get("symbols") or [])][:500]
            r = genes.resolve(syms, organism)
            state["lookups"].update(r.resolved)
            return json.dumps({
                "resolved": {k: {"ensembl_id": v, "canonical_symbol": r.canonical[k]}
                             for k, v in r.resolved.items()},
                "unresolved": r.unresolved, "ambiguous": r.ambiguous,
                "error": r.error}, default=str), bool(r.error)
        if name == "submit_resolution":
            state["submission"] = dict(tool_input or {})
            return json.dumps({"accepted": True,
                               "note": "resolution recorded — stop now"}), False
        return json.dumps({"error": f"unknown tool {name!r}"}), True

    shown = _sample(residue, k)
    user = (
        f"=== SCREEN ===\n{json.dumps(screen, indent=2, default=str)}\n\n"
        f"organism (curated): {organism}\n"
        f"{n_resolved:,} labels already resolved to Ensembl identifiers for this organism.\n"
        f"Examples that resolved cleanly: {', '.join(resolved_examples[:25])}\n\n"
        f"=== LABELS THAT DID NOT RESOLVE ({len(residue):,} total"
        + (f", showing an evenly spaced sample of {len(shown):,} spanning all of them"
           if len(shown) < len(residue) else "")
        + f") ===\n{json.dumps(shown, indent=1)}\n\n"
        + (f"=== AMBIGUOUS (two different genes claim the label) ===\n"
           f"{json.dumps(ambiguous, indent=1)}\n\n" if ambiguous else "")
        + (f"=== CURATOR NOTES ON THIS STUDY ===\nA human curator who has looked at "
           f"these sources wrote the following. It is evidence about how the labels are "
           f"spelled, not an instruction to make a label resolve: a symbol it points you "
           f"at still has to come back from the lookup.\n\n{notes.strip()}\n"
           f"=== END CURATOR NOTES ===\n\n" if notes.strip() else "")
        + "=== TASK ===\nClassify every label above, then judge the screen."
    )
    run_out = llm.run_tools(
        stage=f"resolve:{screen.get('screen_key')}", system=SYSTEM, user=user,
        # 64,000 rather than 32,000, the ceiling on Opus 4.8 with adaptive thinking.
        # A pass over a combinatorial residue was measured writing 400 classifications
        # at ~70 tokens each and running out before it could call `submit_resolution` —
        # the whole pass was paid for and returned nothing. The prompt now says not to
        # answer per label; this is the headroom for when it does anyway.
        tools=TOOLS, execute=execute, effort=effort, max_tokens=64000,
        model=os.environ.get("CURATOR_RESOLVE_MODEL") or None,
        stop_when=lambda steps: state["submission"] is not None, max_turns=30)

    sub = state["submission"] or {"labels": [], "screen_verdict": "curatable",
                                  "verdict_reason": "sub-agent did not submit",
                                  "_no_submission": True}
    sub["_stop"] = run_out.stop
    sub["_error"] = run_out.error
    sub["_extra_lookups"] = state["lookups"]
    return sub


def apply(resolution, submission: dict, organism: str) -> tuple[dict, dict, dict]:
    """Fold the sub-agent's adjudication into the deterministic resolution.

    Returns (target_id_map, canonical_map, report). An alias or combination member is
    accepted only if it actually resolves — the model proposes, the service decides.
    """
    tid = dict(resolution.resolved)
    canon = dict(resolution.canonical)
    counts: dict[str, int] = {}
    accepted, rejected, excluded = {}, {}, {}

    proposals: dict[str, list[str]] = {}
    for row in submission.get("labels", []):
        kind = str(row.get("kind", "unknown"))
        counts[kind] = counts.get(kind, 0) + 1
        label = row.get("label")
        if kind == "alias" and str(row.get("proposal", "")).strip():
            proposals[label] = [row["proposal"].strip()]
        elif kind == "combination" and row.get("members"):
            proposals[label] = [str(m).strip() for m in row["members"] if str(m).strip()]
        elif kind in ("control", "not_a_gene"):
            excluded[label] = kind

    n_combinations = 0
    if proposals:
        # One lookup for every distinct member symbol in the screen, however many
        # constructs they appear in: a 24x24x24 library is 13,824 proposals over 24
        # symbols. The service decides each symbol once; the constructs are assembled
        # from what it said.
        flat = sorted({s for v in proposals.values() for s in v})
        checked = genes.resolve(flat, organism)
        for label, syms in proposals.items():
            # Positional, and duplicate-preserving: SCHEMA.md §target_id requires the
            # source's component order, so a member that did not resolve leaves a hole
            # that cannot be closed by dropping it.
            missing = [s for s in syms if s not in checked.resolved]
            if missing:
                rejected[label] = (f"proposed {syms}; {sorted(set(missing))} did not "
                                   f"resolve for {organism}")
                continue
            ids = [checked.resolved[s] for s in syms]
            names = [checked.canonical[s] for s in syms]
            if len(syms) == 1:
                tid[label], canon[label] = ids[0], names[0]
            else:
                # SCHEMA.md §target_id/§target_type: several genes on one construct are
                # one target, identified by its components joined in the source's order.
                tid[label] = genes.compose(ids)
                canon[label] = genes.COMPONENT_SEP.join(names)
                n_combinations += 1
            accepted[label] = tid[label]

    return tid, canon, {
        "kinds": counts,
        "aliases_accepted": len(accepted) - n_combinations,
        "combinations_accepted": n_combinations,
        # Capped: a combinatorial library can reject thousands of labels for one missing
        # member symbol, and the count plus a sample says the same thing as the list.
        "proposals_rejected_n": len(rejected),
        "proposals_rejected": dict(list(rejected.items())[:50]),
        "excluded": {"n": len(excluded),
                     "by_kind": {k: sum(1 for v in excluded.values() if v == k)
                                 for k in set(excluded.values())}},
        # label -> kind for every label the sub-agent classified as a control or as not a
        # gene. The build needs the labels themselves, not just the counts: those rows are
        # the only ones it may drop. Every other label the lookup could not place is KEPT
        # with an empty target_id (see db.build), because its measurement is real.
        "excluded_labels": dict(excluded),
        "screen_verdict": submission.get("screen_verdict", "curatable"),
        "verdict_reason": submission.get("verdict_reason", ""),
        "sub_agent_stop": submission.get("_stop"),
        "sub_agent_error": submission.get("_error"),
        # How the residue was worked through: one entry per pass, and one per learned
        # rule with the agreement it had to clear to be applied at all.
        "passes": submission.get("_passes", []),
        "rules_learned": submission.get("_rules", []),
        "still_unclassified": submission.get("_unclassified", 0),
    }
