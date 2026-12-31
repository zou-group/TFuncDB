"""Compare two discovery runs (e.g. deterministic baseline vs deterministic + LLM).

Reads the artifacts each run already writes (run_<id>.json, candidates_<id>.jsonl,
queries_<id>.json, logs/llm_<id>.jsonl) and computes the metrics needed to demonstrate the
value the LLM layer adds: net-new studies, recall against a gold set, top-N overlap, and LLM
token cost. All functions operate on plain dicts so they are unit-testable without files.
"""

from __future__ import annotations

import html
import json
import re
import statistics
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

from .normalization import normalize_doi, normalize_pmcid, normalize_pmid, title_key

_DOI_IN_TEXT = re.compile(r"10\.\d{4,9}/[^\s?#\"<>]+", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")


# --------------------------------------------------------------------------------------
# Identity helpers
# --------------------------------------------------------------------------------------
def id_tags(doi: Any = None, pmid: Any = None, pmcid: Any = None) -> set[str]:
    """Namespaced, normalized identifier tags for cross-run / gold matching."""
    tags: set[str] = set()
    d = normalize_doi(doi if isinstance(doi, str) else (str(doi) if doi else None))
    p = normalize_pmid(pmid)
    c = normalize_pmcid(pmcid if isinstance(pmcid, str) else (str(pmcid) if pmcid else None))
    if d:
        tags.add(f"doi:{d}")
    if p:
        tags.add(f"pmid:{p}")
    if c:
        tags.add(f"pmcid:{c}")
    return tags


def title_tag(title: Any) -> Optional[str]:
    """A normalized title tag (HTML-unescaped, tag-stripped, alnum-lowercased).

    Lets a gold study match a candidate by exact normalized title when no shared id exists
    (e.g. publisher links that carry no DOI/PMID).
    """
    if not title:
        return None
    text = _TAG_RE.sub(" ", html.unescape(str(title)))
    key = title_key(text)
    return f"title:{key}" if key else None


def _cand_tags(cand: dict) -> set[str]:
    tags = id_tags(cand.get("doi"), cand.get("pmid"), cand.get("pmcid"))
    tt = title_tag(cand.get("title"))
    if tt:
        tags.add(tt)
    return tags


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
@dataclass
class RunArtifacts:
    run_id: str
    meta: dict = field(default_factory=dict)
    candidates: list[dict] = field(default_factory=list)
    queries: list[dict] = field(default_factory=list)
    llm_events: list[dict] = field(default_factory=list)

    @property
    def generated_query_ids(self) -> set[str]:
        return {q["query_id"] for q in self.queries if q.get("origin") == "generated"}


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_run(outputs_dir: Path, run_id: str) -> RunArtifacts:
    """Load a finished run's artifacts from ``outputs_dir`` (the package ``outputs/`` dir)."""
    outputs_dir = Path(outputs_dir)
    meta_path = outputs_dir / "reports" / f"run_{run_id}.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No run found for id {run_id!r} (expected {meta_path})")
    return RunArtifacts(
        run_id=run_id,
        meta=_read_json(meta_path),
        candidates=_read_jsonl(outputs_dir / "candidates" / f"candidates_{run_id}.jsonl"),
        queries=_read_json(outputs_dir / "reports" / f"queries_{run_id}.json"),
        llm_events=_read_jsonl(outputs_dir / "logs" / f"llm_{run_id}.jsonl"),
    )


def load_gold(path: Path) -> list[set[str]]:
    """Load a gold-positive set as a list of *studies*, each a set of matchable tags.

    Per-study (not a flat tag set) so a paper carrying several identifiers — or an id *and* a
    title — counts once. Supported inputs:

    - Directory: each ``*.yaml`` becomes one study (doi/pmid/pmcid + title/reference values);
      studies sharing any tag are merged (handles multiple ``screens/*.yaml`` from one paper).
    - ``.json``: a list of ``{doi,pmid,pmcid,title,...}`` objects (or bare id strings).
    - ``.txt``/``.csv``: one identifier per line (DOI vs PMID auto-detected).
    """
    path = Path(path)
    studies: list[set[str]] = []
    if path.is_dir():
        for yml in sorted(path.glob("*.yaml")):
            try:
                data = yaml.safe_load(yml.read_text(encoding="utf-8"))
            except yaml.YAMLError:
                continue
            tags: set[str] = set()
            _collect_study_tags(data, tags)
            if tags:
                studies.append(tags)
    elif path.suffix == ".json":
        data = _read_json(path)
        for item in data if isinstance(data, list) else [data]:
            tags = set()
            if isinstance(item, dict):
                _collect_study_tags(item, tags)
            elif isinstance(item, str):
                tags |= _tags_from_token(item)
            if tags:
                studies.append(tags)
    else:
        for line in path.read_text(encoding="utf-8").splitlines():
            tok = line.strip().strip(",").strip('"')
            if tok:
                tags = _tags_from_token(tok)
                if tags:
                    studies.append(tags)
    return _merge_studies(studies)


def _tags_from_token(tok: str) -> set[str]:
    """Tags from a bare identifier line (a DOI/URL or a PMID)."""
    m = _DOI_IN_TEXT.search(tok)
    if m:
        return id_tags(doi=m.group(0).rstrip(")."))
    if "10." in tok or "/" in tok:
        return id_tags(doi=tok)
    return id_tags(pmid=tok)


def _collect_study_tags(node: Any, tags: set[str]) -> None:
    """Recursively collect a single study's doi/pmid/pmcid + title tags from nested data."""
    if isinstance(node, dict):
        for key, value in node.items():
            kl = str(key).lower()
            if isinstance(value, (str, int)):
                if "doi" in kl:
                    tags |= id_tags(doi=value)
                elif "pmcid" in kl or "pmc" in kl:
                    tags |= id_tags(pmcid=value)
                elif "pmid" in kl or "pubmed" in kl:
                    tags |= id_tags(pmid=value)
                elif "title" in kl or "reference" in kl:
                    tt = title_tag(value)
                    if tt:
                        tags.add(tt)
            else:
                _collect_study_tags(value, tags)
    elif isinstance(node, list):
        for item in node:
            _collect_study_tags(item, tags)


def _merge_studies(studies: list[set[str]]) -> list[set[str]]:
    """Union studies that share any tag, so duplicates (same paper, two rows) count once."""
    parent = list(range(len(studies)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner: dict[str, int] = {}
    for i, tags in enumerate(studies):
        for t in tags:
            if t in owner:
                ra, rb = find(i), find(owner[t])
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            else:
                owner[t] = i
    merged: dict[int, set[str]] = {}
    for i in range(len(studies)):
        merged.setdefault(find(i), set()).update(studies[i])
    return list(merged.values())


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def _run_duration(meta: dict) -> Optional[float]:
    """Wall-clock seconds for a run, from its metadata (None if unavailable / not captured)."""
    try:
        from datetime import datetime
        st = datetime.fromisoformat(meta["started_at"])
        fn = datetime.fromisoformat(meta["finished_at"])
        d = (fn - st).total_seconds()
        return d if d > 0 else None
    except Exception:  # noqa: BLE001
        return None


def priority_counts(candidates: Iterable[dict]) -> dict[str, int]:
    counts = {"high": 0, "medium": 0, "low": 0}
    for c in candidates:
        counts[c.get("priority", "low")] = counts.get(c.get("priority", "low"), 0) + 1
    return counts


def classify_llm_candidates(
    candidates: Iterable[dict], generated_query_ids: set[str]
) -> tuple[set[str], set[str]]:
    """Return (assisted_ids, only_ids).

    ``assisted`` = candidate found by at least one generated query.
    ``only`` = candidate found *exclusively* via generated queries (would be missed without LLM).
    """
    assisted, only = set(), set()
    for c in candidates:
        qids = set(c.get("query_ids", []))
        if not qids:
            continue
        if qids & generated_query_ids:
            assisted.add(c["candidate_id"])
        if qids <= generated_query_ids:
            only.add(c["candidate_id"])
    return assisted, only


def rank_top_n(candidates: list[dict], n: int) -> list[dict]:
    """Top-N candidates by descending relevance score (stable tie-break on candidate_id)."""
    ordered = sorted(
        candidates,
        key=lambda c: (-float(c.get("relevance_score", 0.0)), c.get("candidate_id", "")),
    )
    return ordered[:n] if n else ordered


_FUZZY_MIN_LEN = 20  # only fuzzy-match reasonably long normalized titles (avoid short collisions)


def recall_against_gold(
    candidates: list[dict], gold: list[set[str]], top_n: int,
    fuzzy_title: Optional[float] = None,
) -> dict[str, Any]:
    """How many gold-positive *studies* a run recovered, and *where they rank*.

    All metrics are recall/rank based (no precision/F1) — precision is undefined here because
    the gold set is an incomplete sample of true positives, so a "false positive" can't be
    identified. ``fuzzy_title`` (e.g. 0.92) adds a title-similarity fallback for gold studies
    not matched by id/exact-title.
    """
    ranked = rank_top_n(candidates, 0)  # full candidate list sorted by score (best first)
    rank_of_tag: dict[str, int] = {}
    cand_titles: list[tuple[str, int]] = []
    for i, c in enumerate(ranked):
        for t in _cand_tags(c):
            rank_of_tag.setdefault(t, i)  # first occurrence = best rank for that identifier
        if fuzzy_title:
            tt = title_tag(c.get("title"))
            if tt and len(tt) - 6 >= _FUZZY_MIN_LEN:
                cand_titles.append((tt[6:], i))

    ranks: list[int] = []
    for study in gold:
        best: Optional[int] = None
        for t in study:
            if t in rank_of_tag:
                best = rank_of_tag[t] if best is None else min(best, rank_of_tag[t])
        if best is None and fuzzy_title:
            gold_keys = [t[6:] for t in study if t.startswith("title:") and len(t) - 6 >= _FUZZY_MIN_LEN]
            for gk in gold_keys:
                for ck, i in cand_titles:
                    if SequenceMatcher(None, gk, ck).ratio() >= fuzzy_title:
                        best = i if best is None else min(best, i)
        if best is not None:
            ranks.append(best)

    total = len(gold)
    found = len(ranks)

    def recall_at(k: int) -> float:
        return (sum(1 for r in ranks if r < k) / total) if total else 0.0

    return {
        "gold_total": total,
        "found": found,
        "found_in_top_n": sum(1 for r in ranks if r < top_n),
        "recall": (found / total) if total else 0.0,
        "recall_at_n": recall_at(top_n),
        "recall_at_100": recall_at(100),
        "median_rank": int(statistics.median(ranks)) if ranks else None,
    }


# Default API pricing, USD per 1M tokens (input, output). Source: claude-api skill, 2026-06.
_MODEL_PRICING: dict[str, tuple[float, float]] = {
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
}


def _price_for(model: str) -> Optional[tuple[float, float]]:
    for key, price in _MODEL_PRICING.items():
        if model.startswith(key):
            return price
    return None


def summarize_llm_cost(
    events: list[dict],
    input_usd_per_mtok: Optional[float] = None,
    output_usd_per_mtok: Optional[float] = None,
) -> dict[str, Any]:
    """Summarize LLM token usage from logged ``llm_call`` events, grouped by model.

    Each event logs the *cumulative* usage of one client at call time. A single run can use
    more than one model (e.g. Opus for query expansion + Haiku/Sonnet for the rerank), and each
    model is a distinct client, so totals are the per-model max summed across models — not a
    single global max (which would undercount multi-model runs). USD is priced per model from
    the default table unless an explicit flat ``input/output_usd_per_mtok`` override is given.
    """
    by_model: dict[str, dict[str, int]] = {}
    for e in events:
        model = str(e.get("model", ""))
        u = e.get("usage", {}) or {}
        cur = by_model.setdefault(model, {"input": 0, "output": 0, "calls": 0})
        cur["input"] = max(cur["input"], int(u.get("input_tokens", 0)))
        cur["output"] = max(cur["output"], int(u.get("output_tokens", 0)))
        cur["calls"] = max(cur["calls"], int(u.get("calls", 0)))

    in_tok = sum(m["input"] for m in by_model.values())
    out_tok = sum(m["output"] for m in by_model.values())
    calls = sum(m["calls"] for m in by_model.values())
    cache_hits = sum(1 for e in events if e.get("cache_hit"))
    out: dict[str, Any] = {
        "calls": calls,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cache_hits": cache_hits,
        "n_events": len(events),
    }

    per_model: dict[str, Any] = {}
    total_usd = 0.0
    have_cost = False
    for model, m in by_model.items():
        if input_usd_per_mtok is not None and output_usd_per_mtok is not None:
            price: Optional[tuple[float, float]] = (input_usd_per_mtok, output_usd_per_mtok)
        else:
            price = _price_for(model)
        entry: dict[str, Any] = {"input_tokens": m["input"], "output_tokens": m["output"]}
        if price is not None:
            cost = m["input"] / 1e6 * price[0] + m["output"] / 1e6 * price[1]
            entry["estimated_usd"] = round(cost, 4)
            total_usd += cost
            have_cost = True
        per_model[model] = entry
    if by_model:
        out["by_model"] = per_model
    if have_cost:
        out["estimated_usd"] = round(total_usd, 4)
    return out


def _study_brief(c: dict) -> dict[str, Any]:
    return {
        "candidate_id": c["candidate_id"],
        "title": c.get("title"),
        "identifier": c.get("doi") or c.get("pmid") or c["candidate_id"],
        "score": c.get("relevance_score"),
        "priority": c.get("priority"),
    }


def compare_runs(
    run_a: RunArtifacts,
    run_b: RunArtifacts,
    *,
    top_n: int = 10,
    gold: Optional[list[set[str]]] = None,
    fuzzy_title: Optional[float] = None,
    input_usd_per_mtok: Optional[float] = None,
    output_usd_per_mtok: Optional[float] = None,
) -> dict[str, Any]:
    """Compare run A (baseline) against run B (typically baseline + LLM)."""
    a_by_id = {c["candidate_id"]: c for c in run_a.candidates}
    b_by_id = {c["candidate_id"]: c for c in run_b.candidates}

    net_new_ids = set(b_by_id) - set(a_by_id)
    assisted, only = classify_llm_candidates(run_b.candidates, run_b.generated_query_ids)

    top_a = rank_top_n(run_a.candidates, top_n)
    top_b = rank_top_n(run_b.candidates, top_n)
    top_a_ids = {c["candidate_id"] for c in top_a}
    top_b_ids = {c["candidate_id"] for c in top_b}

    report: dict[str, Any] = {
        "run_a": run_a.run_id,
        "run_b": run_b.run_id,
        "coverage": {
            "a": {"n_candidates": len(run_a.candidates), **priority_counts(run_a.candidates)},
            "b": {"n_candidates": len(run_b.candidates), **priority_counts(run_b.candidates)},
        },
        "net_new": {
            "count": len(net_new_ids),
            "studies": sorted(
                (_study_brief(b_by_id[i]) for i in net_new_ids),
                key=lambda s: (-(s["score"] or 0), s["candidate_id"]),
            ),
        },
        "llm_attribution": {
            "n_generated_queries": len(run_b.generated_query_ids),
            "assisted": len(assisted),
            "only": len(only),
        },
        "top_n": {
            "n": top_n,
            "overlap": len(top_a_ids & top_b_ids),
            "new_in_b": [_study_brief(c) for c in top_b if c["candidate_id"] not in top_a_ids],
        },
        "cost": summarize_llm_cost(run_b.llm_events, input_usd_per_mtok, output_usd_per_mtok),
    }
    if gold is not None:
        report["recall"] = {
            "a": recall_against_gold(run_a.candidates, gold, top_n, fuzzy_title),
            "b": recall_against_gold(run_b.candidates, gold, top_n, fuzzy_title),
        }
    return report


def compare_arms(
    arms: list[tuple[str, RunArtifacts]],
    *,
    baseline_label: str,
    top_n: int = 25,
    gold: Optional[list[set[str]]] = None,
    fuzzy_title: Optional[float] = None,
    input_usd_per_mtok: Optional[float] = None,
    output_usd_per_mtok: Optional[float] = None,
) -> dict[str, Any]:
    """Compare N arms (e.g. deterministic / +LLM / +LLM+ICL) against a shared baseline + gold."""
    by_label = dict(arms)
    base_ids = {c["candidate_id"] for c in by_label[baseline_label].candidates}

    rows: list[dict[str, Any]] = []
    for label, run in arms:
        ids = {c["candidate_id"] for c in run.candidates}
        _, only = classify_llm_candidates(run.candidates, run.generated_query_ids)
        row: dict[str, Any] = {
            "label": label,
            "run_id": run.run_id,
            "n_candidates": len(run.candidates),
            **priority_counts(run.candidates),
            "generated_queries": len(run.generated_query_ids),
            "llm_only": len(only),
            "net_new_vs_baseline": len(ids - base_ids),
            "duration_s": _run_duration(run.meta),
            "cost": summarize_llm_cost(run.llm_events, input_usd_per_mtok, output_usd_per_mtok),
        }
        if gold is not None:
            row["recall"] = recall_against_gold(run.candidates, gold, top_n, fuzzy_title)
        rows.append(row)

    return {
        "baseline": baseline_label,
        "top_n": top_n,
        "gold_total": len(gold) if gold is not None else 0,
        "arms": rows,
    }


def render_arms_markdown(report: dict[str, Any]) -> str:
    rows = report["arms"]
    n = report["top_n"]
    has_gold = report["gold_total"] > 0
    lines = [
        "# Discovery benchmark: deterministic vs LLM vs LLM+ICL",
        "",
        f"- Baseline arm: **{report['baseline']}**",
    ]
    if has_gold:
        lines.append(f"- Gold-positive studies: **{report['gold_total']}**")
    lines += [
        "",
        "| arm | candidates | high | net-new vs baseline | LLM-only finds | gen. queries |"
        + (" recall | R@%d | R@100 | median rank |" % n if has_gold else "")
        + " wall (s) | LLM tokens (in/out) | est. USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"
        + (" ---: | ---: | ---: | ---: |" if has_gold else "")
        + " ---: | ---: | ---: |",
    ]
    for r in rows:
        cells = [
            r["label"],
            str(r["n_candidates"]),
            str(r["high"]),
            f"+{r['net_new_vs_baseline']}",
            str(r["llm_only"]),
            str(r["generated_queries"]),
        ]
        if has_gold:
            rec = r["recall"]
            mr = rec["median_rank"]
            cells += [f"{rec['recall']:.1%}", f"{rec['recall_at_n']:.1%}",
                      f"{rec['recall_at_100']:.1%}", "—" if mr is None else str(mr)]
        dur = r.get("duration_s")
        cells.append("—" if dur is None else f"{dur:.0f}")
        c = r["cost"]
        cells.append(f"{c['input_tokens']:,}/{c['output_tokens']:,}")
        usd = c.get("estimated_usd")
        cells.append("—" if usd is None else f"${usd:.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    if has_gold:
        lines += [
            f"_recall = gold found anywhere / {report['gold_total']}; R@{n}/R@100 = gold found "
            f"within the top-{n}/top-100 ranked candidates; median rank = median position of "
            "found gold papers (lower is better). No precision/F1: with an incomplete gold set a "
            "false positive can't be defined, so only recall/rank metrics are meaningful._",
            "",
        ]
    # Per-model cost breakdown — rerank arms spend on two models (e.g. Opus expansion + the
    # rerank model), so show where each arm's USD went.
    if any(r["cost"].get("by_model") for r in rows):
        lines.append("## Cost by model")
        lines.append("")
        for r in rows:
            bm = r["cost"].get("by_model") or {}
            if not bm:
                continue
            parts = []
            for model, m in bm.items():
                usd = m.get("estimated_usd")
                tag = f"${usd:.4f}" if usd is not None else "n/a"
                parts.append(f"{model or '(unknown)'} {m['input_tokens']:,}/{m['output_tokens']:,} → {tag}")
            lines.append(f"- **{r['label']}**: " + "; ".join(parts))
        lines.append("")
    lines.append("Run ids: " + ", ".join(f"{r['label']}=`{r['run_id']}`" for r in rows))
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------
def render_compare_markdown(report: dict[str, Any]) -> str:
    cov = report["coverage"]
    nn = report["net_new"]
    attr = report["llm_attribution"]
    tn = report["top_n"]
    cost = report["cost"]
    lines = [
        f"# Comparison: run {report['run_a']} (A) vs {report['run_b']} (B)",
        "",
        "## Coverage",
        "| metric | A | B | Δ |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in ("n_candidates", "high", "medium", "low"):
        a, b = cov["a"][key], cov["b"][key]
        lines.append(f"| {key} | {a} | {b} | {b - a:+d} |")
    lines += [
        "",
        "## LLM lift (net-new in B)",
        f"- New candidate studies in B not in A: **{nn['count']}**",
        f"- Generated queries in B: {attr['n_generated_queries']}",
        f"- Candidates assisted by ≥1 generated query: **{attr['assisted']}**",
        f"- Candidates found *only* via generated queries: **{attr['only']}**",
        "",
    ]
    if nn["studies"]:
        lines.append("Top net-new studies:")
        for s in nn["studies"][:15]:
            title = s["title"] or "(no title)"
            score = s["score"] if s["score"] is not None else 0.0
            lines.append(f"- **{score:.1f}** [{s['priority']}] {title} — `{s['identifier']}`")
        lines.append("")
    lines += [
        f"## Top-{tn['n']} overlap",
        f"- Shared between A and B top-{tn['n']}: **{tn['overlap']} / {tn['n']}**",
    ]
    if tn["new_in_b"]:
        lines.append(f"- New entries in B's top-{tn['n']}:")
        for s in tn["new_in_b"]:
            title = s["title"] or "(no title)"
            lines.append(f"  - {title} — `{s['identifier']}`")
    lines.append("")
    if "recall" in report:
        ra, rb = report["recall"]["a"], report["recall"]["b"]
        k = tn["n"]
        lines += [
            "## Recall vs gold set",
            f"- Gold-positive studies: {ra['gold_total']}",
            "| metric | A | B |",
            "| --- | ---: | ---: |",
            f"| recall (all) | {ra['recall']:.1%} | {rb['recall']:.1%} |",
            f"| found (all) | {ra['found']} | {rb['found']} |",
            f"| recall@{k} | {ra['recall_at_n']:.1%} | {rb['recall_at_n']:.1%} |",
            f"| recall@100 | {ra['recall_at_100']:.1%} | {rb['recall_at_100']:.1%} |",
            f"| median rank | {ra['median_rank']} | {rb['median_rank']} |",
            "",
            "_Recall/rank only — precision is undefined for an incomplete gold set._",
            "",
        ]
    lines += [
        "## LLM cost (run B)",
        f"- Calls: {cost['calls']} (cache hits: {cost['cache_hits']} / {cost['n_events']} events)",
        f"- Input tokens: {cost['input_tokens']:,} | Output tokens: {cost['output_tokens']:,}",
    ]
    if "estimated_usd" in cost:
        lines.append(f"- Estimated cost: **${cost['estimated_usd']:.4f}**")
    lines.append("")
    return "\n".join(lines)
