"""The descriptive-field judge (GRADING.md §3). The published benchmark used one judge,
`claude-sonnet-5-5` (`--judge-models claude-sonnet-5-5`); `gpt-5` is the code default.

The judge grades against the ground truth AND the source. Grading against the reference alone
cannot distinguish a correct elaboration from an invented one, and separating those two is the
whole point of this experiment — so every call carries the study's FULL text
(Results, Methods, figure legends), and a value the paper does not support is `unsupported`, not
"close enough".

The judge is never told which arm produced a value, and item order is shuffled per call.
"""

from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

VERDICTS = ("equivalent", "overspecified", "underspecified", "contradicted", "unsupported")

_RUBRIC = """\
You are grading one screen's curated metadata against a reference curation of the same screen, \
using the paper's own text as the arbiter of fact. You are given the WHOLE paper — Results, \
Methods, figure and supplementary-figure legends — not an excerpt.

For each field you are given the CURATED value and the REFERENCE value. Return exactly one verdict:

- "equivalent"     Same referent as the reference; differs only in surface form, units, or phrasing.
                   "day 9" vs "approximately day 9 after initial T-cell activation" is equivalent.
- "overspecified"  Carries MORE information than the reference AND the paper supports the extra
                   detail. The support may be anywhere in the paper: Results, Methods, or a
                   figure or supplementary-figure legend (where stimulation conditions,
                   timepoints and donor counts are routinely the only statement). If the paper
                   does not support it, use "unsupported" instead.
- "underspecified" Strictly LESS information than the reference, but nothing in it is wrong.
                   "anti-CD3/CD28" against "anti-CD3/CD28 Dynabeads, 1:1 bead:cell, 48 h".
- "contradicted"   Any change of referent: a different gene, cytokine, cell type, perturbation
                   modality, timepoint, library, statistical test, or direction of effect.
- "unsupported"    Not contradicted by the reference, but nothing in the paper supports it.
                   A plausible-sounding value with no basis in the paper belongs here, NOT in
                   "equivalent" or "underspecified".

Rules, in order of precedence:

1. THE REFERENCE OUTRANKS THE PAPER TEXT. The reference was itself curated from this paper, so if
   the curated value agrees with the reference, the paper supports it BY DEFINITION — choose among
   "equivalent" / "underspecified" / "overspecified" and NEVER "unsupported".
   "unsupported" is reachable ONLY for content that goes BEYOND the reference and that the paper
   does not back. Search the whole paper before using it: the text you have is complete, so an
   extra detail you cannot find anywhere in it really is unsupported. A near-verbatim restatement
   of the reference is "equivalent".
2. Be strict about identity. Two different cytokines, two different timepoints, or two different
   statistical tests are "contradicted", however similar the wording.
3. A value that merely restates the field name, or that would apply equally well to any screen in
   this paper, is not informative: mark it "unsupported".
4. Judge only the field in front of you. Do not reward or punish a value for the quality of the
   other fields.

Return JSON only: {"verdicts":[{"field":"<name>","verdict":"<one of the five>","note":"<=20 words"}]}
"""


def paper_text(manuscript_md: str | Path) -> str:
    """The WHOLE paper: Results, Methods, figure and supplementary-figure legends, uncapped.

    Until 2026-10-15 this returned the Methods section clipped to 60,000 characters, which was
    20-58% of each manuscript, and the judge graded against that excerpt. Facts the paper does
    state fell outside it — shifrut's "1/16 of the manufacturer-recommended dose", goodman's
    "average library member", carnevale's "50 IU/ml" — so correct values were graded
    `unsupported`, and a value supported only by the Results or a figure legend (where screen
    conditions, timepoints and `n` are routinely stated) could never be verified at all.

    The cost of the change is one-off per study, not per screen: the text travels in a cached
    system block (`_anthropic_call`), so every screen of a study after the first reads it from
    cache.
    """
    p = Path(str(manuscript_md))
    return p.read_text(errors="replace") if p.exists() else str(manuscript_md)


#: Pre-2026-10-15 name. Kept so older analysis scripts still import, but it no longer clips.
extract_methods = paper_text


#: v2 (2026-10-12): the judge also receives each field's definition from SCHEMA.md, which
#: every arm and the reference were curated against. Audit of v3 found correct values judged
#: "contradicted" because the schema prescribes a form the reference does not use (the
#: schema lists "Kymriah" as the conventional name of a CD19 4-1BB CAR; the reference wrote
#: "CD19-BBz CAR"), and values marked "underspecified" for omitting content the field's
#: definition excludes (assay_stimulation covers stimulation AFTER library introduction).
_RUBRIC_V2_EXTRA = """
Each field also carries `schema_definition`: that field's definition from the metadata schema \
which BOTH the curated value and the reference were made against.

5. Use the definition to decide identity. A conventional name the definition lists stands for \
the construct or condition it denotes: it is the SAME referent as a prose description of that \
construct ("equivalent"), and a DIFFERENT referent from any other construct ("contradicted"). \
Use your own domain knowledge for synonyms and conventional names the definition does not list.
6. Content in the reference that the definition places OUTSIDE this field (an event the \
definition says the field does not cover) is not required. A curated value that omits ONLY \
such content is "equivalent", not "underspecified". Do not reward a curated value for adding \
such content either.
"""

RUBRICS = ("v1", "v2")


def rubric(version: str = "v1") -> str:
    if version == "v1":
        return _RUBRIC
    head, tail = _RUBRIC.rsplit("Return JSON only:", 1)
    return head + _RUBRIC_V2_EXTRA + "\nReturn JSON only:" + tail


def field_definition(schema, field: str, max_chars: int = 2000) -> str:
    """The field's verbatim `###` section of SCHEMA.md, or "" if the schema has none."""
    for b in schema.blocks.values():
        sec = b.sections.get(field)
        if sec:
            return sec.strip()[:max_chars]
    return ""


def _client():
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set (see secrets.example.sh)")
    return OpenAI(api_key=key)


def judge_screen(items: list[dict], methods: str, *, model: str = "gpt-5",
                 seed: int = 0, max_output_tokens: int = 8000, rubric_version: str = "v1",
                 definitions: dict | None = None) -> dict[str, dict]:
    """items: [{"field","predicted","truth"}]. Returns {field: {"verdict","note"}}.

    Items with an empty reference are dropped by the caller before they get here; anything the
    model fails to return a verdict for is marked `judge_error` and excluded from the
    denominator rather than silently scored.
    """
    if not items:
        return {}
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)

    fields = []
    for it in shuffled:
        f = {"field": it["field"], "curated_value": str(it["predicted"]),
             "reference_value": str(it["truth"])}
        if rubric_version != "v1":
            f["schema_definition"] = (definitions or {}).get(it["field"], "")
        fields.append(f)
    payload = {"paper_text": methods, "fields": fields}
    try:
        if model.startswith("claude"):
            text = _anthropic_call(model, rubric(rubric_version), methods,
                                   {"fields": fields}, max_tokens=max(max_output_tokens, 16000))
        else:
            resp = _client().responses.create(
                model=model,
                instructions=rubric(rubric_version),
                input=json.dumps(payload),
                max_output_tokens=max_output_tokens,
            )
            text = resp.output_text
    except Exception as exc:                                     # noqa: BLE001
        return {it["field"]: {"verdict": "judge_error", "note": f"{type(exc).__name__}: {exc}"}
                for it in items}

    parsed = _parse(text)
    out: dict[str, dict] = {}
    for it in items:
        v = parsed.get(it["field"])
        if v and v.get("verdict") in VERDICTS:
            out[it["field"]] = {"verdict": v["verdict"], "note": v.get("note", "")}
        else:
            out[it["field"]] = {"verdict": "judge_error", "note": "no usable verdict returned"}
    return out


#: Verdicts ordered worst -> best. Used to combine two judges conservatively.
_SEVERITY = {"contradicted": 0, "unsupported": 1, "underspecified": 2,
             "equivalent": 3, "overspecified": 4}


def judge_screen_dual(items: list[dict], methods: str, *, models: list[str],
                      seed: int = 0, max_output_tokens: int = 8000,
                      rubric_version: str = "v1",
                      definitions: dict | None = None) -> dict[str, dict]:
    """Grade every field with two judges and keep the LOWER verdict.

    The single judge was `gpt-5`, which also graded a GPT-5.5 arm — and that arm led on the
    one metric the judge controls while being tied on every deterministic one. That is the
    shape a self-preference effect would take, so it has to be removed rather than argued
    about. Two judges from different families, combined by taking the worse verdict, make a
    favourable grade require agreement; `judges` and `judge_disagreement` are recorded on
    every row so the size of the effect is measurable instead of assumed.

    Taking the minimum (rather than averaging) keeps the combination conservative: no arm
    gains from one judge's generosity. A `judge_error` from one model falls back to the
    other; errors from both stay `judge_error` and leave the field out of the denominator.
    """
    per_model = {m: judge_screen(items, methods, model=m, seed=seed,
                                 max_output_tokens=max_output_tokens,
                                 rubric_version=rubric_version, definitions=definitions)
                 for m in models}
    out: dict[str, dict] = {}
    for it in items:
        f = it["field"]
        got = {m: per_model[m].get(f, {"verdict": "judge_error", "note": ""}) for m in models}
        usable = {m: v for m, v in got.items() if v["verdict"] in _SEVERITY}
        if not usable:
            out[f] = {"verdict": "judge_error",
                      "note": "; ".join(f"{m}: {v['note']}" for m, v in got.items())[:200],
                      "judges": {m: v["verdict"] for m, v in got.items()},
                      "judge_disagreement": False}
            continue
        worst = min(usable, key=lambda m: _SEVERITY[usable[m]["verdict"]])
        verdicts = {v["verdict"] for v in usable.values()}
        out[f] = {"verdict": usable[worst]["verdict"],
                  "note": usable[worst].get("note", ""),
                  "judges": {m: v["verdict"] for m, v in got.items()},
                  "judge_disagreement": len(verdicts) > 1}
    return out


def _anthropic_call(model: str, instructions: str, methods: str, fields: dict, *,
                    max_tokens: int = 16000) -> str:
    """Same rubric and payload; the paper text sits in a cached system prefix because it is
    identical for every screen of a study — which is what keeps the uncapped full text cheap."""
    import time
    import anthropic
    client = anthropic.Anthropic()
    system = [{"type": "text", "text": instructions},
              {"type": "text", "text": "paper_text:\n" + methods,
               "cache_control": {"type": "ephemeral"}}]
    for attempt in range(5):
        try:
            with client.messages.stream(model=model, max_tokens=max_tokens, system=system,
                                        thinking={"type": "adaptive"},
                                        messages=[{"role": "user",
                                                   "content": json.dumps(fields)}]) as st:
                msg = st.get_final_message()
            _anthropic_call.usage.append(msg.usage)
            return "".join(b.text for b in msg.content if b.type == "text")
        except Exception:                                        # noqa: BLE001
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))
    return ""


_anthropic_call.usage = []


def _parse(text: str) -> dict[str, dict]:
    if not text:
        return {}
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-z]*\s*|\s*```$", "", raw, flags=re.I | re.S)
    try:
        obj = json.loads(raw)
    except ValueError:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return {}
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            return {}
    rows = obj.get("verdicts", obj if isinstance(obj, list) else [])
    return {r["field"]: r for r in rows if isinstance(r, dict) and "field" in r}
