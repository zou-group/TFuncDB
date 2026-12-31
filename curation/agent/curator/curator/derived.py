"""The fields that are computed, not extracted — and the one place that computes them.

A field belongs here when its value is a function of decisions already made: of another
field, of a rule SCHEMA.md states about itself, of the built data, or of what the
pipeline did. None of it is a fact about the paper, so asking a model for it invites a
guess in place of an answer. In the first Schmidt run that is exactly what happened:
`screen_id` came back as the literal string `_<first-12-hex-of-sha1("10.1126/...")>`
because the schema defines it as a SHA-1 and a language model cannot evaluate one, and
`screen_n_targets` came back as 18,928 — reconstructed by summing a cross-tab — when the
build knew it was 18,930.

Two rules keep this safe rather than a return of the deterministic scaffolding this
package exists to avoid:

  * everything here runs LAST, after every sub-agent has finished, so it can only ever
    consume decisions rather than pre-empt them;
  * nothing here inspects the source table's shape or content. It reads the built
    tables, the model's declarations, and SCHEMA.md. Which column is the target and
    which rows are a screen were decided upstream, by the model.
"""

from __future__ import annotations

import hashlib
import re
from typing import Optional

#: field -> why it is not extracted. Shown to the extraction sub-agent so it knows the
#: field is handled rather than forgotten, and used to strip these from what it is asked.
DERIVED: dict[str, str] = {
    "screen_id": "computed: the schema defines the suffix as sha1(doi|screen_title)[:12]",
    "screen_data_object": "computed from screen_id",
    "schema_version": "the version of the SCHEMA.md this run parsed",
    "screen_n_targets": "counted from the curated data after it is built",
    "screen_n_phenotypes": "counted from the curated data after it is built",
    "screen_curation_status": "set from whether effect rows were curated",
    "screen_annotation_release": "reported by the gene-identifier resolver",
    "target_type": "fixed by the schema for a curated record",
    "intervention_expected_mrna_effect": "determined by intervention_mode; the schema tabulates it",
    "intervention_expected_protein_effect": "determined by intervention_mode; the schema tabulates it",
    "target_id": "resolved to an Ensembl identifier after the organism is curated",
    "target_name": "read from the source column the extractor maps, then canonicalised by the resolver",
}

#: SCHEMA.md, Metadata Blocks preamble: "where `screen_curation_status` is
#: `"identified_not_curated"`, the required fields describing curated data —
#: `screen_data_url`, `screen_annotation_release`, `screen_n_targets`,
#: `screen_n_phenotypes` — MUST be absent". `screen_data_object` says the same of itself.
FORBIDDEN_WHEN_NOT_CURATED = ("screen_data_url", "screen_annotation_release",
                              "screen_n_targets", "screen_n_phenotypes",
                              "screen_data_object")

_HEX_SUFFIX = re.compile(r"_(?:[0-9a-f]{12}|<[^>]*>)\s*$", re.I)
_SLUG = re.compile(r"[^A-Za-z0-9]+")


def screen_id(model_value: str, screen_key: str, doi: str, title: str) -> tuple[str, str]:
    """`{descriptive_slug}_{hex}` per SCHEMA.md §screen_id.

    The slug is a readability judgement and stays the model's; the hex is arithmetic.
    Any hex-shaped or placeholder suffix the model appended is stripped first, so
    re-deriving an already-derived id is a no-op.
    """
    base = _HEX_SUFFIX.sub("", str(model_value or "").strip()) or _slug(screen_key)
    digest = hashlib.sha1(f"{doi or ''}|{title or ''}".encode("utf-8")).hexdigest()[:12]
    return f"{base}_{digest}", digest


def _slug(text: str, n: int = 60) -> str:
    return _SLUG.sub("_", str(text or "")).strip("_")[:n] or "screen"


def expected_effects(schema, mode: str) -> tuple[Optional[str], Optional[str]]:
    """(mrna, protein) for an intervention mode, read out of SCHEMA.md's own table.

    Returns (None, None) for `other`, which the schema leaves to the curator, and for
    any mode the table does not cover — an unmapped mode is reported, never guessed.
    """
    return schema.mode_effect_table().get(str(mode or "").strip(), (None, None))


def apply(schema, *, screen_row: dict, screen_key: str, intervention_row: dict,
          n_targets: Optional[int], n_readouts: int, curated: bool,
          annotation_release: Optional[str], not_curated_reason: str = ""
          ) -> tuple[dict, dict, list[str]]:
    """Compute every derived field for one screen. Returns (screen_row, intervention_row,
    notes) with the rows updated in place-equivalent copies."""
    s, iv, notes = dict(screen_row), dict(intervention_row), []

    sid, _ = screen_id(s.get("screen_id"), screen_key,
                       s.get("screen_publication_doi", ""), s.get("screen_title", ""))
    if screen_row.get("screen_id") and screen_row["screen_id"] != sid:
        notes.append(f"screen_id recomputed to {sid!r} (was {screen_row['screen_id']!r})")
    s["screen_id"] = sid
    s["schema_version"] = schema.version
    s["screen_curation_status"] = "curated" if curated else "identified_not_curated"

    if curated:
        s["screen_data_object"] = f"data/{sid}.h5ad"
        s["screen_n_targets"] = n_targets
        s["screen_n_phenotypes"] = n_readouts
        if annotation_release:
            s["screen_annotation_release"] = annotation_release
    else:
        # Mandatory fields become forbidden here — see FORBIDDEN_WHEN_NOT_CURATED.
        for f in FORBIDDEN_WHEN_NOT_CURATED:
            if s.get(f):
                notes.append(f"cleared {f} — forbidden when screen_curation_status is "
                             f"'identified_not_curated'")
            s[f] = None
        if not s.get("screen_not_curated_reason"):
            s["screen_not_curated_reason"] = not_curated_reason or "targets are not genes"

    mode = iv.get("intervention_mode")
    mrna, prot = expected_effects(schema, mode)
    if mrna:
        for f, v in (("intervention_expected_mrna_effect", mrna),
                     ("intervention_expected_protein_effect", prot)):
            if iv.get(f) and iv[f] != v:
                notes.append(f"{f} set to {v!r} from intervention_mode={mode!r} "
                             f"(model said {iv[f]!r}); the schema determines this pair")
            iv[f] = v
    elif mode and mode != "other":
        notes.append(f"intervention_mode={mode!r} is not in the schema's mode->effect "
                     f"table; expected effects left unset")
    return s, iv, notes
