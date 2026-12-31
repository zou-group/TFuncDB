"""Parse SCHEMA.md into the seven metadata blocks, verbatim.

Nothing here hardcodes a field name or a controlled vocabulary. The schema document
is the only source: block prose, the MUST/MAY split, and each field's own section
(which carries its `This MUST be one of:` list where it has one) are all read out of
the markdown at run time. Change SCHEMA.md and this follows.

Structure the parser relies on, which SCHEMA.md states explicitly in its
"Metadata Blocks" preamble:

    ## `<block>` (... Metadata) {#...}
    <block prose>
    Curators MUST annotate the following fields:
    ### field_a
    ### field_b
    Curators MAY annotate the following optional fields:
    ### field_c
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

#: The seven blocks, in the order SCHEMA.md defines them (the order of the
#: experiment: what was perturbed, in which cells, by what means, under what
#: conditions, measuring what, with what result, reported where).
BLOCKS = ("target", "cellular_system", "intervention", "assay", "phenotype",
          "effect", "screen")

#: Cross-cutting sections a block cannot be correctly applied without. SCHEMA.md
#: keeps these outside the blocks, so a prompt carrying only a block section would
#: be faithful on paper and incomplete in practice.
GOVERNING = ("Unit of curation", "What makes two screens two screens",
             "General Requirements", "Data Format", "Reserved Names", "Text Values")

_MUST_MARKER = "Curators MUST annotate the following fields:"
_MAY_MARKER = "Curators MAY annotate the following optional fields:"


def _unescape(name: str) -> str:
    r"""SCHEMA.md escapes underscores in headings (`target\_id`); fields do not."""
    return name.replace("\\", "").strip()


@dataclass
class Block:
    """One metadata block, as written."""

    name: str
    heading: str
    prose: str                                   # text before the MUST marker
    must: list[str] = field(default_factory=list)
    may: list[str] = field(default_factory=list)
    #: field name -> its verbatim `###` section, including any closed vocabulary
    sections: dict[str, str] = field(default_factory=dict)
    text: str = ""                               # the whole block, verbatim

    @property
    def fields(self) -> list[str]:
        return self.must + self.may

    def render(self) -> str:
        """The block exactly as the schema states it — what a sub-agent is given."""
        return self.text


@dataclass
class Schema:
    version: str
    text: str                                    # the whole document, verbatim
    blocks: dict[str, Block]
    governing: dict[str, str]

    def block(self, name: str) -> Block:
        try:
            return self.blocks[name]
        except KeyError:
            raise KeyError(f"unknown block {name!r}; SCHEMA.md defines "
                           f"{sorted(self.blocks)}") from None

    def governing_text(self) -> str:
        return "\n\n".join(self.governing[k] for k in self.governing)

    def must_fields(self) -> dict[str, list[str]]:
        return {name: b.must for name, b in self.blocks.items()}

    def all_must(self) -> list[str]:
        return [f for b in self.blocks.values() for f in b.must]

    # -- rules the schema states about its own fields -------------------------
    def mode_effect_table(self) -> dict[str, tuple[str, str]]:
        """`intervention_mode` -> (expected_mrna_effect, expected_protein_effect).

        SCHEMA.md does not merely describe this relationship, it tabulates it:
        "For every `intervention_mode` other than `"other"`, the pair of values is
        therefore determined by the mode and MUST be as follows: | mode | mrna |
        protein | why |". Parsing that table keeps the mapping in one place — the
        schema — instead of duplicating it as a lexicon that can drift.
        """
        sec = self.block("intervention").sections.get(
            "intervention_expected_mrna_effect", "")
        out: dict[str, tuple[str, str]] = {}
        for line in sec.splitlines():
            cells = [c.strip() for c in line.split("|")]
            if len(cells) < 5:
                continue
            got = [re.fullmatch(r'`"([^"]+)"`', c) for c in cells[1:4]]
            if all(got):
                mode, mrna, prot = (m.group(1) for m in got)
                out[mode] = (mrna, prot)
        return out

    def vocabulary(self, block: str, field: str) -> list[str]:
        """The closed vocabulary of a field, or [] if it has none.

        Only the bullet list immediately following "MUST be one of" counts. Sections
        often carry a further table (the mode -> expected-effect table, the cell-type
        examples) whose quoted values are not members of this field's vocabulary, and
        scooping those up would let anything through.
        """
        sec = self.block(block).sections.get(field, "")
        if "MUST be one of" not in sec:
            return []
        out = []
        for line in sec.split("MUST be one of", 1)[1].splitlines():
            s = line.strip()
            if not s:
                if out:
                    break
                continue
            if not s.startswith("-"):
                if out:
                    break
                continue
            m = re.match(r'-\s+`"([^"]+)"`', s)
            if m:
                out.append(m.group(1))
            elif out:
                break
        return out

    def required_value(self, block: str, field: str) -> Optional[str]:
        """The single value a field MUST take on a curated record, where the schema
        fixes one (e.g. `target_type` — "On a curated record this MUST be `"gene"`")."""
        sec = self.block(block).sections.get(field, "")
        m = re.search(r'curated record this MUST be `"([^"]+)"`', sec)
        return m.group(1) if m else None


def _split_sections(body: str) -> list[tuple[str, str]]:
    """`### heading` sections of a block, as (field_name, verbatim_section)."""
    parts = re.split(r"^### ", body, flags=re.M)
    out = []
    for p in parts[1:]:
        head = p.split("\n", 1)[0]
        name = _unescape(head.split("{")[0])
        out.append((name, "### " + p.rstrip()))
    return out


def load(path: str | Path) -> Schema:
    """Parse SCHEMA.md. Raises rather than degrading — a half-read schema is worse
    than none, because every downstream prompt would look authoritative and be wrong."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")

    m = re.search(r"^Version:\s*(\S+)", text, flags=re.M)
    version = m.group(1) if m else "unknown"

    blocks: dict[str, Block] = {}
    for chunk in re.split(r"^## ", text, flags=re.M)[1:]:
        heading = chunk.split("\n", 1)[0].strip()
        m = re.match(r"`(\w+)`", heading)
        if not m or m.group(1) not in BLOCKS:
            continue
        name = m.group(1)
        body = "## " + chunk.rstrip()

        must_i = body.find(_MUST_MARKER)
        may_i = body.find(_MAY_MARKER)
        if must_i < 0:
            raise ValueError(
                f"SCHEMA.md block `{name}` has no {_MUST_MARKER!r} marker. The "
                f"mandatory/optional split is what the extraction agents are driven "
                f"by; refusing to guess it.")
        must_body = body[must_i: may_i if may_i > must_i else len(body)]
        may_body = body[may_i:] if may_i > must_i else ""

        must_secs = _split_sections(must_body)
        may_secs = _split_sections(may_body)
        blocks[name] = Block(
            name=name,
            heading=heading,
            prose=body[:must_i].strip(),
            must=[n for n, _ in must_secs],
            may=[n for n, _ in may_secs],
            sections=dict(must_secs + may_secs),
            text=body,
        )

    missing = [b for b in BLOCKS if b not in blocks]
    if missing:
        raise ValueError(f"SCHEMA.md is missing blocks {missing}; found {sorted(blocks)}")

    governing: dict[str, str] = {}
    for chunk in re.split(r"^##+ ", text, flags=re.M)[1:]:
        heading = chunk.split("\n", 1)[0].strip()
        bare = re.sub(r"\s*\{#.*?\}\s*$", "", heading).strip()
        if bare in GOVERNING:
            governing[bare] = "## " + chunk.rstrip()

    return Schema(version=version, text=text, blocks=blocks, governing=governing)
