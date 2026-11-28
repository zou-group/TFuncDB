"""Gene symbol -> Ensembl identifier, for a declared organism.

SCHEMA.md §target_id: "This MUST be an Ensembl gene identifier ... `target_id` MUST NOT
be a bare gene symbol", and "The identifier's prefix MUST be consistent with
`organism_ontology_term_id`: `ENSG` for `"NCBITaxon:9606"`, `ENSMUSG` for
`"NCBITaxon:10090"`, `ENSRNOG` for `"NCBITaxon:10116"`."

This module is a lookup, not an inference. It is handed the organism the curation
decided and the symbols from the column the curation nominated; it contributes no
opinion about either. It never reads the source table.

Three behaviours are load-bearing and were verified against the live service:

* **Case cannot decide species.** `Cd4` with `species=human` returns the human
  `ENSG00000010610`, and `CD4` with `species=mouse` returns the mouse gene. The service
  follows the species parameter and ignores capitalisation, which is why the organism
  must come from the curated record rather than from how the symbols look.
* **Results must be prefix-filtered.** Mouse `Cd4` returns `ENSMUSG00000023274`
  alongside `ENSMSIG00000021250` and `ENSMPUG00000016809` — *Mustela* genes. An
  identifier from the wrong species is, in the schema's words, "a silent species mix-up
  rather than a missing value".
* **Resolve the whole string before splitting it.** `NME1-NME2` is a single readthrough
  gene (`ENSG00000011052`); `NKX3-1` and `HLA-DPB1` are ordinary hyphenated symbols.
  Anything that splits on punctuation first turns real genes into fake pairs. This is why
  a multi-gene construct is never split here: `resolve` is handed labels and returns what
  the service says about them whole, and the decision that a label names several genes is
  made in `agents/resolve.py`, on evidence, one label at a time.

It also owns the *form* of a `target_id` — `components`, `compose`, `is_accession` — so
that the composite identifier SCHEMA.md §target_id defines for a `combination` is
built and read in one place rather than by a `split("|")` in each caller.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

#: organism CURIE -> (service species token, required Ensembl prefix). Straight from
#: SCHEMA.md §target_id; an organism absent here is reported, never guessed at.
SPECIES = {
    "NCBITaxon:9606": ("human", "ENSG"),
    "NCBITaxon:10090": ("mouse", "ENSMUSG"),
    "NCBITaxon:10116": ("rat", "ENSRNOG"),
}

#: Labels that name a table's own structure rather than a gene, and so must never be
#: sent to the lookup service. This exists because of an observed, silent corruption:
#: Battistello 2023's supplementary sheets carry the table *title* in the header row,
#: which pushes the real header (`id`, `num`, `neg|score`, ...) down into the first data
#: row. The label `id` was then resolved -- against `scopes="symbol,alias,retired"`, where
#: a two-letter token finds a match -- to `ENSMUSG00000060671` (`Atp8b2`) and marked
#: `resolved`. The database asserted a gene that is absent from the screen's own 1,928-guide
#: library, with a confident identifier and no warning anywhere in the build.
#:
#: A junk label must fail loudly, not resolve plausibly. But a blanket refusal is too
#: blunt: some real genes ARE spelled like header words. `IDS` (iduronate-2-sulfatase)
#: is one, and dropping it cost Blaisdell 2025 that gene's accession on all 3 readouts.
#: So a label in this set is not refused -- it is *restricted* to the one route that
#: cannot invent a gene: an exact match on the official symbol. `id` resolved to
#: `Atp8b2` only through the alias/retired scopes, and `ID` is no gene's symbol, so it
#: still fails; `IDS` is its own official symbol, so it still resolves. The check is on
#: the canonical symbol the lookup returns, which also makes it immune to a cache
#: entry poisoned by an earlier run. Matching is case-insensitive and ignores a
#: `neg|`/`pos|` style prefix, so `neg|score` is caught as well as `score`.
STRUCTURAL_LABELS = frozenset({
    "id", "ids", "gene", "genes", "gene_id", "geneid", "gene_name", "genename",
    "symbol", "symbols", "gene_symbol", "name", "label", "target", "num", "n",
    "count", "counts", "score", "rank", "p", "pval", "p-value", "p_value", "pvalue",
    "fdr", "qval", "q-value", "q_value", "qvalue", "lfc", "log2fc", "log2foldchange",
    "logfc", "fold_change", "foldchange", "mean", "median", "sd", "se", "stderr",
    "total", "sum", "index", "row", "sgrna", "sgrnas", "guide", "guides",
    "goodsgrna", "good_sgrna", "sequence", "seq", "unnamed",
})

#: An all-digit label, or anything Excel has coerced to a date, is likewise not a gene.
#: `SEPT4` -> `2022-09-04 00:00:00` is the known case (Itell 2023, all eight sheets);
#: the repair belongs upstream, and what matters here is that the coerced value is never
#: passed off as resolved.
_NOT_A_SYMBOL = re.compile(
    r"^(?:\d+(?:\.\d+)?|\d{4}-\d{2}-\d{2}(?:[ T].*)?|nan|none|null|n/?a)$", re.I)


def is_not_a_symbol(s) -> bool:
    """True when `s` cannot be any gene's symbol and must not be looked up at all:
    blank, all-digit, a date Excel coerced, or a null spelling. See `_NOT_A_SYMBOL`."""
    t = str(s or "").strip()
    return (not t) or bool(_NOT_A_SYMBOL.match(t))


#: Excel renders `SEPT4` as a date, and the month is recoverable from it.
_MONTHS = {1: "JAN", 2: "FEB", 3: "MAR", 4: "APR", 5: "MAY", 6: "JUN",
           7: "JUL", 8: "AUG", 9: "SEP", 10: "OCT", 11: "NOV", 12: "DEC"}
#: The gene families Excel's date coercion actually hits, with the spellings each uses.
_DATE_FAMILIES = {"SEP": ("SEPT", "SEPTIN"), "MAR": ("MARCH", "MARCHF"),
                  "DEC": ("DEC",), "OCT": ("OCT",), "NOV": ("NOV",),
                  "APR": ("APR",), "JUN": ("JUN",), "AUG": ("AUG",),
                  "FEB": ("FEB",), "JAN": ("JAN",), "MAY": ("MAY",), "JUL": ("JUL",)}

_DATE_LABEL = re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:[ T].*)?$")


def date_label_candidates(s) -> list[str]:
    """The gene symbols an Excel-coerced date was most likely spelled as, best first.

    `SEPT4` typed into a spreadsheet becomes the 4th of September, and the cell arrives
    here as `2022-09-04 00:00:00`. The day is the family member and the month is the
    family, so the symbol is recoverable: `SEP` + `4` -> `SEPT4`, whose current approved
    spelling is `SEPTIN4`.

    This matters because the alternative is deletion. Itell 2023's only corrupted label
    was exactly this cell, and it was dropped as `not_a_gene` -- but SEPTIN4 scores above
    background in all eight of that study's screens, so a real result was lost. Naming
    the candidate turns an unrecoverable drop into a proposal that can be checked against
    the service like any other.

    Returns an empty list for a date that names no such family, so an ordinary date in a
    label column does not acquire a spurious gene.
    """
    hit = _DATE_LABEL.match(str(s or "").strip())
    if not hit:
        return []
    _, mm, dd = hit.groups()
    month, day = _MONTHS.get(int(mm)), int(dd)
    if not month or not day:
        return []
    return [f"{stem}{day}" for stem in _DATE_FAMILIES.get(month, ())]


def is_structural_label(s) -> bool:
    """True when `s` is spelled like a column heading. Such a label may only resolve by
    an exact official-symbol match -- it is not refused. See `STRUCTURAL_LABELS`."""
    t = str(s or "").strip()
    if not t:
        return False
    return t.split("|")[-1].strip().lower() in STRUCTURAL_LABELS


#: SCHEMA.md §target_id: the components of a `combination` identifier are "joined
#: with a vertical bar and no surrounding whitespace, in the source's own component
#: order". A bar appears in no Ensembl accession and no HGNC/MGI/RGD symbol, so splitting
#: on it cannot cut a single gene in half the way splitting on a hyphen would.
COMPONENT_SEP = "|"

#: SCHEMA.md §target_type. Used wherever the type has to be read off the identifier,
#: which the schema requires to be the only way the two can relate.
COMBINATION_TYPE = "combination"


def components(target_id: str) -> list[str]:
    """The Ensembl identifiers a `target_id` names, in the source's order.

    One for a `"gene"` target, several for a `"combination"`. Order is preserved and
    duplicates are kept: SCHEMA.md §target_id calls the bar "a separator, not a set
    operator", because sorting it collides distinct constructs on the primary key.
    """
    return [c for c in str(target_id or "").split(COMPONENT_SEP) if c]


def compose(ids: Iterable[str]) -> str:
    """Component identifiers -> one `target_id`, in the order given."""
    return COMPONENT_SEP.join(str(i) for i in ids)


#: Screens resolve in parallel and share one on-disk cache file.
_CACHE_LOCK = threading.Lock()

_ENDPOINT = "https://mygene.info/v3/query"
_BATCH = 800
_TIMEOUT = 90


@dataclass
class Resolution:
    """Outcome of resolving one screen's symbols."""
    organism: str
    species: str = ""
    prefix: str = ""
    resolved: dict[str, str] = field(default_factory=dict)        # QUERY -> ensembl id
    canonical: dict[str, str] = field(default_factory=dict)       # QUERY -> canonical symbol
    unresolved: list[str] = field(default_factory=list)
    ambiguous: dict[str, list[str]] = field(default_factory=dict)  # QUERY -> competing symbols
    release: Optional[str] = None
    error: Optional[str] = None

    def summary(self) -> dict:
        return {"organism": self.organism, "species": self.species,
                "n_resolved": len(self.resolved), "n_unresolved": len(self.unresolved),
                "n_ambiguous": len(self.ambiguous), "release": self.release,
                "error": self.error}


def _cache_path() -> Path:
    return Path(os.environ.get("CURATOR_GENE_CACHE")
                or Path.home() / ".cache" / "curator" / "ensembl.json")


def _load_cache() -> dict:
    p = _cache_path()
    try:
        return json.loads(p.read_text())
    except Exception:                                             # noqa: BLE001
        return {}


def _save_cache(cache: dict) -> None:
    p = _cache_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        # Written to a temporary file and moved into place: several studies are curated
        # at once against one cache file, and a reader must never see a half-written one
        # (it would be taken for an empty cache and overwrite the rest).
        tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(cache))
        os.replace(tmp, p)
    except OSError:
        pass


def release() -> Optional[str]:
    """The annotation release the service is currently serving, for
    `screen_annotation_release`. Best effort; None if the metadata call fails."""
    try:
        import requests
        r = requests.get("https://mygene.info/v3/metadata", timeout=30)
        r.raise_for_status()
        src = r.json().get("src", {})
        ens = src.get("ensembl", {})
        ver = ens.get("version") or ens.get("release")
        return f"Ensembl {ver}" if ver else None
    except Exception:                                             # noqa: BLE001
        return None


#: An Ensembl gene accession, optionally versioned (`ENSMUSG00000000001.5`). The prefix
#: is checked separately, against the screen's own organism.
_ACCESSION = re.compile(r"ENS[A-Z]*G\d{6,}(?:\.\d+)?")


def is_accession(value: str) -> bool:
    """Whether one string is an Ensembl gene accession. Species is checked separately,
    against the screen's own organism."""
    return bool(_ACCESSION.fullmatch(str(value or "").strip()))


def _symbols_for(ids: list[str], species: str, prefix: str) -> dict[str, str]:
    """Accession -> current symbol, for `target_name`. Best effort: a screen keyed by
    accession is already schema-conformant on `target_id`, so a failed name lookup
    must not cost it its identifiers."""
    out: dict[str, str] = {}
    try:
        import requests
    except ImportError:
        return out
    for i in range(0, len(ids), _BATCH):
        chunk = ids[i:i + _BATCH]
        try:
            r = requests.post(_ENDPOINT, timeout=_TIMEOUT, data={
                "q": ",".join(s.split(".")[0] for s in chunk),
                "scopes": "ensembl.gene", "fields": "symbol", "species": species})
            r.raise_for_status()
            by_id = {str(rec.get("query")): rec.get("symbol")
                     for rec in r.json() if rec.get("symbol")}
        except Exception:                                         # noqa: BLE001
            continue
        for s in chunk:
            sym = by_id.get(s.split(".")[0])
            if sym:
                out[s] = sym
    return out


#: The 13 protein-coding mitochondrial genes, as a library spells them, mapped to the
#: nuclear-genome nomenclature each organism uses for them.
#:
#: These are the one place where a correct alias lookup returns the wrong gene. `COX1`
#: really is an approved alias of `Ptgs1` -- cyclooxygenase-1 -- and `COX2` of `Ptgs2`,
#: so the resolver is not malfunctioning when it returns them; it simply has no way to
#: know the label came from a mitochondrial library. Two studies were audited
#: independently and both had it: Raynor 2024 and Pinioti 2023 each stored `COX1`
#: as Ptgs1, `COX2` as Ptgs2, and `ATP6` as `Atp6-ps` -- a pseudogene, which
#: `target_type="gene"` does not even admit. In Pinioti it also collided on the primary
#: key with the library's own real Ptgs1 and Ptgs2 rows, losing two measurements.
#:
#: Both auditors settled it the same way: the libraries' own guide sequences fall in
#: `mt-Co1`/`mt-Co2`, never in `Ptgs1`/`Ptgs2`, and the library's NCBI id for `COX1` is
#: 17708 = `mt-Co1`.
MT_PROTEIN_GENES = {
    "COX1": {"mouse": "mt-Co1", "human": "MT-CO1"},
    "COX2": {"mouse": "mt-Co2", "human": "MT-CO2"},
    "COX3": {"mouse": "mt-Co3", "human": "MT-CO3"},
    "ATP6": {"mouse": "mt-Atp6", "human": "MT-ATP6"},
    "ATP8": {"mouse": "mt-Atp8", "human": "MT-ATP8"},
    "CYTB": {"mouse": "mt-Cytb", "human": "MT-CYB"},
    "ND1": {"mouse": "mt-Nd1", "human": "MT-ND1"},
    "ND2": {"mouse": "mt-Nd2", "human": "MT-ND2"},
    "ND3": {"mouse": "mt-Nd3", "human": "MT-ND3"},
    "ND4": {"mouse": "mt-Nd4", "human": "MT-ND4"},
    "ND4L": {"mouse": "mt-Nd4l", "human": "MT-ND4L"},
    "ND5": {"mouse": "mt-Nd5", "human": "MT-ND5"},
    "ND6": {"mouse": "mt-Nd6", "human": "MT-ND6"},
}

#: How many of this screen's OWN labels must already name mitochondrial genes before the
#: mapping above is applied. The point is to use only evidence the label set itself
#: carries: a library holding the whole 13-gene mtDNA block means `COX1` mitochondrially,
#: whereas a library that means cyclooxygenase-1 would spell it `Ptgs1` and would not
#: bring `ND4L` and `CYTB` along with it. Both affected studies carried all 13.
_MT_CONTEXT_MIN = 3


def mitochondrial_context(labels: Iterable[str]) -> set[str]:
    """Which labels name a mitochondrial protein gene, if this screen's label set gives
    enough corroboration to say so. Empty when it does not."""
    seen = {str(s).strip().upper() for s in labels if s is not None}
    present = seen & set(MT_PROTEIN_GENES)
    return present if len(present) >= _MT_CONTEXT_MIN else set()


def known_symbols(labels: Iterable[str], organism: str) -> set[str]:
    """Which of these labels are an approved gene symbol for this organism, whether or
    not an Ensembl accession can be had for them.

    This exists to stop a single gene being split into several. A readthrough locus is
    an approved symbol that happens to contain a hyphen -- `GPR75-ASB3`,
    `MEF2BNB-MEF2B`, `MINOS1-NBL1` -- and mygene knows every one of them by name while
    returning no `ensembl.gene` for any of them. They therefore fall through `resolve`
    into the adjudicating sub-agent, whose prompt says such labels "resolve on their own
    and will not reach you". They do reach it, it called six of them two-gene
    combinations, and a separator rule learned from those calls was then applied to the
    rest mechanically. The result was six targets asserting a construct that the study
    never made, each with four dedicated sgRNAs sharing no sequence with the genes it was
    said to combine.

    Membership here is a veto, not a resolution: the label stays unresolved, but it stays
    ONE thing. All three scopes are searched, because the outdated spellings are the ones
    that reach the adjudicator -- `MEF2BNB-MEF2B` is now `BORCS8-MEF2B` and
    `MINOS1-NBL1` is now `MICOS10-NBL1`, so an exact-symbol search finds neither, and
    those were two of the six. A label several genes claim is vetoed too: ambiguity about
    which gene a label names is not licence to decide it names two.

    A genuine multi-gene construct label does not match any single gene (`TNFAIP3-BATF`,
    `CD28-ICOS` return nothing), so the veto does not touch real combinations. Where it
    is wrong it errs toward one unidentified target instead of a fabricated pair, which
    is the recoverable direction.
    """
    want = sorted({str(s).strip() for s in labels if s is not None and str(s).strip()})
    spec = SPECIES.get(str(organism or "").strip())
    if not want or not spec:
        return set()
    species = spec[0]
    try:
        import requests
    except ImportError:
        return set()
    out: set[str] = set()
    for i in range(0, len(want), _BATCH):
        chunk = want[i:i + _BATCH]
        try:
            r = requests.post(_ENDPOINT, timeout=_TIMEOUT, data={
                "q": ",".join(chunk), "scopes": "symbol,alias,retired",
                "fields": "symbol", "species": species})
            r.raise_for_status()
            data = r.json()
        except Exception:                                         # noqa: BLE001
            continue                      # a failed lookup must not license a split
        named: set[str] = set()
        for rec in data:
            q, sym = rec.get("query"), rec.get("symbol")
            if q and sym and not rec.get("notfound"):
                named.add(str(q).strip().upper())
        for s in chunk:
            if s.upper() in named:
                out.add(s)
    return out


def _aslist(v):
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def resolve(symbols: Iterable[str], organism: str, *, use_cache: bool = True
            ) -> Resolution:
    """Resolve symbols for one organism. Unresolvable symbols are simply absent from
    `resolved` — an empty answer is a fact, a wrong accession is a defect."""
    spec = SPECIES.get(str(organism or "").strip())
    if not spec:
        return Resolution(organism=organism,
                          error=f"organism {organism!r} has no Ensembl prefix rule in "
                                f"SCHEMA.md (known: {sorted(SPECIES)})")
    species, prefix = spec
    out = Resolution(organism=organism, species=species, prefix=prefix)

    want = sorted({str(s).strip() for s in symbols if s is not None and str(s).strip()})
    if not want:
        return out

    # Values that cannot be any gene's symbol are reported unresolved without a lookup.
    nonsym = [s for s in want if is_not_a_symbol(s)]
    if nonsym:
        out.unresolved += nonsym
        # A coerced date is the one member of this class that is recoverable, so the
        # candidate symbol is named rather than left for the reader to work out. Dropping
        # it silently cost Itell 2023 a gene that scores above background in all eight of
        # its screens.
        repairs = {s: c for s in nonsym if (c := date_label_candidates(s))}
        hint = ""
        if repairs:
            shown = {k: v for k, v in list(repairs.items())[:4]}
            hint = (f" {len(repairs)} of them are dates Excel coerced from a gene symbol "
                    f"and the symbol is recoverable from the month and day: {shown}. "
                    f"These are REAL GENES, not junk -- classify each as `alias` with "
                    f"the candidate as the proposal (check it with `lookup_symbols` "
                    f"first), and do not discard it as `not_a_gene`.")
        out.error = (f"{len(nonsym)} label(s) are not gene symbols at all (blank, "
                     f"numeric, a date Excel coerced, or a null spelling) and were not "
                     f"looked up: {nonsym[:5]}.{hint}")
        want = [s for s in want if s not in set(nonsym)]
        if not want:
            return out

    # Labels spelled like column headings are looked up, but accepted only on an exact
    # official-symbol match; enforced after the lookup. See STRUCTURAL_LABELS.
    suspect = {s for s in want if is_structural_label(s)}

    # Some studies publish the identifier the schema asks for. Henriksson's MAGeCK
    # output is keyed by ENSMUSG accession, and putting those through a symbol lookup
    # resolves nothing: 17,571 real mouse genes arrive as an "unresolved" residue no
    # sub-agent can hand-adjudicate. An accession carrying THIS organism's required
    # prefix is accepted as itself — that is the schema's own definition of target_id,
    # not an inference about the data. A wrong-prefix accession is not accepted; it is
    # the species mix-up this module exists to prevent.
    accessions = [s for s in want if _ACCESSION.fullmatch(s)]
    mine = [s for s in accessions if s.split(".")[0].startswith(prefix)]
    foreign = [s for s in accessions if s not in set(mine)]
    for s in mine:
        out.resolved[s] = s.split(".")[0]
    out.unresolved += foreign
    if foreign:
        out.error = (f"{len(foreign)} label(s) are Ensembl accessions of another "
                     f"species (this screen is {species}, expecting {prefix}): "
                     f"{foreign[:5]}")

    want = [s for s in want if s not in set(accessions)]
    if mine:
        out.canonical.update(_symbols_for(mine, species, prefix))
    if not want:
        out.release = release() if out.resolved else None
        return out

    with _CACHE_LOCK:
        cache = _load_cache() if use_cache else {}
    need = [s for s in want if f"{organism}|{s}" not in cache]

    if need:
        try:
            import requests
        except ImportError:
            out.error = "requests is not installed; cannot resolve identifiers"
            need = []
        for i in range(0, len(need), _BATCH):
            chunk = need[i:i + _BATCH]
            data = None
            for attempt in range(3):
                try:
                    r = requests.post(_ENDPOINT, timeout=_TIMEOUT, data={
                        "q": ",".join(chunk), "scopes": "symbol,alias,retired",
                        "fields": "ensembl.gene,symbol,alias,retired",
                        "species": species})
                    r.raise_for_status()
                    data = r.json()
                    break
                except Exception as exc:                          # noqa: BLE001
                    if attempt == 2:
                        out.error = f"{type(exc).__name__}: {exc}"
                    else:
                        time.sleep(2 * (attempt + 1))
            if data is None:
                break                                             # offline: keep the cache

            # Rank by the record's stated RELATIONSHIP to the query, never by the
            # service's text score: an alias match routinely outranks the exact symbol,
            # so score-first assigns one gene's accession to another.
            # Every candidate for a query, at its tier, INCLUDING candidates the service
            # gave no accession for. An id-less candidate still says who the symbol
            # belongs to, and dropping it before the tie is counted is what let one
            # gene's accession be stored under another's label: for `SLC35E2`, mygene
            # returns SLC35E2A (alias, no id) and SLC35E2B (alias, ENSG00000189339), both
            # at the same tier. Keeping only the one with an id made a two-way tie look
            # like a single answer, and `SLC35E2` -- the retired symbol of SLC35E2A --
            # was stored as SLC35E2B.
            cands: dict[str, dict[int, dict[str, list]]] = {}
            #: Which symbols claim each multi-accession set, across the whole batch.
            claimants: dict[frozenset, set] = {}
            for rec in data:
                q, ens = rec.get("query"), rec.get("ensembl")
                if not q:
                    continue
                ids = [] if not ens else (
                    [ens["gene"]] if isinstance(ens, dict)
                    else [e.get("gene") for e in ens])
                ids = [g for g in ids if g and g.startswith(prefix)]   # species gate
                qq, sym = str(q).upper(), str(rec.get("symbol") or "")
                aliases = {str(a).upper() for a in _aslist(rec.get("alias"))}
                retired = {str(a).upper() for a in _aslist(rec.get("retired"))}
                tier = (0 if sym.upper() == qq else
                        1 if qq in retired else
                        2 if qq in aliases else None)
                if tier is None:
                    continue
                cands.setdefault(q, {}).setdefault(tier, {}).setdefault(sym, sorted(ids))
                if len(ids) > 1:
                    claimants.setdefault(frozenset(ids), set()).add(sym)

            for q, by_tier in cands.items():
                key = f"{organism}|{q}"
                tier = min(by_tier)
                by_symbol = by_tier[tier]
                if len(by_symbol) != 1:
                    # Two different genes claim the query at the same tier. Genuine
                    # ambiguity; no accession is better than the wrong accession.
                    out.ambiguous[q] = sorted(by_symbol)
                    cache[key] = None
                    continue
                sym, ids = next(iter(by_symbol.items()))
                if not ids:
                    cache[key] = None                      # best match has no accession
                    continue
                if len(ids) > 1 and len(claimants.get(frozenset(ids), ())) > 1:
                    # One accession set, claimed by more than one gene symbol. This is
                    # how `GPR89A` and `GPR89B` were BOTH stored as ENSG00000117262:
                    # mygene returns ['ENSG00000117262', 'ENSG00000188092'] for each, so
                    # taking the first is choosing by alphabetical order, one of the two
                    # labels necessarily holds the other gene's accession, and the pair
                    # then collides on the primary key. The service does not say which id
                    # belongs to which symbol, so neither does this. A single symbol
                    # holding several ids is a different and benign case -- an alternate
                    # scaffold copy, as for PDCD1 -- and keeps the primary id.
                    out.ambiguous[q] = sorted(ids)
                    cache[key] = None
                    continue
                cache[key] = {"id": ids[0], "symbol": sym}
            for s in chunk:
                cache.setdefault(f"{organism}|{s}", None)          # negative cache
        if use_cache:
            with _CACHE_LOCK:
                merged = _load_cache()
                merged.update(cache)
                _save_cache(merged)
                cache = merged

    # Mitochondrial labels, resolved under the nomenclature spelling rather than through
    # an alias that leads to a nuclear gene. Done before the loop below so the accession
    # it finds wins over the alias hit, and only when the label set corroborates it.
    mito = mitochondrial_context(want)
    mito_fixed: list[str] = []
    if mito:
        spellings = {s: MT_PROTEIN_GENES[s.strip().upper()].get(species)
                     for s in want if s.strip().upper() in mito}
        spellings = {k: v for k, v in spellings.items() if v}
        if spellings:
            sub = resolve(sorted(set(spellings.values())), organism, use_cache=use_cache)
            for label, spelling in spellings.items():
                acc = sub.resolved.get(spelling)
                if not acc:
                    continue
                prior = cache.get(f"{organism}|{label}")
                prior_id = prior.get("id") if isinstance(prior, dict) else None
                if prior_id != acc:
                    mito_fixed.append(f"{label} -> {spelling} ({acc})"
                                      + (f", not {prior_id}" if prior_id else ""))
                cache[f"{organism}|{label}"] = {
                    "id": acc, "symbol": sub.canonical.get(spelling) or spelling}
        if mito_fixed:
            prior_err = out.error
            msg = (f"{len(mito_fixed)} mitochondrially-encoded label(s) were resolved "
                   f"under their nomenclature spelling because this screen's own labels "
                   f"name {len(mito)} of the 13 mtDNA protein genes: {mito_fixed[:6]}. "
                   f"An alias lookup sends `COX1` to Ptgs1 (cyclooxygenase-1) and `ATP6` "
                   f"to a pseudogene, which is a different gene and can collide with the "
                   f"library's own nuclear entry.")
            out.error = f"{prior_err} {msg}" if prior_err else msg

    refused: list[str] = []
    for s in want:
        hit = cache.get(f"{organism}|{s}")
        if isinstance(hit, dict) and hit.get("id"):
            sym = hit.get("symbol") or s
            # A header-spelled label keeps its accession only if the gene's own official
            # symbol is that label. Anything reached by alias or retired spelling is the
            # `id` -> `Atp8b2` failure, and an empty answer is the honest one.
            if s in suspect and str(sym).strip().upper() != s.strip().upper():
                refused.append(f"{s} -> {sym}")
                out.unresolved.append(s)
                continue
            out.resolved[s] = hit["id"]
            out.canonical[s] = sym
        elif s not in out.ambiguous:
            out.unresolved.append(s)

    if refused:
        prior = out.error
        msg = (f"{len(refused)} label(s) are spelled like column headings and matched a "
               f"gene only by alias or retired spelling, so they were refused: "
               f"{refused[:5]}. This usually means the header row was read as data -- "
               f"check the sheet's header offset.")
        out.error = f"{prior} {msg}" if prior else msg

    out.release = release() if out.resolved else None
    return out
