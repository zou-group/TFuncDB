"""The description of a screen that FuncMap needs, and its validation.

A screen is described in a small YAML (or JSON) file. Every categorical field has a closed list of values, the
ones that occur in the training corpus; `funcmap fields` prints them. A value outside the list is an error, not a
silent fallback, because the model has no representation for it. Where the corpus has a catch-all level
(`other`, `unknown`) it is listed and can be chosen deliberately.

The file may also use the field names of the immune-screen standardization schema (SCHEMA.md of that project):
`phenotype_name`, `organism_ontology_term_id`, `intervention_mode` and so on. They are translated to the names
above; a schema value the corpus has no level for becomes `other` with a note, and schema fields the model does
not read are accepted and listed in the notes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

ORGANISMS = {"human": "NCBITaxon:9606", "mouse": "NCBITaxon:10090", "rat": "NCBITaxon:10116"}

# user value -> (corpus `imode` level, sign of the perturbation: -1 loss of function, +1 gain of function)
PERTURBATIONS = {
    "CRISPRn": ("CRISPRn", -1), "CRISPRko": ("CRISPRn", -1), "knockout": ("CRISPRn", -1),
    "CRISPRi": ("CRISPRi", -1),
    "CRISPRa": ("CRISPRa", +1),
    "knock-in": ("other", +1), "overexpression": ("other", +1), "ORF": ("other", +1),
    "RNAi": ("other", -1), "CRISPRoff": ("other", -1), "CRISPRon": ("other", +1),
}

# user field -> column of the corpus screen table
CATEGORICAL = {
    "cell_type": "cell_grp", "receptor": "airr3", "selection": "pressure", "readout_compartment": "compartment",
    "harvest": "harv_bucket", "readout_category": "category", "readout_method": "pmethod", "statistic": "stat",
}
REQUIRED = ["readout_name", "organism", "perturbation", "cell_type", "receptor", "selection",
            "readout_compartment", "readout_category", "readout_method"]
DEFAULTS = {"harvest": "unknown", "statistic": "other", "in_vivo": False}
# user field -> numeric column of the corpus metadata
NUMERIC = {
    "harvest_day": "tp_days", "stimulation_days": "stim_days", "guides_per_target": "intervention_n_guides_per_target",
    "moi": "intervention_moi", "replicates": "cellular_system_replicates_n", "library_size": "n_obs",
}
# user field -> field name inside the protocol text the model embeds
PROTOCOL_TEXT = {
    "harvest_timepoint": "assay_harvest_timepoint", "stimulation": "assay_stimulation",
    "stimulation_timepoint": "assay_stimulation_timepoint", "culture_conditions": "assay_culture_conditions",
}
OPTIONAL_TEXT = ["study", "readout_description", "readout_class", "reporter_gene", "effect_sign"]
HELP = {
    "readout_name": "short name of what was measured, e.g. 'IL-2 production'",
    "readout_description": "one paragraph describing the assay (cells, stimulation, what was sorted or counted)",
    "organism": "species of the cells",
    "perturbation": "how genes were perturbed",
    "cell_type": "T-cell subset",
    "receptor": "antigen receptor the cells signal through",
    "selection": "what the screen selected on",
    "readout_compartment": "where the readout is measured",
    "readout_category": "kind of phenotype",
    "readout_method": "how the readout was measured",
    "statistic": "statistic the measured effects come from",
    "harvest": "'chronic' if cells were harvested after repeated or chronic stimulation, else 'endpoint'",
    "in_vivo": "true if the selection happened in an animal",
    "readout_class": "optional: the corpus readout class this assay belongs to (see `funcmap fields`)",
    "reporter_gene": "optional: gene whose protein is the readout (e.g. IL2RA); used only if the corpus has it",
    "effect_sign": "'perturbation' (default): positive = the perturbation increases the readout; "
                   "'gene': positive = the gene promotes the readout",
    "harvest_day": "days from perturbation to harvest",
    "stimulation_days": "days of stimulation before harvest",
    "guides_per_target": "guides (or constructs) per gene",
    "moi": "multiplicity of infection",
    "replicates": "number of biological replicates or donors",
    "library_size": "number of genes perturbed in the whole screen",
    "harvest_timepoint": "free text, e.g. '72 h after restimulation'",
    "stimulation": "free text, e.g. 'anti-CD3/CD28 beads'",
    "stimulation_timepoint": "free text",
    "culture_conditions": "free text, e.g. 'X-VIVO 15, 5% FCS, IL-2 100 U/ml'",
    "study": "label for your study (only used in the report)",
}


# ---------------------------------------------------------------------------------------------------------------
# field names of the immune-screen standardization schema
# ---------------------------------------------------------------------------------------------------------------
SCHEMA_ALIASES = {      # schema field -> field of this file
    "phenotype_name": "readout_name", "phenotype_description": "readout_description",
    "organism_ontology_term_id": "organism", "intervention_mode": "perturbation",
    "cellular_system_ontology_term_id": "cell_type", "cellular_system_AIRR_class": "receptor",
    "assay_selection_pressure_category": "selection", "phenotype_category": "readout_category",
    "phenotype_method": "readout_method", "effect_statistical_test": "statistic",
    "assay_stimulation": "stimulation", "assay_harvest_timepoint": "harvest_timepoint",
    "assay_stimulation_timepoint": "stimulation_timepoint", "assay_culture_conditions": "culture_conditions",
    "intervention_n_guides_per_target": "guides_per_target", "intervention_moi": "moi",
    "cellular_system_replicates_n": "replicates", "screen_n_targets": "library_size",
}
# schema fields the model does not read: accepted, reported in the notes, otherwise ignored
SCHEMA_UNUSED = {
    "cellular_system_name", "cellular_system_class", "cellular_system_AIRR_name", "cellular_system_AIRR_binder",
    "cellular_system_AIRR_signalling", "cellular_system_AIRR_antigen", "cellular_system_tissue_ontology_term_id",
    "cellular_system_isolation_strategy", "intervention_expected_mrna_effect", "intervention_expected_protein_effect",
    "intervention_delivery_system", "intervention_nuclease_type", "intervention_library_name",
    "intervention_library_reference", "intervention_library_mode", "assay_harvest_timepoint_reference",
    "assay_stimulation_timepoint_reference", "assay_selection_pressure", "assay_description",
    "phenotype_direction_convention", "effect_control_definition", "screen_id", "screen_title",
    "screen_publication_doi", "screen_publication_title", "screen_publication_first_author", "screen_publication_year",
    "screen_publication_journal", "screen_publication_pmid", "screen_publication_pmcid", "screen_data_url",
    "screen_raw_data_url", "screen_annotation_release", "screen_n_phenotypes", "screen_curation_status",
    "screen_genome_assembly", "screen_data_object", "screen_not_curated_reason", "schema_version",
}
_ORGANISM_TERMS = {v: k for k, v in ORGANISMS.items()}
_CELL_TERMS = {"CL:0000624": "CD4", "CL:0000895": "CD4", "CL:0000545": "CD4", "CL:0000546": "CD4", "CL:0000899": "CD4",
               "CL:0000625": "CD8", "CL:0000900": "CD8"}


def _statistic(value: str) -> str:
    low = str(value).lower().replace("-", "").replace("_", "").replace(" ", "")
    if "mageck" in low:
        return "mageck_mle" if "mle" in low else "mageck_rra"
    if "ttest" in low:
        return "ttest"
    if "zscore" in low or low in ("z", "zstatistic"):
        return "zscore"
    return "other"


def translate_schema(data: dict, levels: dict) -> tuple[dict, list]:
    """Rewrite schema field names and values into the fields of this file. Returns (mapping, notes)."""
    out, notes, problems, unused = {}, [], [], []
    cat = levels["categorical"]
    for key, value in data.items():
        if key in SCHEMA_UNUSED:
            unused.append(key); continue
        name = SCHEMA_ALIASES.get(key)
        if name is None:
            out[key] = value; continue
        if name in data and data[name] not in (None, "") and value not in (None, ""):
            problems.append(f"{key} and {name} are the same field; give one of them")
            continue
        if value in (None, ""):
            continue
        text = str(value).strip()
        if key == "organism_ontology_term_id":
            value = _ORGANISM_TERMS.get(text, text)
        elif key == "cellular_system_ontology_term_id":
            value = _CELL_TERMS.get(text.replace("_", ":"), "other")
            if value == "other":
                notes.append(f"cell type {text} is neither a CD4 nor a CD8 term: described to the model as 'other'")
        elif key == "effect_statistical_test":
            value = _statistic(text)
        elif key in ("assay_selection_pressure_category", "phenotype_category", "phenotype_method"):
            allowed = cat[CATEGORICAL[name]]
            if _match(text, allowed) is None:
                if "other" not in allowed:      # the field has no catch-all level the weights were trained with
                    problems.append(f"{key}={text!r} has no level in the database, and this field has no 'other' "
                                    f"level; choose the closest of {', '.join(allowed)}")
                    continue
                notes.append(f"{key}={text!r} has no level in the database: described to the model as 'other'")
                value = "other"
        elif key == "intervention_mode" and text.lower() == "other":
            problems.append("intervention_mode='other': the model needs to know whether the perturbation lowers or raises "
                            f"the gene's activity; choose one of {', '.join(PERTURBATIONS)}")
            continue
        out[name] = value
    if "assay_description" in data and data["assay_description"] not in (None, "") and not out.get("readout_description"):
        out["readout_description"] = data["assay_description"]; unused.remove("assay_description")
    if unused:
        notes.append("schema fields the model does not read: " + ", ".join(sorted(unused)))
    if problems:
        raise SpecError("the screen description has problems:\n  - " + "\n  - ".join(problems))
    return out, notes


class SpecError(ValueError):
    """A problem in the screen description, with every issue listed."""


@dataclass
class ScreenSpec:
    readout_name: str
    organism: str
    perturbation: str
    cell_type: str
    receptor: str
    selection: str
    readout_compartment: str
    readout_category: str
    readout_method: str
    statistic: str = "other"
    harvest: str = "unknown"
    in_vivo: bool = False
    study: str = "user study"
    readout_description: str = ""
    readout_class: str = ""
    reporter_gene: str = ""
    effect_sign: str = "perturbation"
    numeric: dict = field(default_factory=dict)          # user numeric field -> float
    protocol: dict = field(default_factory=dict)         # user protocol field -> text
    notes: list = field(default_factory=list)            # things the user should know (shown in the report)

    @property
    def modality_sign(self) -> int:
        return PERTURBATIONS[self.perturbation][1]

    @property
    def imode(self) -> str:
        return PERTURBATIONS[self.perturbation][0]

    def corpus_fields(self) -> dict:
        """The twelve categorical fields under their corpus column names, as strings."""
        out = {col: str(getattr(self, name)) for name, col in CATEGORICAL.items()}
        out.update(imode=self.imode, organism=ORGANISMS[self.organism], in_vivo=str(int(bool(self.in_vivo))),
                   direction=str(self.modality_sign))
        return out


def read_mapping(path: str | Path) -> dict:
    path = Path(path)
    text = path.read_text()
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        import yaml
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise SpecError(f"{path}: expected a mapping of field: value")
    return data


def _match(value, allowed: list[str]) -> str | None:
    key = str(value).strip()
    low = {a.lower(): a for a in allowed}
    return low.get(key.lower())


def parse(data: dict, levels: dict) -> ScreenSpec:
    """Validate a raw mapping against the corpus vocabularies in `levels` (features/levels.json)."""
    problems, notes = [], []
    data, notes = translate_schema(data, levels)
    known = set(REQUIRED) | set(DEFAULTS) | set(CATEGORICAL) | set(NUMERIC) | set(PROTOCOL_TEXT) | set(OPTIONAL_TEXT)
    unknown = sorted(set(data) - known)
    if unknown:
        problems.append(f"unknown field(s): {', '.join(unknown)} (run `funcmap fields` for the list)")
    for name in REQUIRED:
        if data.get(name) in (None, ""):
            problems.append(f"missing required field: {name}")
    values = {**DEFAULTS, **{k: v for k, v in data.items() if k in known and v is not None}}
    out = {}
    if "organism" in values:
        org = _match(values["organism"], list(ORGANISMS))
        if org is None:
            problems.append(f"organism={values['organism']!r}: choose one of {', '.join(ORGANISMS)}")
        out["organism"] = org
    if "perturbation" in values:
        per = _match(values["perturbation"], list(PERTURBATIONS))
        if per is None:
            problems.append(f"perturbation={values['perturbation']!r}: choose one of {', '.join(PERTURBATIONS)}")
        elif per == "RNAi":
            notes.append("RNAi screens are not in the training corpus; the screen is described to the model as "
                         "a loss-of-function screen of an unlisted modality")
        out["perturbation"] = per
    cat = levels["categorical"]
    for name, col in CATEGORICAL.items():
        if name not in values:
            continue
        hit = _match(values[name], cat[col])
        if hit is None:
            problems.append(f"{name}={values[name]!r}: choose one of {', '.join(cat[col])}")
        out[name] = hit
    if not isinstance(values.get("in_vivo"), (bool, int)) or values.get("in_vivo") not in (True, False, 0, 1):
        problems.append(f"in_vivo={values.get('in_vivo')!r}: use true or false")
    out["in_vivo"] = bool(values.get("in_vivo"))
    for name in ("readout_name", "study", "readout_description", "reporter_gene"):
        if values.get(name) not in (None, ""):
            out[name] = str(values[name]).strip()
    if values.get("readout_class") not in (None, ""):
        hit = _match(values["readout_class"], levels["readout_classes"])
        if hit is None:
            problems.append(f"readout_class={values['readout_class']!r} is not a corpus readout class; leave it out "
                            f"for a new kind of readout, or choose one from `funcmap fields`")
        out["readout_class"] = hit or ""
    sign = str(values.get("effect_sign", "perturbation")).strip().lower()
    if sign not in ("perturbation", "gene"):
        problems.append(f"effect_sign={values.get('effect_sign')!r}: use 'perturbation' or 'gene'")
    out["effect_sign"] = sign
    numeric = {}
    for name in NUMERIC:
        if values.get(name) in (None, ""):
            continue
        try:
            v = float(values[name])
            if not (v >= 0) or v != v or v == float("inf"):
                raise ValueError
            numeric[name] = v
        except (TypeError, ValueError):
            problems.append(f"{name}={values[name]!r}: expected a non-negative number")
    protocol = {name: " ".join(str(values[name]).split()) for name in PROTOCOL_TEXT if values.get(name) not in (None, "")}
    if problems:
        raise SpecError("the screen description has problems:\n  - " + "\n  - ".join(problems))
    missing_numeric = [n for n in NUMERIC if n not in numeric]
    if missing_numeric:
        notes.append("not given, treated as unknown: " + ", ".join(missing_numeric))
    if not out.get("readout_description"):
        notes.append("no readout_description: the readout is placed from its name alone")
    return ScreenSpec(numeric=numeric, protocol=protocol, notes=notes, **out)


def load(path: str | Path, levels: dict) -> ScreenSpec:
    return parse(read_mapping(path), levels)


def describe_fields(levels: dict) -> str:
    """Text of `funcmap fields`."""
    cat = levels["categorical"]
    lines = ["Required fields", "---------------"]

    schema_name = {v: k for k, v in SCHEMA_ALIASES.items()}

    def row(name, allowed=None):
        tag = "" if allowed is None else "  [" + " | ".join(allowed) + "]"
        alias = f"  (schema: {schema_name[name]})" if name in schema_name else ""
        lines.append(f"{name}: {HELP.get(name, '')}{tag}{alias}")

    row("readout_name")
    row("organism", list(ORGANISMS))
    row("perturbation", list(PERTURBATIONS))
    for name in ("cell_type", "receptor", "selection", "readout_compartment", "readout_category", "readout_method"):
        row(name, cat[CATEGORICAL[name]])
    lines += ["", "Optional fields", "---------------"]
    row("readout_description")
    row("statistic", cat["stat"]); row("harvest", cat["harv_bucket"]); row("in_vivo", ["true", "false"])
    for name in list(NUMERIC) + list(PROTOCOL_TEXT) + ["readout_class", "reporter_gene", "effect_sign", "study"]:
        row(name)
    lines += ["", "Readout classes in the corpus (for readout_class)", "-------------------------------------------------",
              ", ".join(levels["readout_classes"]),
              "", "Reporter genes the corpus can encode (for reporter_gene)", "--------------------------------------------------------",
              ", ".join(sorted(levels["reporters"])),
              "", "Field names of the immune-screen standardization schema", "-------------------------------------------------------",
              "Each field marked (schema: ...) can be given under that schema name instead, with the schema's values:",
              "organism_ontology_term_id takes NCBITaxon terms, cellular_system_ontology_term_id takes Cell Ontology terms",
              "(CD4 and CD8 terms are recognised, any other term is described as 'other'), and a schema value the database",
              "has no level for is described as 'other' where the field has that level (the measurement method has none:",
              "choose the closest method). Other schema fields are accepted and not read."]
    return "\n".join(lines)
