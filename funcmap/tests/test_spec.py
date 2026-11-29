"""The screen description: validation, vocabularies and the sign of the perturbation."""
import numpy as np
import pytest

from funcmap import spec as S
from funcmap.corpus import CATS, context_text, encode_screen
from funcmap.model import beta_for, seed_from


class FakeEncoder:
    def embed(self, text, normalize):
        v = np.full(768, float(len(text)), np.float32)
        return v / np.linalg.norm(v) if normalize else v


def test_a_minimal_description_is_accepted_and_defaults_are_named(levels, minimal):
    sp = S.parse(minimal, levels)
    assert sp.statistic == "other" and sp.harvest == "unknown" and sp.in_vivo is False
    assert sp.modality_sign == 1 and sp.imode == "CRISPRa"
    assert any("treated as unknown" in n for n in sp.notes)          # every numeric field was left out
    assert any("readout_description" in n for n in sp.notes)


@pytest.mark.parametrize("value, imode, sign", [
    ("CRISPRn", "CRISPRn", -1), ("knockout", "CRISPRn", -1), ("crispri", "CRISPRi", -1), ("CRISPRa", "CRISPRa", 1),
    ("knock-in", "other", 1), ("overexpression", "other", 1), ("RNAi", "other", -1)])
def test_perturbation_type_gives_the_corpus_level_and_the_sign(levels, minimal, value, imode, sign):
    sp = S.parse(dict(minimal, perturbation=value), levels)
    assert (sp.imode, sp.modality_sign) == (imode, sign)
    assert sp.corpus_fields()["direction"] == str(sign)


def test_every_problem_is_reported_at_once(levels, minimal):
    bad = dict(minimal, organism="zebrafish", selection="sorting", moi=-1, colour="blue")
    del bad["receptor"]
    with pytest.raises(S.SpecError) as err:
        S.parse(bad, levels)
    text = str(err.value)
    for piece in ("organism='zebrafish'", "selection='sorting'", "moi=-1", "unknown field(s): colour",
                  "missing required field: receptor"):
        assert piece in text


def test_a_value_outside_the_corpus_vocabulary_is_an_error_not_a_fallback(levels, minimal):
    with pytest.raises(S.SpecError, match="cell_type='NK'"):
        S.parse(dict(minimal, cell_type="NK"), levels)
    assert S.parse(dict(minimal, cell_type="other"), levels).cell_type == "other"       # the catch-all is a choice


def test_encoding_uses_the_frozen_codes_and_flags_missing_numbers(levels, minimal):
    sp = S.parse(dict(minimal, moi=0.5, library_size=18739, reporter_gene="IL2RA"), levels)
    meta = {"report": np.arange(4 * 64, dtype=np.float32).reshape(4, 64)}
    f = encode_screen(sp, levels, FakeEncoder(), meta)
    cf = sp.corpus_fields()
    assert [levels["categorical"][c][i] for c, i in zip(CATS, f.cat)] == [cf[c] for c in CATS]
    order = levels["numeric_order"]
    assert f.num.shape == (12,)
    assert list(f.num[6:]) == [0.0 if c in ("intervention_moi", "n_obs") else 1.0 for c in order]
    moi = levels["numeric"]["intervention_moi"]
    assert f.num[order.index("intervention_moi")] == pytest.approx((np.log1p(0.5) - moi["mean"]) / moi["sd"], rel=1e-5)
    assert all(f.num[i] == 0 for i, c in enumerate(order) if c not in ("intervention_moi", "n_obs"))
    assert f.report_mask == 1.0 and (f.report == meta["report"][3]).all()               # reporter reused from the corpus
    assert f.row["canon"] == "user:IL-2 production" and f.row["direction"] == 1


def test_an_unknown_reporter_is_dropped_with_a_note(levels, minimal):
    sp = S.parse(dict(minimal, reporter_gene="FOXP3"), levels)
    f = encode_screen(sp, levels, FakeEncoder(), {"report": np.zeros((4, 64), np.float32)})
    assert f.report_mask == 0.0 and not f.report.any()
    assert any("FOXP3" in n for n in sp.notes)


def test_protocol_text_follows_the_corpus_template():
    text = context_text(dict(phenotype="IL-2 production", organism="NCBITaxon:9606", imode="CRISPRa", cell_grp="CD4",
                             airr3="TCR", assay_harvest_timepoint="~10h after restimulation", assay_stimulation="nan",
                             assay_culture_conditions="X-VIVO 15"))
    assert text == ("phenotype: IL-2 production. organism: NCBITaxon:9606. imode: CRISPRa. cell_grp: CD4. airr3: TCR. "
                    "assay_harvest_timepoint: ~10h after restimulation. assay_culture_conditions: X-VIVO 15")


def test_beta_follows_the_training_values_on_a_log_scale():
    table = {"10": 0.0, "50": 2.0, "200": 2.0, "1000": 2.0}
    assert [beta_for(k, table) for k in (10, 15, 22, 23, 50, 200, 5000)] == [0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0]


def test_seeds_are_stable_across_processes():
    assert seed_from("table", 0) == seed_from("table", 0) != seed_from("infer", 0)
    assert 0 <= seed_from("table", 0) < 2 ** 60


def test_every_gene_gets_at_most_one_class_and_ties_follow_the_predicted_direction():
    import numpy as np
    from funcmap.predict import assign_calls
    #                 g0    g1    g2    g3    g4    g5    g6    g7     g8 (no prior data)
    enriched = np.array([3.0, 2.5, 0.1, 0.0, -1.0, -2.0, 2.8, 2.9, np.nan])
    depleted = np.array([-2.0, -1.5, 0.0, 0.2, 1.5, 2.5, 1.0, -0.5, np.nan])
    covered = np.isfinite(enriched)
    calls, n, both = assign_calls(enriched, depleted, covered, top=3, direction=-depleted)
    assert n == 2                                             # capped at a quarter of the 8 predicted genes
    dep2 = np.r_[depleted, np.zeros(8) - 9]
    calls, n, both = assign_calls(np.r_[enriched, np.zeros(8)], dep2, np.r_[covered, np.ones(8, bool)], top=3, direction=-dep2)
    # enriched top 3 = g0, g7, g6; depleted top 3 = g5, g4, g6 -> g6 is on both lists and its predicted effect is
    # below the measured mean (direction < 0), so it is called depleted
    assert both == [6]
    assert [i for i, c in enumerate(calls) if c == "enriched"] == [0, 7]
    assert [i for i, c in enumerate(calls) if c == "depleted"] == [4, 5, 6]
    assert calls[8] == "" and set(calls) == {"", "enriched", "depleted"}


def test_a_gene_on_both_lists_with_a_positive_predicted_effect_is_called_enriched():
    import numpy as np
    from funcmap.predict import assign_calls
    enriched = np.r_[5.0, np.linspace(1, 0, 15)]
    depleted = np.r_[-0.1, np.linspace(-3, -4, 15)]            # gene 0 is "best depleted" only because all are negative
    calls, n, both = assign_calls(enriched, depleted, np.ones(16, bool), top=1, direction=-depleted)
    assert both == [0] and calls[0] == "enriched" and (calls[1:] == "").all()
