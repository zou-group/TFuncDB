from retrieval_agent.checksums import make_artifact
from retrieval_agent.licensing import LicenseAssessor
from retrieval_agent.models import CanonicalStudyRecord


def _study(**kw):
    return CanonicalStudyRecord(study_id="study_x", best_canonical_identifier="x", **kw)


def test_pmc_oa_hint_is_open(cfg):
    assessor = LicenseAssessor(cfg)
    art = make_artifact(study_id="study_x", kind="pdf", source_adapter="pmc",
                        url="https://e/p.pdf", access_hint="pmc_oa")
    lic = assessor.assess(art, _study())
    assert lic.access_status == "open"
    assert lic.download_allowed is True
    assert lic.text_extraction_allowed is True


def test_license_name_match_overrides(cfg):
    assessor = LicenseAssessor(cfg)
    art = make_artifact(study_id="study_x", kind="pdf", source_adapter="pub",
                        url="https://e/p.pdf", access_hint="publisher",
                        license_url_hint="https://creativecommons.org/licenses/by/4.0/")
    lic = assessor.assess(art, _study())
    assert lic.license_name == "CC-BY-4.0"
    assert lic.access_status == "open"
    assert lic.download_allowed is True


def test_sra_metadata_open_but_no_download(cfg):
    assessor = LicenseAssessor(cfg)
    art = make_artifact(study_id="study_x", kind="accession_link", source_adapter="sra",
                        url="https://e/sra", access_hint="sra_metadata")
    lic = assessor.assess(art, _study())
    assert lic.access_status == "open"
    assert lic.download_allowed is False


def test_unknown_landing_page_records_ambiguity(cfg):
    assessor = LicenseAssessor(cfg)
    art = make_artifact(study_id="study_x", kind="landing_page", source_adapter="inv",
                        url="https://e/landing", access_hint="landing_page")
    lic = assessor.assess(art, _study())
    assert lic.access_status == "unknown"
    assert lic.notes and "could not be determined" in lic.notes


def test_open_access_study_upgrades_article(cfg):
    assessor = LicenseAssessor(cfg)
    art = make_artifact(study_id="study_x", kind="article", source_adapter="pub",
                        url="https://e/article", access_hint="publisher")
    lic = assessor.assess(art, _study(is_open_access=True))
    assert lic.access_status == "open"
