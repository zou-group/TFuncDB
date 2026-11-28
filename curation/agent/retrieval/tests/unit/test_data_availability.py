"""Tests for the Data/Code Availability parser."""

from __future__ import annotations

from retrieval_agent.assets.data_availability import DataAvailabilityParser


def test_classifies_raw_processed_code():
    text = (
        "Raw sequencing reads have been deposited in the SRA under BioProject PRJNA475804. "
        "Processed count matrices are available in GEO (GSE119450). "
        "Analysis code is available at https://github.com/marsonlab/screen."
    )
    da = DataAvailabilityParser().parse(text)
    assert any("PRJNA475804" in u for u in da.raw_data_repository)
    assert any("GSE119450" in u for u in da.processed_data_repository)
    assert any("github.com/marsonlab/screen" in u for u in da.code_repository)
    assert "GSE119450" in da.accession_ids
    assert da.evidence


def test_contact_author_required():
    text = "Data are available from the corresponding author upon reasonable request."
    da = DataAvailabilityParser().parse(text)
    assert da.contact_author_required is True
    assert da.availability_conditions


def test_controlled_access_embargo():
    text = ("Human genome sequencing data are under controlled access in dbGaP (phs001234.v1.p1) "
            "and require a data use agreement.")
    da = DataAvailabilityParser().parse(text)
    assert da.embargo_or_restriction
    assert any("phs001234" in a for a in da.accession_ids)
    assert any("agreement" in c.lower() for c in da.availability_conditions)


def test_custom_database_url():
    text = "An interactive browser is available at https://lab.example.org/tcell-atlas."
    da = DataAvailabilityParser().parse(text)
    assert any("lab.example.org" in u for u in da.custom_database_url)


def test_empty_text_is_safe():
    da = DataAvailabilityParser().parse("")
    assert da.accession_ids == [] and da.contact_author_required is False
