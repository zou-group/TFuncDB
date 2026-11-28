"""Tests for AccessionRepositoryMiner with realistic text snippets."""

from __future__ import annotations

from retrieval_agent.assets.accession_miner import AccessionRepositoryMiner, TextSource


def _families(assets):
    return {a.evidence[0].detail.split()[0]: a for a in assets}


def test_mines_geo_sra_bioproject():
    text = (
        "Sequencing data have been deposited in GEO under accession GSE119450. "
        "Raw reads are available in the SRA (SRP155988) and BioProject PRJNA475804."
    )
    miner = AccessionRepositoryMiner()
    assets = miner.mine("article_1", [TextSource("data_availability", text)])
    accs = {a.accession for a in assets}
    assert {"GSE119450", "SRP155988", "PRJNA475804"} <= accs
    geo = next(a for a in assets if a.accession == "GSE119450")
    assert geo.asset_type == "processed_data_accession"
    assert "geo/query/acc.cgi?acc=GSE119450" in geo.url
    assert geo.source == "accession_miner"


def test_controlled_access_repositories():
    text = "Human WGS data are in EGA (EGAS00001004321) and dbGaP phs001234.v1.p1."
    assets = AccessionRepositoryMiner().mine("a", [TextSource("data_availability", text)])
    ega = next(a for a in assets if a.accession.startswith("EGAS"))
    assert ega.access_status == "controlled_access"
    dbgap = next(a for a in assets if a.accession.startswith("phs"))
    assert dbgap.access_status == "controlled_access"


def test_code_and_data_repos():
    text = (
        "Analysis code is available at https://github.com/marsonlab/crispr-screen. "
        "Processed data are archived on Zenodo (https://doi.org/10.5281/zenodo.3759066) "
        "and figshare 10.6084/m9.figshare.12345678.v2."
    )
    assets = AccessionRepositoryMiner().mine("a", [TextSource("data_availability", text)])
    by_family = {a.evidence[0].detail.split()[0]: a for a in assets}
    gh = next(a for a in assets if "github" in (a.url or ""))
    assert gh.asset_type == "code_repository"
    assert gh.accession == "github.com/marsonlab/crispr-screen"
    zen = next(a for a in assets if "zenodo" in a.accession)
    assert zen.asset_type == "processed_data_repo"


def test_addgene_flowrepository_immport_nct():
    text = (
        "The pooled library is available from Addgene (#1000000121). "
        "Flow data: FlowRepository FR-FCM-ZYXW. Immune profiling: ImmPort SDY1234. "
        "Registered as NCT04267848."
    )
    assets = AccessionRepositoryMiner().mine("a", [TextSource("methods", text)])
    accs = {a.accession for a in assets}
    assert any(x.startswith("addgene#") for x in accs)
    assert "FR-FCM-ZYXW" in accs
    assert "SDY1234" in accs
    nct = next(a for a in assets if a.accession == "NCT04267848")
    assert nct.asset_type == "clinical_trial"
    immport = next(a for a in assets if a.accession == "SDY1234")
    assert immport.access_status == "requires_free_account"


def test_cross_source_corroboration_raises_confidence():
    miner = AccessionRepositoryMiner()
    sources = [
        TextSource("abstract", "Data in GSE119450.", locator="abstract"),
        TextSource("data_availability", "deposited under GSE119450", locator="data_availability"),
    ]
    assets = miner.mine("a", sources)
    geo = next(a for a in assets if a.accession == "GSE119450")
    assert len(geo.evidence) == 2
    assert geo.confidence > 0.8  # corroborated across two sources


def test_no_false_positive_on_plain_prose():
    text = "We cultured 119450 cells and observed 12345 events in figure 3."
    assets = AccessionRepositoryMiner().mine("a", [TextSource("methods", text)])
    assert assets == []
