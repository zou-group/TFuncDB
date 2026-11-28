from discovery_agent.deduplication import deduplicate
from discovery_agent.models import NormalizedRecord


def _rec(source, sid, **kw):
    return NormalizedRecord(source=source, source_id=sid, **kw)


def test_exact_doi_merges_across_sources():
    recs = [
        _rec("pubmed", "1", doi="10.1/x", title="A screen in T cells", authors=["Smith J"]),
        _rec("europe_pmc", "2", doi="10.1/x", title="A screen in T cells", authors=["Smith J"]),
    ]
    candidates = deduplicate(recs)
    assert len(candidates) == 1
    assert set(candidates[0].sources) == {"pubmed", "europe_pmc"}


def test_distinct_studies_stay_separate():
    recs = [
        _rec("pubmed", "1", doi="10.1/x", title="Screen in CD8 T cells"),
        _rec("pubmed", "2", doi="10.1/y", title="Totally different paper about kidneys"),
    ]
    candidates = deduplicate(recs)
    assert len(candidates) == 2


def test_preprint_links_to_publication():
    recs = [
        _rec("biorxiv", "1", doi="10.1101/2020.01.01", title="A T cell CRISPR screen",
             authors=["Doe A", "Roe B"]),
        _rec("pubmed", "2", doi="10.1016/j.cell.x", preprint_doi="10.1101/2020.01.01",
             title="A T cell CRISPR screen", authors=["Doe A", "Roe B"]),
    ]
    candidates = deduplicate(recs)
    assert len(candidates) == 1
    assert candidates[0].preprint_doi == "10.1101/2020.01.01"


def test_title_author_year_merge_without_ids():
    recs = [
        _rec("a", "1", title="Genome-wide CRISPR screen in T cells", authors=["Smith J", "Lee K"],
             year=2021),
        _rec("b", "2", title="Genome-wide CRISPR screen in T cells", authors=["Smith J", "Lee K"],
             year=2021),
    ]
    candidates = deduplicate(recs)
    assert len(candidates) == 1
