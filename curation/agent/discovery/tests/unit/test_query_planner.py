from discovery_agent.query_planner import build_queries


def test_queries_are_deterministic(cfg):
    a = build_queries(cfg)
    b = build_queries(cfg)
    assert [q.query_id for q in a] == [q.query_id for q in b]
    assert a, "expected a non-empty query plan"


def test_query_ids_are_unique(cfg):
    queries = build_queries(cfg)
    ids = [q.query_id for q in queries]
    assert len(ids) == len(set(ids))


def test_max_queries_truncates_stably(cfg):
    full = build_queries(cfg)
    limited = build_queries(cfg, max_queries=2)
    assert len(limited) == 2
    assert [q.query_id for q in limited] == [q.query_id for q in full[:2]]


def test_clauses_match_concept_count(cfg):
    queries = build_queries(cfg)
    families = {f["id"]: f["concepts"] for f in cfg.query_plan["families"]}
    for q in queries:
        assert len(q.clauses) == len(families[q.family])
        assert q.origin == "curated"
