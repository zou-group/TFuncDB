from discovery_agent.config import load_config


def test_config_loads_and_validates(cfg):
    assert cfg.vocabulary_version
    assert "tcell" in cfg.concepts["concepts"]
    assert cfg.enabled_sources()  # at least one enabled source
    assert len(cfg.config_hash) == 16


def test_config_hash_is_stable(base_dir):
    a = load_config(base_dir)
    b = load_config(base_dir)
    assert a.config_hash == b.config_hash


def test_concept_terms_accessor(cfg):
    terms = cfg.concept_terms("tcell")
    assert "T cell" in terms
    assert cfg.negative_signals()  # non-empty
