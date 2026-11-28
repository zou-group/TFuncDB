from retrieval_agent.config import load_config


def test_config_loads_and_validates(cfg):
    assert cfg.enabled_sources()  # at least one enabled source
    assert len(cfg.config_hash) == 16
    assert "pubmed_central" in cfg.enabled_sources()
    assert "pdf" in cfg.extraction
    assert isinstance(cfg.licensing_rules["licenses"], list)


def test_config_hash_is_stable(base_dir):
    a = load_config(base_dir)
    b = load_config(base_dir)
    assert a.config_hash == b.config_hash


def test_every_source_has_adapter(cfg):
    for name, scfg in cfg.sources["sources"].items():
        assert "adapter" in scfg, name


def test_resolvers_present(cfg):
    resolvers = cfg.resolvers()
    assert "ncbi_idconv" in resolvers
    assert "europe_pmc" in resolvers
