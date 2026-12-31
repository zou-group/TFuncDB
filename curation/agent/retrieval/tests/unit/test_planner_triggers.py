"""The planner fires on configured reasons: unknown publisher / fetch failure / gap."""

from __future__ import annotations

from types import SimpleNamespace

from retrieval_agent.assets.pipeline import AssetPipeline


def _self(triggers, *, enabled=True, available=True, stages=("planner",)):
    return SimpleNamespace(
        llm=SimpleNamespace(enabled=enabled, available=available, stages=list(stages),
                            planner_triggers=list(triggers)),
        _GATED_ACCESS=AssetPipeline._GATED_ACCESS,
    )


def _reasons(self_obj, gaps=(), files=(), assets=(), entry=None, study=None):
    study = study or SimpleNamespace(doi="10.1/x", landing_page_url="https://x")
    return AssetPipeline._planner_reasons(self_obj, list(gaps), list(files), list(assets),
                                          entry, study)


def _gap(sev="low", label=None, atype=None):
    return SimpleNamespace(severity=sev, missing_label=label, missing_asset_type=atype)


def test_gap_trigger():
    r = _reasons(_self(["gap"]), gaps=[_gap("high", atype="article")])
    assert any("fetch gap" in x for x in r)


def test_fetch_failure_trigger():
    files = [SimpleNamespace(fetch_status="failed")]
    r = _reasons(_self(["fetch_failure"]), files=files)
    assert any("failures" in x for x in r)


def test_access_gated_asset_triggers_fetch_failure():
    assets = [SimpleNamespace(access_status="paywalled", local_path=None)]
    r = _reasons(_self(["fetch_failure"]), assets=assets)
    assert any("access-gated" in x for x in r)


def test_unknown_publisher_trigger():
    r = _reasons(_self(["unknown_publisher"]), entry=None,
                 study=SimpleNamespace(doi="10.9/x", landing_page_url=None))
    assert any("publisher not in registry" in x for x in r)


def test_known_publisher_no_unknown_reason():
    r = _reasons(_self(["unknown_publisher"]), entry=SimpleNamespace(name="elsevier"))
    assert not r


def test_config_gates_reasons():
    # gap exists but only fetch_failure is enabled -> no reason from the gap.
    r = _reasons(_self(["fetch_failure"]), gaps=[_gap("high", atype="article")])
    assert r == []


def test_off_when_llm_unavailable():
    r = _reasons(_self(["gap"], available=False), gaps=[_gap("high", atype="article")])
    assert r == []
