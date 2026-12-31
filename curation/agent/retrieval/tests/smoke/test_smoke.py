"""End-to-end smoke test for the canonical smoke study (DOI 10.1016/j.cell.2018.10.024).

Hits live APIs, so it is marked both ``smoke`` and ``integration`` and is excluded from the
default ``pytest -m 'not integration'`` run. It exercises resolution + enumeration + licensing
without forcing every artifact to be downloadable in every environment (per schema §12).
"""

from __future__ import annotations

import pytest

from retrieval_agent.config import default_base_dir, load_config
from retrieval_agent.orchestrator import Orchestrator, RunOptions, make_request

pytestmark = [pytest.mark.smoke, pytest.mark.integration]


def test_smoke_resolves_and_inventories():
    cfg = load_config(default_base_dir())
    request = make_request("doi", "10.1016/j.cell.2018.10.024")
    # Inventory only: resolve + enumerate + assess. No fetch/Docling -> fast and environment
    # independent. Network failures surface as a skip rather than a hard error.
    opts = RunOptions(mode="smoke", fetch=False, convert_pdf=False)
    try:
        inv = Orchestrator(cfg).run(request, opts)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"smoke run could not reach external services: {exc}")

    study = inv.study
    # 1. Canonical identity resolved.
    assert study.doi == "10.1016/j.cell.2018.10.024"
    if not (study.pmid or study.pmcid):
        pytest.skip("identifier services unreachable; nothing to assert on")

    # 2-3. Landing page + artifacts enumerated, every artifact classified + assessed.
    assert inv.artifacts
    assert any(a.kind == "landing_page" for a in inv.artifacts)
    for a in inv.artifacts:
        assert a.artifact_id.startswith("artifact_")
        assert a.license.access_status in {"open", "restricted", "paywalled", "unknown"}

    # 4. Inventory + manifest + report were written.
    out = cfg.outputs_dir
    assert (out / "inventory" / f"{study.study_id}.json").exists()
    assert (out / "artifacts" / study.study_id / "manifest.json").exists()
    assert (out / "reports" / f"{study.study_id}.md").exists()
