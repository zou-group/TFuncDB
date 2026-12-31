"""Input handling of the command line that needs no model."""
import pandas as pd
import pytest

from funcmap import assets as A
from funcmap.cli import main


def test_missing_assets_are_reported_with_the_fix(tmp_path, capsys):
    assert main(["fields", "--assets", str(tmp_path)]) == 3
    assert "funcmap download" in capsys.readouterr().err


def test_required_file_list_is_complete():
    assert set(A.REQUIRED) == {"corpus", "features", "weights", "text_encoder"}
    assert "config.json" in A.REQUIRED["weights"]


@pytest.mark.assets
def test_check_rejects_too_few_measured_genes(assets, tmp_path, capsys):
    import yaml
    from tests.conftest import MINIMAL
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(MINIMAL))
    pd.DataFrame(dict(gene=["IL2", "IL2RA", "NOT_A_GENE"], effect=[1.0, 0.5, -0.2])).to_csv(tmp_path / "m.csv", index=False)
    assert main(["check", "--assets", str(assets), "--screen", str(tmp_path / "s.yaml"), "--measured", str(tmp_path / "m.csv")]) == 2
    assert "at least 10" in capsys.readouterr().err
