"""training/export_weights.py writes a folder that funcmap.model.load_bundle reads back unchanged."""
import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

from funcmap import assets as A
from funcmap.cli import main as cli
from funcmap.model import load_bundle

ROOT = Path(__file__).resolve().parents[1]


def _run_export(argv):
    sys.path.insert(0, str(ROOT / "training"))
    try:
        import export_weights
        old = sys.argv
        sys.argv = ["export_weights.py", *argv]
        try:
            export_weights.main()
        finally:
            sys.argv = old
    finally:
        sys.path.remove(str(ROOT / "training"))


def _checkpoints(tmp_path, stage="refit"):
    cfg = dict(d_t=64, d_col=128, h_e=256, dropout=0.1, src_dropout=0.1, wd_new=0.01, lora_r=8, lr_lora=1e-4, lr_new=3e-4, kdist="w200")
    h = dict(variant="H", study="__none__", cfg=cfg, vocab=["a", "b"], deployment=True, stage=stage, seed=0,
             train_studies=["S1", "S2"], inner_val_studies=["S2"], n_train_screens=3,
             lora={"blk.parametrizations.weight.0.lora_A": torch.randn(2, 3)}, hm={"type_emb.weight": torch.randn(4, 5)})
    h_path = tmp_path / "all_studies.pt"; torch.save(h, h_path)
    (tmp_path / "all_studies.done.json").write_text(json.dumps(dict(
        selected=dict(best=dict(step=40)), refit_from=dict(inner_val=dict(step=40, rho=0.2, auc=0.8)))))
    e = dict(cfg=cfg, vocab=["a", "b"], bound=1.0, steps=200, deployment=True, source_screens=[1, 2], source_studies=["S1"],
             source_checkpoint_sha256=hashlib.sha256(h_path.read_bytes()).hexdigest(),
             lora={"blk.parametrizations.weight.0.lora_A": torch.randn(2, 3)}, hm={"type_emb.weight": torch.randn(4, 5)},
             head={"net.1.weight": torch.randn(6, 7)})
    e_path = tmp_path / "all_studies_expert.pt"; torch.save(e, e_path)
    return h, e, h_path, e_path


def test_exported_weights_are_read_back_unchanged(tmp_path):
    h, e, h_path, e_path = _checkpoints(tmp_path)
    out = tmp_path / "weights"
    _run_export(["--h", str(h_path), "--expert", str(e_path), "--out", str(out)])
    A.require_weights(out)
    h_w, e_w, config = load_bundle(out)
    assert torch.equal(h_w.lora["blk.parametrizations.weight.0.lora_A"], h["lora"]["blk.parametrizations.weight.0.lora_A"])
    assert torch.equal(h_w.hm["type_emb.weight"], h["hm"]["type_emb.weight"]) and h_w.head is None
    assert torch.equal(e_w.head["net.1.weight"], e["head"]["net.1.weight"]) and e_w.bound == 1.0
    assert h_w.cfg == h["cfg"] and h_w.vocab == ["a", "b"]
    assert config["h"]["training"]["stopped_at_step"] == 40 and config["beta_by_k"]["10"] == 0.0
    assert config["h"]["sha256"] == hashlib.sha256((out / "funcmap_h.safetensors").read_bytes()).hexdigest()


def test_an_expert_from_another_h_is_refused(tmp_path):
    _, _, h_path, e_path = _checkpoints(tmp_path)
    other = tmp_path / "other"; other.mkdir()
    _, _, h2, _ = _checkpoints(other)
    with pytest.raises(SystemExit, match="was not trained from"):
        _run_export(["--h", str(h2), "--expert", str(e_path), "--out", str(tmp_path / "w")])


def test_a_select_stage_checkpoint_is_refused(tmp_path):
    _, _, h_path, e_path = _checkpoints(tmp_path, stage="select")
    with pytest.raises(SystemExit, match="not the refit checkpoint"):
        _run_export(["--h", str(h_path), "--expert", str(e_path), "--out", str(tmp_path / "w")])


@pytest.mark.assets
def test_predict_with_a_missing_weights_folder_names_the_fix(assets, tmp_path, capsys):
    example = ROOT / "examples/carnevale_proliferation"
    code = cli(["predict", "--assets", str(assets), "--weights", str(tmp_path / "nothing"), "--screen", str(example / "screen.yaml"),
                "--measured", str(example / "measured.csv"), "--out", str(tmp_path / "out")])
    assert code == 3 and "export_weights.py" in capsys.readouterr().err
