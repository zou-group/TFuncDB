"""Turn training checkpoints into the weights folder that `funcmap predict` reads.

    python training/export_weights.py --h runs/refit/all_studies.pt --out my_weights/

Writes funcmap_h.safetensors and config.json. Only the adapter weights and the H module are stored, not the
pretrained base model. Use the result with

    funcmap predict --weights my_weights/ --screen screen.yaml --measured measured.csv --out results/
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def flat(groups: dict) -> dict:
    tensors = {}
    for group, state in groups.items():
        for key, value in state.items():
            assert torch.is_tensor(value), (group, key)
            tensors[f"{group}/{key}"] = value.detach().cpu().contiguous()
    return tensors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h", required=True, help="H checkpoint of the refit stage (runs/refit/all_studies.pt)")
    ap.add_argument("--out", required=True, help="folder to write")
    a = ap.parse_args()
    h_path, out = Path(a.h), Path(a.out)
    h = torch.load(h_path, map_location="cpu", weights_only=False)
    if not (h.get("deployment") and h.get("stage") == "refit"):
        raise SystemExit(f"{h_path} is not the refit checkpoint of an all-studies run (train_h.py --study __none__ --refit-from ...)")
    done = json.loads(h_path.with_suffix(".done.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    save_file(flat(dict(lora=h["lora"], hm=h["hm"])), str(out / "funcmap_h.safetensors"))
    config = dict(
        model=dict(name="FuncMap", version="1.1.0",
                   description="H: predicted distribution of the effect (999 quantiles); hit scores from its tails",
                   base_model=dict(repository="nvidia/Kumo-Tabular", size="large", package="structured-data-models (sdm)",
                                   licence="OpenMDW 1.1")),
        h=dict(file="funcmap_h.safetensors", sha256=sha256(out / "funcmap_h.safetensors"), cfg=h["cfg"], vocab=list(h["vocab"]),
               training=dict(studies=h["train_studies"], n_screens=int(h["n_train_screens"]), seed=int(h["seed"]),
                             stopped_at_step=int(done["selected"]["best"]["step"]),
                             selection=dict(inner_validation_studies=h["inner_val_studies"], **done["refit_from"]["inner_val"]),
                             note="configuration and stopping step selected with the inner-validation studies held out, "
                                  "then trained on every study")),
        beta_by_k={"10": 0.0, "50": 2.0, "200": 2.0, "1000": 2.0},
        ensemble_members=4,
    )
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    print(f"wrote {out}/funcmap_h.safetensors ({config['h']['sha256'][:12]}) and config.json")


if __name__ == "__main__":
    main()
