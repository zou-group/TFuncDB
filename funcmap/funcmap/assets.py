"""Where the model's files live, and how to get them.

One folder holds everything `funcmap predict` reads:

    corpus/        the prior-screen database (effects of every measured gene in every screen, screen metadata)
    features/      gene-evidence features and the stored encodings of the corpus screens
    weights/       funcmap_h.safetensors, funcmap_expert.safetensors, config.json
    text_encoder/  NeuML/pubmedbert-base-embeddings (vocab.txt, config.json, model.safetensors)

The folder is taken from `--assets`, else the environment variable FUNCMAP_ASSETS, else ~/.cache/funcmap.
The pretrained base model (NVIDIA Kumo Tabular, large) is not in this folder: the `sdm` package downloads it
from Hugging Face into the Hugging Face cache on first use, under its own licence (OpenMDW 1.1).
"""
from __future__ import annotations

import os
from pathlib import Path

# Hugging Face repositories of the release. Override with FUNCMAP_MODEL_REPO / FUNCMAP_DATA_REPO.
MODEL_REPO = os.environ.get("FUNCMAP_MODEL_REPO", "ymao17/funcmap")
DATA_REPO = os.environ.get("FUNCMAP_DATA_REPO", "ymao17/funcmap")         # a dataset repository
TEXT_REPO = "NeuML/pubmedbert-base-embeddings"
TEXT_REVISION = "b79526d6ef3645e0df4530322e266f24c829f5ef"

REQUIRED = {
    "corpus": ["obs.csv", "screens.csv", "screen_extra_meta.csv", "pheno_table.csv", "pheno_feats.npz", "maps.json",
               "gene_feats_esm2.csv"],
    "features": ["cache_sources.npz", "raw_gene_text.npy", "raw_gene_text_have.npy", "sections5.npz", "screen_meta.npz",
                 "depmap_columns.npz", "gene_prior_columns.npz", "levels.json", "genes.csv"],
    "weights": ["config.json", "funcmap_h.safetensors", "funcmap_expert.safetensors"],
    "text_encoder": ["vocab.txt", "config.json", "model.safetensors"],
}


def resolve(path: str | os.PathLike | None = None) -> Path:
    return Path(path or os.environ.get("FUNCMAP_ASSETS") or Path.home() / ".cache/funcmap").expanduser().resolve()


def missing(assets: Path, parts=None) -> list[str]:
    return [f"{part}/{name}" for part, names in REQUIRED.items() if parts is None or part in parts
            for name in names if not (assets / part / name).exists()]


def require(assets: Path, parts=None) -> None:
    gone = missing(assets, parts)
    if gone:
        raise FileNotFoundError(
            f"{len(gone)} file(s) missing in {assets}: {', '.join(gone[:6])}{' ...' if len(gone) > 6 else ''}\n"
            f"Run `funcmap download --assets {assets}` or point --assets / FUNCMAP_ASSETS at the folder that has them.")


def require_weights(folder: str | os.PathLike) -> None:
    """A weights folder given on its own (`funcmap predict --weights`)."""
    folder = Path(folder)
    gone = [name for name in REQUIRED["weights"] if not (folder / name).exists()]
    if gone:
        raise FileNotFoundError(f"{folder} is not a weights folder: missing {', '.join(gone)} "
                                f"(write one with training/export_weights.py)")


def download(assets: Path, model_repo: str = MODEL_REPO, data_repo: str = DATA_REPO) -> None:
    """Fetch the weights, the database and features, and the text encoder from Hugging Face."""
    from huggingface_hub import snapshot_download
    if not model_repo or not data_repo:
        raise FileNotFoundError("the Hugging Face repositories of this release are not configured: set "
                                "FUNCMAP_MODEL_REPO and FUNCMAP_DATA_REPO (see the README)")
    assets.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=data_repo, repo_type="dataset", local_dir=str(assets),
                      allow_patterns=["corpus/*", "features/*", "MANIFEST.json"])
    snapshot_download(repo_id=model_repo, local_dir=str(assets / "weights"),
                      allow_patterns=["config.json", "*.safetensors"])
    snapshot_download(repo_id=TEXT_REPO, revision=TEXT_REVISION, local_dir=str(assets / "text_encoder"),
                      allow_patterns=["vocab.txt", "config.json", "model.safetensors"])
    require(assets)
