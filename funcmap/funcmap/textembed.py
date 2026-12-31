"""PubMedBERT sentence embeddings in plain PyTorch.

The screen metadata the model reads includes two text embeddings from `NeuML/pubmedbert-base-embeddings`
(a BERT-base encoder with mean pooling). This module re-implements the encoder and its uncased WordPiece
tokenizer so that no extra dependency is needed; it reproduces the embeddings stored for the corpus screens to
within 4e-5.
"""
from __future__ import annotations

import json
import struct
import unicodedata
from pathlib import Path

import numpy as np
import torch


def _is_punct(ch: str) -> bool:
    cp = ord(ch)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(ch).startswith("P")


def _basic(text: str) -> list[str]:
    out = []
    for ch in text:
        cp = ord(ch)
        if cp == 0 or cp == 0xFFFD or (unicodedata.category(ch).startswith("C") and ch not in "\t\n\r"):
            continue
        out.append(" " if ch.isspace() else ch)
    text = "".join(out)
    text = "".join(f" {c} " if (0x4E00 <= ord(c) <= 0x9FFF or 0x3400 <= ord(c) <= 0x4DBF
                                or 0xF900 <= ord(c) <= 0xFAFF) else c for c in text)
    words = []
    for w in text.strip().split():
        w = unicodedata.normalize("NFD", w.lower())
        w = "".join(c for c in w if unicodedata.category(c) != "Mn")
        cur = ""
        for c in w:
            if _is_punct(c):
                if cur:
                    words.append(cur); cur = ""
                words.append(c)
            else:
                cur += c
        if cur:
            words.append(cur)
    return words


def _load_safetensors(path: Path) -> dict[str, torch.Tensor]:
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n]); base = 8 + n; out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "F32":
            continue
        a, b = info["data_offsets"]
        out[name.removeprefix("bert.")] = torch.from_numpy(
            np.frombuffer(raw, np.float32, (b - a) // 4, base + a).reshape(info["shape"]).copy())
    return out


class TextEncoder:
    """`TextEncoder(folder)` where the folder holds vocab.txt, config.json and model.safetensors."""

    def __init__(self, folder: str | Path):
        folder = Path(folder)
        missing = [n for n in ("vocab.txt", "config.json", "model.safetensors") if not (folder / n).exists()]
        if missing:
            raise FileNotFoundError(f"text encoder files missing in {folder}: {', '.join(missing)} "
                                    f"(run `funcmap download`)")
        self.vocab = {t.rstrip("\n"): i for i, t in enumerate(open(folder / "vocab.txt", encoding="utf-8"))}
        self.W = _load_safetensors(folder / "model.safetensors")
        cfg = json.loads((folder / "config.json").read_text())
        self.H, self.NH, self.L, self.eps = (cfg["hidden_size"], cfg["num_attention_heads"],
                                             cfg["num_hidden_layers"], cfg["layer_norm_eps"])

    def _wordpiece(self, word: str) -> list[str]:
        if len(word) > 100:
            return ["[UNK]"]
        pieces, start = [], 0
        while start < len(word):
            end, cur = len(word), None
            while start < end:
                sub = word[start:end] if start == 0 else "##" + word[start:end]
                if sub in self.vocab:
                    cur = sub; break
                end -= 1
            if cur is None:
                return ["[UNK]"]
            pieces.append(cur); start = end
        return pieces

    def token_ids(self, text: str) -> list[int]:
        toks = [p for w in _basic(text) for p in self._wordpiece(w)][:510]
        return [self.vocab["[CLS]"]] + [self.vocab[t] for t in toks] + [self.vocab["[SEP]"]]

    def _ln(self, x, p):
        return torch.nn.functional.layer_norm(x, (self.H,), self.W[p + ".weight"], self.W[p + ".bias"], self.eps)

    def _lin(self, x, p):
        return x @ self.W[p + ".weight"].T + self.W[p + ".bias"]

    @torch.no_grad()
    def embed(self, text: str, normalize: bool) -> np.ndarray:
        """Mean-pooled last hidden state (768 values), L2-normalised if asked."""
        W, H, NH = self.W, self.H, self.NH
        ids = torch.tensor(self.token_ids(text)); n = len(ids)
        x = (W["embeddings.word_embeddings.weight"][ids] + W["embeddings.position_embeddings.weight"][:n]
             + W["embeddings.token_type_embeddings.weight"][0])
        x = self._ln(x, "embeddings.LayerNorm")
        for i in range(self.L):
            p = f"encoder.layer.{i}"
            q, k, v = (self._lin(x, f"{p}.attention.self.{t}").view(n, NH, H // NH).transpose(0, 1)
                       for t in ("query", "key", "value"))
            a = torch.softmax(q @ k.transpose(1, 2) / (H // NH) ** .5, -1) @ v
            x = self._ln(self._lin(a.transpose(0, 1).reshape(n, H), f"{p}.attention.output.dense") + x,
                         f"{p}.attention.output.LayerNorm")
            h = torch.nn.functional.gelu(self._lin(x, f"{p}.intermediate.dense"))
            x = self._ln(self._lin(h, f"{p}.output.dense") + x, f"{p}.output.LayerNorm")
        v = x.mean(0)
        if normalize:
            v = v / v.norm()
        return v.numpy().astype(np.float32)
