"""The plain-PyTorch tokenizer of the text encoder."""
from funcmap.textembed import _basic


def test_basic_tokenisation_lowercases_strips_accents_and_splits_punctuation():
    assert _basic("IL-2Rα expression (72 h)") == ["il", "-", "2rα", "expression", "(", "72", "h", ")"]
    assert _basic("Naïve  T\tcells") == ["naive", "t", "cells"]
