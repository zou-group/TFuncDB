"""Grounding guard: normalization/OCR-aware, drops fabricated identifiers and quotes."""

from __future__ import annotations

from retrieval_agent.assets.llm.context import (
    ContextBundle,
    clip_corpus,
    grounds_identifier,
    grounds_quote,
)


def test_identifier_grounds_through_whitespace_and_ocr():
    corpus = "Data were deposited under GSE 12 3456 and SRP O98765."
    # Whitespace-split accession grounds after normalization.
    assert grounds_identifier("GSE123456", corpus)
    # OCR distortion: corpus 'O98765' (letter O) grounds proposed '098765' (zero).
    assert grounds_identifier("SRP098765", corpus)


def test_fabricated_identifier_is_dropped():
    corpus = "Data were deposited under GSE123456."
    assert not grounds_identifier("GSE999999", corpus)
    assert not grounds_identifier("PRJNA000001", corpus)


def test_quote_grounding_substring_and_overlap():
    corpus = "Table S3 lists guide-level enrichment scores for every sgRNA in the screen."
    assert grounds_quote("guide-level enrichment scores", corpus)
    # Empty quote grounds trivially (model relied on label/filename only).
    assert grounds_quote("", corpus)
    # Fabricated quote with no token overlap is rejected.
    assert not grounds_quote("single-cell ATAC peak matrix for hepatocytes", corpus)


def test_context_hash_is_deterministic_and_version_aware():
    a = ContextBundle(stage="classify", payload={"x": 1, "y": [2, 3]})
    b = ContextBundle(stage="classify", payload={"y": [2, 3], "x": 1})
    assert a.context_hash == b.context_hash  # key order independent
    c = ContextBundle(stage="classify", payload={"x": 1, "y": [2, 4]})
    assert a.context_hash != c.context_hash


def test_clip_corpus_bounds_length():
    text = "A" * 1000 + "B" * 1000
    clipped = clip_corpus(text, 200)
    assert len(clipped) <= 200 + len("\n...[truncated]...\n")
    assert clipped.startswith("A") and clipped.endswith("B")
