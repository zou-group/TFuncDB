"""Checks against the real assets folder (skipped unless FUNCMAP_ASSETS is set). No GPU needed."""
import json

import numpy as np
import pytest

from funcmap import spec as S
from funcmap.corpus import Corpus, clone_screen, encode_screen
from funcmap.textembed import TextEncoder

pytestmark = pytest.mark.assets


@pytest.fixture(scope="module")
def corpus(assets):
    return Corpus(assets)


def test_the_vendored_modules_match_their_provenance_record(assets):
    import hashlib
    from funcmap import _upstream
    prov = json.loads((_upstream.HERE / "PROVENANCE.json").read_text())
    assert len(prov) == 21
    for name, rec in prov.items():
        assert hashlib.sha256((_upstream.HERE / name).read_text().encode()).hexdigest() == rec["copy_sha256"], name


@pytest.mark.parametrize("screen_id", [0, 32, 48, 100])
def test_a_corpus_screen_described_in_words_encodes_to_its_stored_features(corpus, assets, screen_id):
    """The round trip that makes a new screen comparable with the corpus: description -> features."""
    sp = S.parse(corpus.describe_screen(screen_id), corpus.levels)
    new = encode_screen(sp, corpus.levels, TextEncoder(assets / "text_encoder"), corpus.screen_meta)
    old = clone_screen(corpus, screen_id)
    assert (new.cat == old.cat).all()
    assert np.abs(new.num - old.num).max() < 1e-5
    assert np.abs(new.readout_text - old.readout_text).max() < 1e-3
    assert np.abs(new.context - old.context).max() < 1e-3
    assert new.report_mask == old.report_mask and np.abs(new.report - old.report).max() < 1e-6


def test_gene_names_map_by_symbol_and_by_ensembl_id(corpus):
    ids = corpus.map_genes(["FOXP3", "foxp3", "ENSG00000049768", "ENSMUSG00000039521", "NOT_A_GENE"], "human")
    assert ids[0] >= 0 and ids[0] == ids[1] == ids[2] == ids[3] and ids[4] == -1


def test_the_text_encoder_reproduces_the_stored_readout_embeddings(assets):
    """Every stored readout embedding is the embedding of the description in pheno_table.csv (or of the readout
    name where there is no description)."""
    import pandas as pd
    enc = TextEncoder(assets / "text_encoder")
    table = pd.read_csv(assets / "corpus/pheno_table.csv").set_index("pheno_id")
    stored = np.load(assets / "corpus/pheno_feats.npz")["text"]
    off = []
    for pid in table.index:
        d = table.assay_desc.get(pid)
        text = d if isinstance(d, str) and d.strip() else str(table.phenotype[pid])
        if np.abs(enc.embed(text, normalize=False) - stored[pid]).max() > 1e-3:
            off.append(int(pid))
    assert off == []
