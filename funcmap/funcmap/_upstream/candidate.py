"""Organism-aware donor similarity for the Kumo table (the part of the original candidate.py used by H)."""
import inspect, textwrap
import numpy as np, pandas as pd

CATS = ['imode', 'cell_grp', 'airr3', 'pressure', 'compartment', 'harv_bucket', 'category', 'pmethod', 'stat']

def organism_gram(scr, phf):
    """b6 meta-vector cosine with organism appended as an extra one-hot field (same construction as b6_base.meta_vectors)."""
    s = scr.sort_values('screen_id'); nrm = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    oh = nrm(pd.get_dummies(s[CATS + ['organism']].astype(str), dummy_na=False).to_numpy(np.float32))
    V = nrm(np.hstack([oh, nrm(phf['text'][s.pheno_id.to_numpy()])]).astype(np.float32)).astype(np.float64)
    return V @ V.T

def make_table_organism(kumo_ft_module, gram):
    """Return kumo_ft.table with only its donor-similarity line replaced by the organism-aware Gram."""
    src = textwrap.dedent(inspect.getsource(kumo_ft_module.table)); line = 'sim = (x[s] @ x[elig].T).astype(np.float32)'
    assert src.count(line) == 1
    src = src.replace('def table(', 'def table_organism(').replace(line, 'sim = GRAM[s][elig].astype(np.float32)')
    ns = dict(kumo_ft_module.__dict__); ns['GRAM'] = gram; exec(compile(src, 'table_organism', 'exec'), ns); return ns['table_organism']
