import numpy as np
import pytest
from anndata import AnnData
from scipy import sparse

import ACTIONet as an


def planted_partition(n_blocks=3, size=60, p_in=0.4, p_out=0.01, seed=0):
    rng = np.random.RandomState(seed)
    n = n_blocks * size
    truth = np.repeat(np.arange(n_blocks), size)
    P = np.where(truth[:, None] == truth[None, :], p_in, p_out)
    A = np.triu((rng.rand(n, n) < P).astype(float), 1)
    return sparse.csr_matrix(A + A.T), truth


def purity(labels, truth):
    return sum(np.bincount(labels[truth == t]).max() for t in np.unique(truth)) / len(truth)


def test_leiden_recovers_planted_blocks_from_matrix():
    G, truth = planted_partition()
    labels = an.nt.cluster(G, algorithm="leiden", resolution=1.0, seed=0)  # raw matrix input
    assert labels.shape == (G.shape[0],)
    assert labels.min() == 1  # 1-based labels
    assert purity(labels, truth) > 0.95


def test_leiden_is_reproducible_and_resolution_monotone():
    G, _ = planted_partition(n_blocks=4, p_in=0.25, p_out=0.03, seed=1)
    a = an.nt.cluster(G, resolution=1.0, seed=3)
    b = an.nt.cluster(G, resolution=1.0, seed=3)
    assert np.array_equal(a, b)
    n_lo = len(set(an.nt.cluster(G, resolution=0.2, seed=0)))
    n_hi = len(set(an.nt.cluster(G, resolution=5.0, seed=0)))
    assert n_lo <= n_hi


def test_leiden_anndata_and_initial_clusters():
    G, truth = planted_partition()
    adata = AnnData(np.zeros((G.shape[0], 2)))
    adata.obsp["ACTIONet"] = G
    adata.obs["assigned_archetype"] = truth  # used as the initial partition
    an.nt.cluster(adata, algorithm="leiden")
    assert "Leiden" in adata.obs
    assert purity(adata.obs["Leiden"].to_numpy().astype(int), truth) > 0.95


def test_signed_graph_raises_clear_error():
    G, _ = planted_partition()
    G = G.tolil()
    G[0, 1] = G[1, 0] = -1.0
    with pytest.raises(NotImplementedError):
        an.nt.cluster(G.tocsr())
