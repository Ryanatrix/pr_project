"""Checks for the 2D sampler and the diagnostics.

Run from the repo root:   python tests/test_mrf2d.py     (or: python -m pytest tests)
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.diagnostics import effective_sample_size, split_rhat
from src.metrics import dice, entropy
from src.mrf2d import DEFAULT_REGIONS, is_zero_beta, run_gibbs, smoothness_logits


def brute_force_marginals_2d(ll, beta):
    """Exact marginals on a tiny grid by summing over all K^(H*W) label images."""
    K, H, W = ll.shape
    edges = [((i, j), (i, j + 1)) for i in range(H) for j in range(W - 1)] + \
            [((i, j), (i + 1, j)) for i in range(H - 1) for j in range(W)]
    q = np.zeros((K, H, W))
    Z = 0.0
    for lab in itertools.product(range(K), repeat=H * W):
        x = np.array(lab).reshape(H, W)
        score = sum(ll[x[i, j], i, j] for i in range(H) for j in range(W))
        score += beta * sum(x[a] == x[b] for a, b in edges)
        w = np.exp(score)
        Z += w
        for k in range(K):
            q[k] += w * (x == k)
    return q / Z


def test_gibbs_2d_matches_brute_force_on_a_3x3_grid():
    rng = np.random.default_rng(1)
    ll = rng.normal(size=(3, 3, 3)).astype(np.float32)      # K=3 labels on a 3x3 grid
    mask = np.ones((3, 3), bool)
    beta = 0.8
    out = run_gibbs(ll, beta, mask, rng, n_chains=8, burn=50, samples=4000)
    exact = brute_force_marginals_2d(ll.astype(np.float64), beta)
    assert np.abs(out["q"] - exact).max() < 0.02, np.abs(out["q"] - exact).max()


def test_split_rhat_flags_chains_that_disagree():
    rng = np.random.default_rng(0)
    good = rng.normal(size=(4, 400))
    bad = good + np.array([[0.0], [0.0], [3.0], [3.0]])      # two chains stuck elsewhere
    assert split_rhat(good) < 1.05
    assert split_rhat(bad) > 1.5


def test_effective_sample_size_of_an_ar1_chain():
    rho, N, M = 0.9, 4000, 4
    rng = np.random.default_rng(0)
    x = np.zeros((M, N))
    for t in range(1, N):
        x[:, t] = rho * x[:, t - 1] + rng.normal(size=M)
    theory = M * N * (1 - rho) / (1 + rho)                    # about 0.0526 * M * N
    ess = effective_sample_size(x)
    assert 0.6 * theory < ess < 1.6 * theory, (ess, theory)


def test_metrics():
    a = np.array([[1, 1], [0, 0]], bool)
    assert dice(a, a) == 1.0 and dice(a, ~a) == 0.0 and dice(~a & ~a & False, a & False) == 1.0
    uniform = np.full((4, 2, 2), 0.25)
    assert np.allclose(entropy(uniform), np.log(4))


def brute_force_marginals_hier(ll, betas):
    """Exact marginals of the HIERARCHICAL Potts model on a tiny grid, by full enumeration.
    Pair energy = sum over the three nested regions of  beta_r * 1[a and b on the same side of r]."""
    K, H, W = ll.shape
    sets = [set(DEFAULT_REGIONS[n]) for n in ("whole", "core", "enhancing")]
    pair = lambda a, b: sum(bt * ((a in S) == (b in S)) for bt, S in zip(betas, sets))
    edges = [((i, j), (i, j + 1)) for i in range(H) for j in range(W - 1)] + \
            [((i, j), (i + 1, j)) for i in range(H - 1) for j in range(W)]
    q = np.zeros((K, H, W))
    Z = 0.0
    for lab in itertools.product(range(K), repeat=H * W):
        x = np.array(lab).reshape(H, W)
        score = sum(ll[x[i, j], i, j] for i in range(H) for j in range(W))
        score += sum(pair(x[a], x[b]) for a, b in edges)
        w = np.exp(score)
        Z += w
        for k in range(K):
            q[k] += w * (x == k)
    return q / Z


def test_hierarchical_gibbs_matches_brute_force_on_a_2x3_grid():
    rng = np.random.default_rng(3)
    ll = rng.normal(size=(5, 2, 3)).astype(np.float32)       # 5 labels on a 2x3 grid
    mask = np.ones((2, 3), bool)
    betas = (0.9, 0.5, 0.3)
    out = run_gibbs(ll, betas, mask, rng, n_chains=8, burn=50, samples=4000)
    exact = brute_force_marginals_hier(ll.astype(np.float64), betas)
    assert np.abs(out["q"] - exact).max() < 0.02, np.abs(out["q"] - exact).max()


def test_smoothness_logits_basic_properties():
    counts = np.zeros((5, 1, 1)); counts[2, 0, 0] = 3; counts[4, 0, 0] = 1     # 3 edema + 1 enhancing neighbours
    pot = smoothness_logits(counts, 0.7)
    assert np.allclose(pot[:, 0, 0], 0.7 * counts[:, 0, 0])                  # scalar = ordinary Potts
    # whole-level term only: all 4 neighbours are tumour -> every tumour label sees 4 same-side
    # neighbours, the healthy label sees 0
    h = smoothness_logits(counts, (1.0, 0.0, 0.0))[:, 0, 0]
    assert np.allclose(h, [0.0, 4.0, 4.0, 4.0, 4.0])
    # core-level term only: core = labels {1,3,4}; 1 neighbour is in the core (the enhancing one),
    # 3 are not (edema) -> labels 1,3,4 see 1 same-side neighbour; labels 0,2 see 3
    c = smoothness_logits(counts, (0.0, 1.0, 0.0))[:, 0, 0]
    assert np.allclose(c, [3.0, 1.0, 3.0, 1.0, 1.0])
    assert is_zero_beta(0.0) and is_zero_beta((0, 0, 0)) and not is_zero_beta((0, 0.1, 0))


if __name__ == "__main__":
    test_gibbs_2d_matches_brute_force_on_a_3x3_grid(); print("2D gibbs vs brute force  OK")
    test_split_rhat_flags_chains_that_disagree();      print("split R-hat              OK")
    test_effective_sample_size_of_an_ar1_chain();      print("ESS on AR(1)             OK")
    test_metrics();                                    print("metrics                  OK")
    test_hierarchical_gibbs_matches_brute_force_on_a_2x3_grid(); print("hierarchical gibbs vs brute force OK")
    test_smoothness_logits_basic_properties();                  print("smoothness logits         OK")
