"""Checks for the class-conditional intensity models in src/mrf2d.py.

Run from the repo root:   python tests/test_models.py     (or: python -m pytest tests)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import multivariate_normal as mvn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mrf2d import (add_context, fit_models, loglik_points, region_predictions,
                       region_probabilities)


def _toy_voxels(rng, n=6000):
    """'Healthy' tissue = 3 well separated intensity populations; one 'tumour' class in between."""
    centres = np.array([[-2.5, 1.5, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [2.5, -1.5, 0.0, 0.0]])
    healthy = np.concatenate([c + 0.35 * rng.normal(size=(n // 3, 4)) for c in centres])
    tumour = np.array([1.2, 1.2, 0.0, 0.0]) + np.array([1.2, 1.2, 0.35, 0.35]) * rng.normal(size=(n // 6, 4))  # broad, between the healthy populations
    Y = np.concatenate([healthy, tumour])
    t = np.concatenate([np.zeros(len(healthy), np.int8), np.ones(len(tumour), np.int8)])
    return Y, t


def test_single_gaussian_loglik_matches_scipy():
    rng = np.random.default_rng(0)
    Y, t = _toy_voxels(rng)
    models, pi = fit_models([(Y, t)], K=2, healthy_components=1)
    ll = loglik_points(Y[:200], models, pi)
    for k in range(2):
        w, mu, Sigma = models[k]
        ref = mvn.logpdf(Y[:200], mu[0], Sigma[0]) + np.log(pi[k])
        assert np.allclose(ll[k], ref, atol=1e-3)


def test_healthy_mixture_classifies_better_than_one_gaussian():
    rng = np.random.default_rng(1)
    Y, t = _toy_voxels(rng)
    recall = {}
    for M in (1, 3):
        models, pi = fit_models([(Y, t)], K=2, healthy_components=M)
        pred = loglik_points(Y, models, pi).argmax(axis=0)
        recall[M] = (pred[t == 1] == 1).mean()          # how many tumour voxels are found
    # one broad healthy Gaussian (times a large prior) swallows part of the tumour class
    assert recall[3] > recall[1] + 0.04, recall


def test_region_rule_is_nested_and_recovers_split_tumour_mass():
    # label marginals for 3 pixels, labels 0..4 as rows:  pixel 0 = tumour mass split over three
    # labels (argmax says healthy, but P(tumour) = 0.70);  pixel 1 = clearly healthy;
    # pixel 2 = clearly enhancing tumour
    q = np.array([[0.30, 0.95, 0.02],
                  [0.25, 0.01, 0.02],
                  [0.00, 0.02, 0.02],
                  [0.20, 0.01, 0.02],
                  [0.25, 0.01, 0.92]])
    assert q.argmax(axis=0).tolist() == [0, 0, 4]
    pred = region_predictions(q)
    assert pred["whole"].tolist() == [True, False, True]        # pixel 0 found by the region rule
    assert pred["enhancing"].tolist() == [False, False, True]
    assert not np.any(pred["core"] & ~pred["whole"])            # nested
    assert not np.any(pred["enhancing"] & ~pred["core"])
    pr = region_probabilities(q)
    assert np.allclose(pr["whole"], 1 - q[0])


def test_context_features_are_local_means_inside_the_brain():
    rng = np.random.default_rng(0)
    brain = np.zeros((7, 9, 9), bool)
    brain[1:6, 1:8, 1:8] = True
    vol = (rng.normal(size=(7, 9, 9, 2)) * brain[..., None]).astype(np.float32)   # 0 outside the brain
    f = add_context(vol, brain, 3)
    assert f.shape == (7, 9, 9, 4)
    assert np.allclose(f[..., :2], vol)                          # own intensities unchanged
    assert np.all(f[~brain] == 0)                                # nothing outside the brain
    z, y, x = 3, 4, 4                                            # interior voxel: plain 3x3x3 mean
    assert np.isclose(f[z, y, x, 2], vol[z-1:z+2, y-1:y+2, x-1:x+2, 0].mean(), atol=1e-5)
    z, y, x = 1, 1, 1                                            # brain corner: average of brain voxels only
    w, b = vol[0:3, 0:3, 0:3, 1], brain[0:3, 0:3, 0:3]
    assert np.isclose(f[z, y, x, 3], w.sum() / b.sum(), atol=1e-5)
    assert np.array_equal(add_context(vol, brain, 0), vol)       # size 0 = no context


def test_tumour_mixture_components_are_fitted():
    rng = np.random.default_rng(2)
    healthy = rng.normal(size=(3000, 4))
    tumour = np.concatenate([rng.normal(size=(1500, 4)) + 4, rng.normal(size=(1500, 4)) - 4])
    Y = np.concatenate([healthy, tumour])
    t = np.concatenate([np.zeros(3000, np.int8), np.ones(3000, np.int8)])
    models, pi = fit_models([(Y, t)], K=2, healthy_components=1, tumour_components=2)
    assert len(models[0][0]) == 1 and len(models[1][0]) == 2
    one, _ = fit_models([(Y, t)], K=2, healthy_components=1, tumour_components=1)
    acc = lambda m: (loglik_points(Y, m, pi).argmax(axis=0) == t).mean()
    assert acc(models) > acc(one)                                # two bumps are better modelled by two Gaussians


if __name__ == "__main__":
    test_single_gaussian_loglik_matches_scipy();               print("loglik vs scipy               OK")
    test_healthy_mixture_classifies_better_than_one_gaussian(); print("healthy mixture beats 1 Gauss OK")
    test_region_rule_is_nested_and_recovers_split_tumour_mass(); print("region rule nested/split mass  OK")
    test_context_features_are_local_means_inside_the_brain(); print("context features               OK")
    test_tumour_mixture_components_are_fitted();             print("tumour mixture components      OK")
