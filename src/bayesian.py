"""Bayesian Gaussian-parameter updates for the hidden Potts MRF.

The fitted training GMM supplies fixed component weights and empirical-Bayes NIW priors.
For a stack of 2D slices, Gibbs updates alternate between slice label fields, latent
mixture-component assignments, and shared Gaussian means/covariances. Prior centres are the
training GMM parameters; this samples patient-specific emission parameters without changing
the spatial model.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import invwishart

from .diagnostics import effective_sample_size, split_rhat
from .mrf2d import (DEFAULT_REGIONS, _parity_masks, gibbs_sweep, loglik_image)


def _component_log_densities(Y: np.ndarray, components):
    """Weighted component log densities, shape (n_components, n_points)."""
    weights, means, covariances = components
    Y = np.asarray(Y, dtype=np.float64)
    d = Y.shape[1]
    rows = []
    for weight, mean, cov in zip(weights, means, covariances):
        chol = np.linalg.cholesky(cov)
        z = solve_triangular(chol, (Y - mean).T, lower=True)
        logdet = 2.0 * np.log(np.diag(chol)).sum()
        rows.append(np.log(weight) - 0.5 * ((z * z).sum(axis=0) + logdet + d * np.log(2 * np.pi)))
    return np.stack(rows)


def _sample_assignments(Y, labels, models, rng):
    """Draw one latent Gaussian-mixture component for each observed pixel."""
    assignment = np.full(len(labels), -1, dtype=np.int16)
    for k, model in enumerate(models):
        ids = np.flatnonzero(labels == k)
        if not len(ids):
            continue
        logits = _component_log_densities(Y[ids], model)
        assignment[ids] = np.argmax(logits + rng.gumbel(size=logits.shape), axis=0)
    return assignment


def _sample_niw_posterior(Y, mu0, cov0, rng, kappa0=10000.0, dof_offset=1000.0):
    """Draw (mean, covariance) from a Normal-Inverse-Wishart posterior.

    The covariance prior has expected value cov0. Its degrees of freedom are d+dof_offset;
    kappa0 controls how strongly the training mean is retained. With no assigned voxels,
    this draws directly from the prior.
    """
    d = len(mu0)
    nu0 = d + dof_offset
    psi0 = cov0 * (nu0 - d - 1.0)
    n = len(Y)
    if n:
        xbar = Y.mean(axis=0)
        centered = Y - xbar
        scatter = centered.T @ centered
        kappa_n = kappa0 + n
        nu_n = nu0 + n
        mu_n = (kappa0 * mu0 + n * xbar) / kappa_n
        delta = xbar - mu0
        psi_n = psi0 + scatter + (kappa0 * n / kappa_n) * np.outer(delta, delta)
    else:
        kappa_n, nu_n, mu_n, psi_n = kappa0, nu0, mu0, psi0
    psi_n = 0.5 * (psi_n + psi_n.T) + 1e-8 * np.eye(d)
    cov = np.atleast_2d(invwishart.rvs(df=nu_n, scale=psi_n, random_state=rng))
    cov = 0.5 * (cov + cov.T) + 1e-8 * np.eye(d)
    mean = rng.multivariate_normal(mu_n, cov / kappa_n)
    return mean, cov


def _sample_parameters(Y, labels, assignments, prior_models, rng,
                       kappa0=10000.0, dof_offset=1000.0):
    """Sample all class/component Gaussian parameters from their NIW posteriors."""
    sampled = []
    for k, (weights, means0, covs0) in enumerate(prior_models):
        means = np.empty_like(means0)
        covs = np.empty_like(covs0)
        for m in range(len(weights)):
            ids = (labels == k) & (assignments == m)
            means[m], covs[m] = _sample_niw_posterior(
                Y[ids], means0[m], covs0[m], rng, kappa0=kappa0, dof_offset=dof_offset)
        sampled.append((weights, means, covs))
    return sampled


def _parameter_summary(models):
    """Weighted class mean and total covariance trace for compact chain diagnostics."""
    out = []
    for weights, means, covs in models:
        mean = np.average(means, axis=0, weights=weights)
        trace = 0.0
        for w, component_mean, cov in zip(weights, means, covs):
            delta = component_mean - mean
            trace += w * (np.trace(cov) + delta @ delta)
        out.append(np.r_[mean, trace])
    return np.asarray(out)


def run_bayesian_gibbs(Y: np.ndarray, mask: np.ndarray, beta, models, pi, rng,
                       n_chains: int = 4, burn: int = 100, samples: int = 200,
                       thin: int = 1, label_sweeps_per_param: int = 1,
                       prior_power: float = 1.0, regions=None,
                       kappa0: float = 10000.0, dof_offset: float = 1000.0):
    """Sample labels and Gaussian parameters for one slice or a stack of 2D slices.

    Parameters
    ----------
    Y : (H, W, D) feature image, or (S, H, W, D) stack
    mask : (H, W) brain mask, or (S, H, W) stack of masks
    beta : Potts beta or hierarchical (whole, core, enhancing) tuple
    models : training GMM tuples (weights, means, covariances), used as NIW prior centres
    pi : fixed training class frequencies

    The mixture weights and class frequencies remain fixed at their training estimates. A
    stack shares one set of Gaussian parameters across its slices, while each slice has its own
    2D label field. Each transition samples labels, component assignments, then Gaussian
    parameters from conjugate NIW conditionals. Thus the Gaussian parameters are marginalized
    approximately by MCMC over their posterior draws.

    Returns posterior label marginals, region-area traces, last segmentation, and compact
    parameter traces (class-level weighted means plus total covariance trace).
    """
    if n_chains < 2 or samples < 4 or burn < 0 or thin < 1 or label_sweeps_per_param < 1:
        raise ValueError("need two chains, four samples, nonnegative burn, and positive sweep intervals")
    single_slice = Y.ndim == 3
    if single_slice:
        Y, mask = Y[None, ...], mask[None, ...]
    if Y.ndim != 4 or mask.shape != Y.shape[:3]:
        raise ValueError("Y must have shape (H,W,D) or (S,H,W,D), with matching mask")
    regions = DEFAULT_REGIONS if regions is None else regions
    K = len(models)
    S, H, W, D = Y.shape
    Ym = Y[mask].astype(np.float64)
    if D != models[0][1].shape[1]:
        raise ValueError("feature dimension does not match fitted class models")
    parities = [_parity_masks(mask[s]) for s in range(S)]
    initial_ll = np.stack([loglik_image(Y[s], mask[s], models, pi, prior_power)
                           for s in range(S)])
    counts = np.zeros((K, S, H, W), dtype=np.float64)
    areas = {name: np.zeros((n_chains, samples)) for name in regions}
    param_trace = np.zeros((n_chains, samples, K, D + 1), dtype=np.float64)

    for chain in range(n_chains):
        params = [(w.copy(), mu.copy(), cov.copy()) for w, mu, cov in models]
        if chain == 0:
            init = np.argmax(initial_ll, axis=1)
        else:
            # Start chains from different plausible label fields. Uniform labels make most
            # pixels initially tumour and can couple random parameter updates to implausible
            # segmentations for a long time.
            init = np.argmax(initial_ll + rng.gumbel(size=initial_ll.shape), axis=1)
        x = np.where(mask, init, -1).astype(np.int16)

        def transition():
            nonlocal params, x
            ll = np.stack([loglik_image(Y[s], mask[s], params, pi, prior_power)
                           for s in range(S)])
            # Multiple x updates at fixed parameters improve label mixing. This remains a valid
            # Gibbs transition: each label sweep preserves p(x | theta, y), then z and theta
            # are updated from their exact conditionals.
            for _ in range(label_sweeps_per_param):
                for s in range(S):
                    gibbs_sweep(x[s], ll[s], beta, parities[s], rng, regions=regions)
            label_pixels = x[mask]
            component_ids = _sample_assignments(Ym, label_pixels, params, rng)
            params = _sample_parameters(Ym, label_pixels, component_ids, models, rng,
                                        kappa0=kappa0, dof_offset=dof_offset)

        for _ in range(burn):
            transition()
        for s in range(samples):
            for _ in range(thin):
                transition()
            for k in range(K):
                counts[k] += (x == k)
            for name, labs in regions.items():
                areas[name][chain, s] = (np.isin(x, labs) & mask).sum()
            param_trace[chain, s] = _parameter_summary(params)

    q = np.moveaxis(counts / (n_chains * samples), 0, 1)  # (S, K, H, W)
    if single_slice:
        q, x = q[0], x[0]
    return {"q": q, "areas": areas, "last": x, "parameter_trace": param_trace}


def parameter_diagnostics(trace):
    """Per-class worst R-hat and minimum ESS across the compact parameter summaries."""
    trace = np.asarray(trace)
    K = trace.shape[2]
    out = []
    for k in range(K):
        rhats = [split_rhat(trace[:, :, k, j]) for j in range(trace.shape[3])]
        esses = [effective_sample_size(trace[:, :, k, j]) for j in range(trace.shape[3])]
        out.append((max(rhats), min(esses)))
    return out
