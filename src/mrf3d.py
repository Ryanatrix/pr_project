"""Six-neighbour 3D hidden Potts MRF sampled with checkerboard Gibbs updates.

The label and likelihood arrays use (K, Z, H, W). Voxels outside the brain
mask are kept at -1 and do not contribute to spatial interactions.
"""
from __future__ import annotations

import numpy as np

from .mrf2d import DEFAULT_REGIONS


def neighbour_counts_3d(x: np.ndarray, n_labels: int) -> np.ndarray:
    """Return six-neighbour label counts, shape (K, Z, H, W)."""
    counts = np.zeros((n_labels,) + x.shape, dtype=np.float32)
    for k in range(n_labels):
        labelled = (x == k).astype(np.float32)
        counts[k, 1:, :, :] += labelled[:-1, :, :]
        counts[k, :-1, :, :] += labelled[1:, :, :]
        counts[k, :, 1:, :] += labelled[:, :-1, :]
        counts[k, :, :-1, :] += labelled[:, 1:, :]
        counts[k, :, :, 1:] += labelled[:, :, :-1]
        counts[k, :, :, :-1] += labelled[:, :, 1:]
    return counts


def _neighbor_sum(field: np.ndarray) -> np.ndarray:
    """Sum a scalar field over the six axis-adjacent neighbours."""
    out = np.zeros(field.shape, dtype=np.float32)
    out[1:, :, :] += field[:-1, :, :]
    out[:-1, :, :] += field[1:, :, :]
    out[:, 1:, :] += field[:, :-1, :]
    out[:, :-1, :] += field[:, 1:, :]
    out[:, :, 1:] += field[:, :, :-1]
    out[:, :, :-1] += field[:, :, 1:]
    return out


def parity_masks_3d(mask: np.ndarray):
    """Two checkerboard sets; no six-neighbour pair lies in the same set."""
    h, w = mask.shape[1:]
    yy = np.arange(h, dtype=np.uint8)[:, None]
    xx = np.arange(w, dtype=np.uint8)[None, :]
    parity = np.empty(mask.shape, dtype=np.uint8)
    for z in range(mask.shape[0]):
        parity[z] = (z + yy + xx) & 1
    return [(parity == p) & mask for p in (0, 1)]


def gibbs_sweep_3d(x: np.ndarray, ll: np.ndarray, beta, parities, rng,
                   regions=None) -> np.ndarray:
    """One exact two-colour Gibbs sweep over a 3D six-neighbour field."""
    k = ll.shape[0]
    regions = DEFAULT_REGIONS if regions is None else regions
    total = _neighbor_sum(np.asarray(x >= 0, dtype=np.float32))
    for parity_mask in parities:
        region_counts = {}
        if not np.isscalar(beta):
            for name, labels in regions.items():
                inside = np.isin(x, labels).astype(np.float32)
                region_counts[name] = _neighbor_sum(inside)
        active = np.flatnonzero(parity_mask)
        best = np.full(len(active), -np.inf, dtype=np.float32)
        proposal = np.zeros(len(active), dtype=np.int16)
        if np.isscalar(beta):
            class_counts = neighbour_counts_3d(x, k).reshape(k, -1)[:, active]
        for label in range(k):
            score = ll[label].reshape(-1)[active].copy()
            if np.isscalar(beta):
                score += float(beta) * class_counts[label]
            else:
                for strength, name in zip(beta, ("whole", "core", "enhancing")):
                    if strength == 0:
                        continue
                    in_region = label in regions[name]
                    same_side = region_counts[name].reshape(-1)[active]
                    if not in_region:
                        same_side = total.reshape(-1)[active] - same_side
                    score += float(strength) * same_side
            score += rng.gumbel(size=len(active)).astype(np.float32)
            take = score > best
            proposal[take] = label
            best[take] = score[take]
        x.ravel()[active] = proposal
    return x


def run_gibbs_3d(ll: np.ndarray, beta, mask: np.ndarray, rng,
                 n_chains: int = 2, burn: int = 30, samples: int = 60,
                 thin: int = 1, regions=None):
    """Sample a full volume and return posterior label marginals and volume traces.

    `ll` has shape (K, Z, H, W). `areas` records voxel counts for each named
    nested region, with shape (chains, retained samples). The caller should
    compute convergence diagnostics on these traces before interpreting them.
    """
    if ll.ndim != 4 or mask.shape != ll.shape[1:]:
        raise ValueError("expected ll=(K,Z,H,W) and mask=(Z,H,W)")
    if n_chains < 1 or burn < 0 or samples < 1 or thin < 1:
        raise ValueError("chains/samples/thin must be positive and burn non-negative")
    regions = DEFAULT_REGIONS if regions is None else regions
    k = ll.shape[0]
    parities = parity_masks_3d(mask)
    counts = np.zeros(ll.shape, dtype=np.float32)
    areas = {name: np.zeros((n_chains, samples), dtype=np.float64) for name in regions}

    for chain in range(n_chains):
        init = np.argmax(ll, axis=0) if chain == 0 else rng.integers(k, size=mask.shape)
        x = np.where(mask, init, -1).astype(np.int16)
        for _ in range(burn):
            gibbs_sweep_3d(x, ll, beta, parities, rng, regions=regions)
        for sample in range(samples):
            for _ in range(thin):
                gibbs_sweep_3d(x, ll, beta, parities, rng, regions=regions)
            for label in range(k):
                counts[label] += x == label
            for name, labels in regions.items():
                areas[name][chain, sample] = np.isin(x, labels).sum()
    counts /= n_chains * samples
    return {"q": counts, "areas": areas, "last": x}


def loglik_volume(features: np.ndarray, mask: np.ndarray, models, pi,
                  prior_power: float = 1.0) -> np.ndarray:
    """Build a volume likelihood by slices to bound temporary feature memory."""
    from .mrf2d import loglik_image

    if features.ndim != 4 or mask.shape != features.shape[:3]:
        raise ValueError("expected features=(Z,H,W,C) and mask=(Z,H,W)")
    result = np.zeros((len(models),) + mask.shape, dtype=np.float32)
    for z in range(mask.shape[0]):
        result[:, z] = loglik_image(features[z], mask[z], models, pi, prior_power)
    return result
