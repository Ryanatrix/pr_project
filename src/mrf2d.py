"""2D hidden Potts MRF for multimodal brain-tumour segmentation, sampled by Gibbs.

Model on one slice (pixels i inside the brain, labels x_i in {0..K-1}, observations y_i in R^4):

    Q(x) ∝ prod_i  pi_{x_i} N(y_i ; mu_{x_i}, Sigma_{x_i})  *  exp( beta * sum_{i~j} 1[x_i = x_j] )

 - N(.) are class-conditional Gaussians on the 4 z-scored modalities,
 - pi_k is a class prior (a unary term; the paper's Eq. 3 has none, we add it because
   healthy tissue is ~90% of the brain and the classes are very unbalanced),
 - beta is the Potts smoothness (kept FIXED, like the paper; study it by running several values),
 - i~j are 4-neighbours inside the brain.

Gibbs conditional for one pixel (what the sampler implements):

    P(x_i = k | rest) ∝ exp( log pi_k + log N(y_i; mu_k, Sigma_k) + beta * n_k(i) ),
    n_k(i) = number of 4-neighbours currently labelled k.

Checkerboard trick: pixels of the same colour (i+j even / odd) are never neighbours, so they
are conditionally independent given the other colour and can be updated all at once.  That is
still an exact Gibbs sweep, and it makes 2D sampling fast in plain numpy.

Arrays with a label axis use the layout (K, H, W).  Pixels outside the brain hold label -1.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular
from scipy.ndimage import uniform_filter
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture

from .data_io import load_patient

DEFAULT_REGIONS = {"whole": (1, 2, 3, 4), "core": (1, 3, 4), "enhancing": (4,)}


def parse_context_spec(value):
    """Parse a context window or a multi-scale specification such as ``"3+7"``.

    Returns an int for one window, a tuple for multiple windows, and 0 for no context.
    """
    if isinstance(value, (tuple, list)):
        values = tuple(int(v) for v in value)
    elif isinstance(value, str):
        values = tuple(int(part) for part in value.split("+") if part)
    else:
        values = (int(value),)
    if not values or any(v < 0 or (v != 0 and v % 2 == 0) for v in values):
        raise ValueError("context windows must be 0 or positive odd integers")
    if 0 in values and values != (0,):
        raise ValueError("context 0 cannot be combined with context windows")
    if len(set(values)) != len(values):
        raise ValueError("context window sizes must be unique")
    return values[0] if len(values) == 1 else values


def context_name(context) -> str:
    """Stable compact name for a context specification, e.g. 7 or 3+7."""
    spec = parse_context_spec(context)
    values = (spec,) if isinstance(spec, int) else spec
    return "+".join(str(v) for v in values)


# ----------------------------------------------------------------------------
# preprocessing at volume level and parameter fitting
# ----------------------------------------------------------------------------
def normalise_volume(vol: np.ndarray, method: str = "zscore"):
    """Normalise each modality over the whole 3D brain (voxels > 0 in any modality).

    method = "zscore": (v - mean) / std
    method = "robust": (v - median) / (1.4826 * MAD)   (less pulled by a large tumour)

    Normalising per VOLUME (not per slice) keeps intensities comparable between slices and
    between patients, which is what makes class models fitted on other patients usable.
    Returns (vol_normalised float32, brain 3D bool); voxels outside the brain are set to 0.
    """
    brain = (vol > 0).any(axis=-1)
    out = np.zeros_like(vol, dtype=np.float32)
    for c in range(vol.shape[-1]):
        v = vol[..., c][brain]
        if method == "zscore":
            loc, scale = float(v.mean()), float(v.std())
        elif method == "robust":
            loc = float(np.median(v))
            scale = 1.4826 * float(np.median(np.abs(v - loc)))
        else:
            raise ValueError("method must be 'zscore' or 'robust'")
        out[..., c][brain] = (v - loc) / (scale if scale > 0 else 1.0)
    return out, brain


def add_context(vol_n: np.ndarray, brain: np.ndarray, size) -> np.ndarray:
    """Append modality LOCAL MEAN features at one or more cubic window sizes.

    The mean uses brain voxels only (a normalised average), so the brain border does not bias
    it. A single voxel's intensity cannot separate, say, a necrotic core from CSF; its
    surroundings can. ``size`` may be one odd integer or a tuple such as (3, 7). A zero
    window returns intensities unchanged. Output channels are the C intensities followed by
    C local means for each requested window, in the order supplied.
    """
    spec = parse_context_spec(size)
    sizes = (spec,) if isinstance(spec, int) else spec
    if sizes == (0,):
        return vol_n
    feats = [vol_n]
    for window in sizes:
        den = uniform_filter(brain.astype(np.float32), size=window, mode="constant")
        for c in range(vol_n.shape[-1]):
            # vol_n is 0 outside the brain; divide by the filtered brain mask to exclude it.
            num = uniform_filter(vol_n[..., c], size=window, mode="constant")
            m = np.where(brain, num / np.maximum(den, 1e-6), 0.0)
            feats.append(m[..., None].astype(np.float32))
    return np.concatenate(feats, axis=-1)


def prepare_volume(vol: np.ndarray, norm: str = "zscore", context=0):
    """Normalise a patient volume and (optionally) add local-mean context features.

    Training and testing MUST both go through this function so that features agree.
    Returns (features (Z, H, W, C'), brain (Z, H, W) bool); C' = 4 or 8.
    """
    vol_n, brain = normalise_volume(vol, norm)
    return add_context(vol_n, brain, context), brain


def extract_voxels(pdir, norm: str = "zscore", z_stride: int = 1, context=0):
    """All brain voxels of one patient as (Y (n, C') float32, labels (n,) int8), optionally
    keeping only every z_stride-th slice (to save memory).  Features are computed on the whole
    volume first (so context windows see their true neighbours) and subsampled afterwards."""
    vol, truth, _ = load_patient(pdir)
    vol, brain = prepare_volume(vol, norm, context)
    sel = brain[::z_stride]
    return vol[::z_stride][sel], truth[::z_stride][sel].astype(np.int8)


def fit_models(voxel_sets, K: int = 5, healthy_components: int = 1, tumour_components: int = 1,
               ridge: float = 1e-3, max_healthy: int = 300_000, max_tumour: int = 200_000,
               seed: int = 0):
    """Fit the class-conditional intensity models from LABELLED training voxels.

    voxel_sets: list of (Y (n, C), labels (n,)) from the training patients only.
    Label 0 (healthy tissue) gets a mixture of `healthy_components` Gaussians (grey matter,
    white matter, CSF, ... are different intensity populations); every tumour label gets a
    mixture of `tumour_components` Gaussians (tumour tissue is heterogeneous too).  With 1
    component this is a plain single Gaussian.

    Returns  models: list of K tuples (weights (M,), means (M, C), covariances (M, C, C))
             pi:     (K,) label frequencies in the brain (the class prior).
    """
    rng = np.random.default_rng(seed)
    C = voxel_sets[0][0].shape[1]
    n = np.zeros(K)
    parts = [[] for _ in range(K)]
    per_set = max(1, max_healthy // len(voxel_sets))
    for Y, t in voxel_sets:
        for k in range(K):
            Yk = Y[t == k]
            n[k] += len(Yk)
            if k == 0 and len(Yk) > per_set:
                Yk = Yk[rng.choice(len(Yk), per_set, replace=False)]
            parts[k].append(Yk.astype(np.float64))
    if np.any(n == 0):
        raise ValueError(f"labels {np.flatnonzero(n == 0).tolist()} never occur in the training patients")
    models = []
    for k in range(K):
        Yk = np.concatenate(parts[k])
        M = healthy_components if k == 0 else tumour_components
        if M > 1 and len(Yk) >= 50 * M:
            cap = max_healthy if k == 0 else max_tumour
            if len(Yk) > cap:
                Yk = Yk[rng.choice(len(Yk), cap, replace=False)]
            gm = GaussianMixture(M, covariance_type="full", reg_covar=ridge,
                                 random_state=seed, max_iter=200).fit(Yk)
            models.append((gm.weights_, gm.means_, gm.covariances_))
        else:
            mu = Yk.mean(axis=0)
            Sigma = np.cov(Yk, rowvar=False) + ridge * np.eye(C)
            models.append((np.ones(1), mu[None, :], Sigma[None, :, :]))
    return models, n / n.sum()


def fit_class_models(pdirs, norm: str = "zscore", K: int = 5, healthy_components: int = 1,
                     tumour_components: int = 1, context=0, z_stride: int = 2,
                     verbose: bool = True):
    """Convenience: read the training patients and fit_models().  Test patients must NOT be here."""
    sets = []
    for pdir in pdirs:
        sets.append(extract_voxels(pdir, norm, z_stride, context))
        if verbose:
            print(f"  read {pdir.name}")
    return fit_models(sets, K=K, healthy_components=healthy_components,
                      tumour_components=tumour_components)


def loglik_points(Ym: np.ndarray, models, pi, prior_power: float = 1.0) -> np.ndarray:
    """log( pi_k^prior_power * p(y | label k) ) for every point, shape (K, n), float32.

    p(y | k) = sum_m w_m N(y; mu_m, Sigma_m)  (a single Gaussian when M = 1).
    prior_power = 1 is the Bayes-consistent choice; < 1 weakens the class prior (a tempering
    heuristic, only to be chosen on validation patients).
    """
    K = len(models)
    C = Ym.shape[1]
    out = np.zeros((K, len(Ym)), dtype=np.float32)
    Ym = Ym.astype(np.float64)
    for k, (w, mu, Sigma) in enumerate(models):
        comps = []
        for m in range(len(w)):
            L = np.linalg.cholesky(Sigma[m])
            z = solve_triangular(L, (Ym - mu[m]).T, lower=True)
            logdet = 2.0 * np.log(np.diag(L)).sum()
            comps.append(np.log(w[m]) - 0.5 * ((z ** 2).sum(axis=0) + logdet + C * np.log(2 * np.pi)))
        out[k] = (logsumexp(np.stack(comps), axis=0) + prior_power * np.log(pi[k])).astype(np.float32)
    return out


def loglik_image(Y: np.ndarray, mask: np.ndarray, models, pi, prior_power: float = 1.0) -> np.ndarray:
    """Per-pixel, per-label log-likelihoods (with class prior) of a slice, shape (K, H, W).

    Y is (H, W, C); pixels outside `mask` get 0 (never used)."""
    K = len(models)
    H, W = mask.shape
    ll = np.zeros((K, H, W), dtype=np.float32)
    ll[:, mask] = loglik_points(Y[mask], models, pi, prior_power)
    return ll


def softmax_marginals(ll: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Exact posterior marginals when beta = 0 (no spatial prior): a softmax over labels."""
    q = np.exp(ll - ll.max(axis=0, keepdims=True))
    q /= q.sum(axis=0, keepdims=True)
    q[:, ~mask] = 0.0
    return q


def region_probabilities(q: np.ndarray, regions=None) -> dict:
    """Posterior probability of each nested region event, from label marginals q (K, ...).

    P(whole) = P(label in {1,2,3,4}),  P(core) = P(label in {1,3,4}),  P(enhancing) = P(label = 4).
    Because core is a subset of whole (and enhancing of core), P(core) <= P(whole) etc.
    """
    regions = DEFAULT_REGIONS if regions is None else regions
    return {name: q[list(labs)].sum(axis=0) for name, labs in regions.items()}


def region_predictions(q: np.ndarray, mask=None, regions=None, thr: float = 0.5) -> dict:
    """Region-wise decision: a pixel is in region R when P(R) > thr (0.5 = most probable choice
    for that yes/no question).  Masks are automatically nested because the probabilities are.

    This differs from taking the single most probable label: when the tumour mass is split
    between several tumour labels, no single tumour label may beat 'healthy' even though
    P(tumour) is large."""
    out = {name: p > thr for name, p in region_probabilities(q, regions).items()}
    if mask is not None:
        out = {name: m & mask for name, m in out.items()}
    return out


# ----------------------------------------------------------------------------
# Gibbs sampling
# ----------------------------------------------------------------------------
def neighbour_counts(onehot: np.ndarray) -> np.ndarray:
    """n_k(i): for each label k and pixel i, how many of its 4 neighbours carry label k."""
    n = np.zeros_like(onehot)
    n[:, 1:, :] += onehot[:, :-1, :]
    n[:, :-1, :] += onehot[:, 1:, :]
    n[:, :, 1:] += onehot[:, :, :-1]
    n[:, :, :-1] += onehot[:, :, 1:]
    return n


def is_zero_beta(beta) -> bool:
    """True when the spatial prior is switched off (beta = 0, or all three nested betas = 0)."""
    return bool(np.all(np.asarray(beta, dtype=float) == 0))


def smoothness_logits(counts: np.ndarray, beta, regions=None) -> np.ndarray:
    """Contribution of the spatial prior to each label's log-conditional, shape (K, H, W).

    counts[k] = number of 4-neighbours currently labelled k (inside the brain).

    beta = float:   ordinary Potts,   beta * 1[x_i = x_j]         ->  beta * counts[k]
    beta = (b_whole, b_core, b_enh): HIERARCHICAL Potts, one smoothness per nested region,

        energy of a neighbour pair = b_whole * 1[both in / both out of 'whole']
                                   + b_core  * 1[both in / both out of 'core']
                                   + b_enh   * 1[both in / both out of 'enhancing']

    so the tumour/healthy boundary, the core boundary and the enhancing boundary can each be
    smoothed by a different amount (thin enhancing rings need much less than the whole tumour).
    A pair that agrees at a level is rewarded; the term for label k counts the neighbours that
    are on the same side as k at that level.
    """
    if np.isscalar(beta):
        return beta * counts
    regions = DEFAULT_REGIONS if regions is None else regions
    total = counts.sum(axis=0)
    out = np.zeros_like(counts)
    for b, name in zip(beta, ("whole", "core", "enhancing")):
        if b == 0:
            continue
        labs = list(regions[name])
        n_in = counts[labs].sum(axis=0)          # neighbours inside this region
        n_out = total - n_in                     # neighbours outside it
        for k in range(counts.shape[0]):
            out[k] += b * (n_in if k in labs else n_out)
    return out


def _parity_masks(mask: np.ndarray):
    ii, jj = np.indices(mask.shape)
    return [((ii + jj) % 2 == p) & mask for p in (0, 1)]


def gibbs_sweep(x: np.ndarray, ll: np.ndarray, beta, parities, rng, regions=None) -> np.ndarray:
    """One exact Gibbs sweep (both checkerboard colours), in place.
    beta is a float (Potts) or a tuple (b_whole, b_core, b_enh) (hierarchical Potts).

    Sampling from a softmax is done with the Gumbel-max trick:
    argmax_k (logit_k + Gumbel noise) has probability softmax(logit)_k.
    """
    K = ll.shape[0]
    for par in parities:
        onehot = np.stack([(x == k) for k in range(K)]).astype(np.float32)   # all-0 outside brain
        logits = ll + smoothness_logits(neighbour_counts(onehot), beta, regions=regions)
        new = np.argmax(logits + rng.gumbel(size=logits.shape).astype(np.float32), axis=0)
        x[par] = new[par]
    return x


def run_gibbs(ll: np.ndarray, beta, mask: np.ndarray, rng, n_chains: int = 4,
              burn: int = 100, samples: int = 200, thin: int = 1, regions=None):
    """Run several chains from over-dispersed starts and accumulate posterior summaries.

    Chain 0 starts at the per-pixel maximum-likelihood labels, the others at uniformly random
    labels.  (Different starts are what make R-hat a meaningful convergence check.)

    Returns a dict:
        q       (K, H, W)  posterior marginals from all kept samples of all chains
        areas   {region name: (n_chains, samples) pixel counts per kept sample}
        last    the final label image of the last chain (for a quick look)
    """
    regions = DEFAULT_REGIONS if regions is None else regions
    K = ll.shape[0]
    parities = _parity_masks(mask)
    counts = np.zeros(ll.shape, dtype=np.float64)
    areas = {name: np.zeros((n_chains, samples)) for name in regions}

    for c in range(n_chains):
        init = np.argmax(ll, axis=0) if c == 0 else rng.integers(K, size=mask.shape)
        x = np.where(mask, init, -1).astype(np.int16)
        for _ in range(burn):
            gibbs_sweep(x, ll, beta, parities, rng)
        for s in range(samples):
            for _ in range(thin):
                gibbs_sweep(x, ll, beta, parities, rng)
            for k in range(K):
                counts[k] += (x == k)
            for name, labs in regions.items():
                areas[name][c, s] = np.isin(x, labs).sum()
    return {"q": counts / (n_chains * samples), "areas": areas, "last": x}
