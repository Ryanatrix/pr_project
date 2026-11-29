"""Does the spatial prior help?  Plain Potts versus a hierarchical (per-region) Potts prior.

Same patient split as experiments/eval_classifier.py (first n-train patients train the class
models, the next n-val validate, the next n-test test).  For each patient several tumour slices
are segmented with each prior; each nested region (whole / core / enhancing) is decided by
P(region) > 0.5 on the Gibbs posterior marginals.

Priors compared
    none      beta = 0               exact softmax, no spatial prior (the baseline)
    Potts     one beta               every pair of neighbours agrees or not
    hier      (b_whole, b_core, b_enh)   one smoothness per NESTED REGION: the tumour/healthy
              boundary, the core boundary and the enhancing boundary are smoothed separately
              (thin enhancing rings need much less smoothing than the whole tumour)

The best Potts beta and the best hierarchical triple are chosen on the VALIDATION patients only;
the test patients are then used once to compare none / best Potts / best hierarchical.

    python experiments/eval_beta.py HG --norm robust --healthy-components 8 --tumour-components 2 --context 5 --hier
    python experiments/eval_beta.py HG ... --hier --betas 0 0.4 0.8 --bw 0.4 0.8 --bc 0 0.4 --be 0 0.2 --slices 4

Keep the smoothness values moderate: the binary (whole-level) critical value is ln(1+sqrt 2) ~ 0.88.
"""
import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import patient_dir
from src.data_io import list_patients, load_patient
from src.mrf2d import (DEFAULT_REGIONS, fit_class_models, is_zero_beta, loglik_image,
                       context_name, parse_context_spec, prepare_volume, region_predictions,
                       run_gibbs, softmax_marginals)


def spec_name(b):
    if np.isscalar(b):
        return "none" if b == 0 else f"Potts {b:g}"
    return "hier(" + ",".join(f"{x:g}" for x in b) + ")"


def pick_slices(truth, n_slices, min_pixels=300):
    """Up to n_slices evenly spaced slices (axis 0) whose whole-tumour area is >= min_pixels
    (skips the tumour's thin edge slices)."""
    area = (truth > 0).reshape(truth.shape[0], -1).sum(axis=1)
    cand = np.flatnonzero(area >= min_pixels)
    if len(cand) == 0:
        return []
    idx = np.unique(np.linspace(0, len(cand) - 1, n_slices).round().astype(int))
    return cand[idx].tolist()


def slice_counts(q, truth_z, mask):
    """Per region: [overlap, predicted size, expert size] in pixels, for one slice."""
    preds = region_predictions(q, mask)
    out = []
    for n, labs in DEFAULT_REGIONS.items():
        t = np.isin(truth_z, labs) & mask
        out.append([(preds[n] & t).sum(), preds[n].sum(), t.sum()])
    return np.array(out, dtype=float)                          # (3 regions, 3 counts)


def evaluate_patient(pid, grade, models, pi, args, specs, rng):
    """Dice [whole, core, enh] for each prior spec, POOLED over the patient's chosen slices:
    2 * sum(overlap) / (sum(predicted) + sum(expert)).  (Averaging per-slice Dice would be
    dominated by slices at the edge of the tumour, where a region can be empty or tiny.)"""
    vol, truth, _ = load_patient(patient_dir(grade, pid))
    vol, brain = prepare_volume(vol, args.norm, args.context)
    zs = pick_slices(truth, args.slices)
    acc = np.zeros((len(specs), 3, 3))
    for z in zs:
        mask, truth_z = brain[z], truth[z]
        ll = loglik_image(vol[z], mask, models, pi, args.prior_power)
        for i, b in enumerate(specs):
            if is_zero_beta(b):
                q = softmax_marginals(ll, mask)
            else:
                q = run_gibbs(ll, b, mask, rng, n_chains=args.chains, burn=args.burn,
                              samples=args.samples)["q"]
            acc[i] += slice_counts(q, truth_z, mask)
    tp, pr, tr = acc[..., 0], acc[..., 1], acc[..., 2]
    d = np.where(pr + tr == 0, 1.0, 2.0 * tp / np.maximum(pr + tr, 1.0))
    return d, len(zs)                                           # (n_specs, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grade", choices=["HG", "LG"])
    ap.add_argument("--norm", choices=["zscore", "robust"], default="robust")
    ap.add_argument("--healthy-components", type=int, default=8)
    ap.add_argument("--tumour-components", type=int, default=2)
    ap.add_argument("--context", default="5",
                    help="local-mean window size (e.g. 7) or multi-scale windows (e.g. 3+7)")
    ap.add_argument("--prior-power", type=float, default=1.0)
    ap.add_argument("--betas", type=float, nargs="+", default=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
                    help="plain Potts values to try")
    ap.add_argument("--hier", action="store_true", help="also try hierarchical (per-region) priors")
    ap.add_argument("--bw", type=float, nargs="+", default=[0.4, 0.8], help="hier: whole-region betas")
    ap.add_argument("--bc", type=float, nargs="+", default=[0, 0.4], help="hier: core-region betas")
    ap.add_argument("--be", type=float, nargs="+", default=[0, 0.2], help="hier: enhancing-region betas")
    ap.add_argument("--n-train", type=int, default=10)
    ap.add_argument("--n-val", type=int, default=4)
    ap.add_argument("--n-test", type=int, default=4)
    ap.add_argument("--slices", type=int, default=5, help="tumour slices per patient")
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--burn", type=int, default=50)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--validation-only", action="store_true",
                    help="stop after validation; do not evaluate any test patients")
    args = ap.parse_args()
    args.context = parse_context_spec(args.context)

    potts = sorted(set(args.betas) | {0.0})
    hier = [t for t in itertools.product(args.bw, args.bc, args.be)] if args.hier else []
    specs = [float(b) for b in potts] + [tuple(float(x) for x in t) for t in hier]

    ids = list_patients(args.grade)
    need = args.n_train + args.n_val + args.n_test
    if need > len(ids):
        sys.exit(f"need {need} patients but {args.grade} has {len(ids)}")
    train = ids[:args.n_train]
    val = ids[args.n_train:args.n_train + args.n_val]
    test = ids[args.n_train + args.n_val:need]
    print(f"train {train}\nvalidation {val}\ntest {test}  (disjoint)")
    print(f"likelihood: {args.norm} normalisation, healthy mixture M={args.healthy_components}, "
          f"tumour mixture {args.tumour_components}, context window {context_name(args.context)}, "
          f"prior^{args.prior_power}")
    print(f"priors tried: {len(potts)} Potts values and {len(hier)} hierarchical triples\n")

    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    print("fitting class models on the training patients ...")
    models, pi = fit_class_models([patient_dir(args.grade, p) for p in train], norm=args.norm,
                                  healthy_components=args.healthy_components,
                                  tumour_components=args.tumour_components,
                                  context=args.context, verbose=False)

    print(f"validation patients ({args.slices} tumour slices each, {len(specs)} priors) ...")
    val_rows = []
    for p in val:
        r, n = evaluate_patient(p, args.grade, models, pi, args, specs, rng)
        val_rows.append(r)
        print(f"  {p}: {n} slices done ({time.time() - t0:.0f}s elapsed)")
    val_mean = np.mean(val_rows, axis=0)                          # (n_specs, 3)

    print(f"\nVALIDATION Dice, mean over {len(val)} patients (patient-level Dice pooled over the chosen slices)")
    print(f"{'prior':>22} {'whole':>7} {'core':>7} {'enh.':>7} {'mean':>7} {'vs none':>8}")
    base = val_mean[0].mean()
    for b, r in zip(specs, val_mean):
        print(f"{spec_name(b):>22} {r[0]:>7.3f} {r[1]:>7.3f} {r[2]:>7.3f} {r.mean():>7.3f} {r.mean() - base:>+8.3f}")

    n_p = len(potts)
    best_potts = specs[int(np.argmax(val_mean[:n_p].mean(axis=1)))]
    chosen = [0.0]
    if not is_zero_beta(best_potts):
        chosen.append(best_potts)
    if hier:
        best_hier = specs[n_p + int(np.argmax(val_mean[n_p:].mean(axis=1)))]
        chosen.append(best_hier)
    print("\nchosen on validation: " + (", ".join(spec_name(b) for b in chosen[1:]) or "none (no prior won)"))

    if args.validation_only:
        print("\nvalidation-only mode: test patients were not evaluated")
        return

    print(f"\nTEST patients {test}: none vs the chosen priors  (used once)")
    test_rows = []
    for p in test:
        r, _ = evaluate_patient(p, args.grade, models, pi, args, chosen, rng)
        test_rows.append(r)
    test_rows = np.array(test_rows)                               # (patients, chosen, 3)
    print(f"Dice whole / core / enhancing per test patient")
    print(f"{'patient':>8} " + " ".join(f"{spec_name(b):>24}" for b in chosen))
    for p, r in zip(test, test_rows):
        print(f"{p:>8} " + " ".join(f"{r[i, 0]:>7.3f}/{r[i, 1]:.3f}/{r[i, 2]:.3f}      " for i in range(len(chosen))))
    m = test_rows.mean(axis=0)
    print(f"{'mean':>8} " + " ".join(f"{m[i, 0]:>7.3f}/{m[i, 1]:.3f}/{m[i, 2]:.3f}      " for i in range(len(chosen))))

    print("\nchange relative to no spatial prior (mean over test patients +- std), and mean of the 3 regions")
    for i in range(1, len(chosen)):
        gain = test_rows[:, i, :] - test_rows[:, 0, :]
        print(f"  {spec_name(chosen[i]):>20}: " + ", ".join(
            f"{n} {gain[:, j].mean():+.3f} +- {gain[:, j].std(ddof=1):.3f}" for j, n in enumerate(DEFAULT_REGIONS))
              + f"   | all-region mean {gain.mean():+.3f}; helped {int((gain.mean(axis=1) > 0).sum())} of {len(test)} patients")
    if len(chosen) == 1:
        print("  (no spatial prior won on validation)")
    print("\nWith only a few patients, differences of ~0.01 are within noise; the validation gain of the "
          "chosen prior is optimistic because it was selected on those same patients.")


if __name__ == "__main__":
    main()
