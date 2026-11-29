"""Validation-only comparison of fixed versus Bayesian Gaussian parameters.

The training GMM supplies empirical-Bayes Normal-Inverse-Wishart priors. Mixture weights and
class frequencies stay fixed; means and covariances are sampled jointly with the slice labels.
No test patients are loaded or evaluated by this script.

Example:
    python experiments/eval_bayesian_params.py HG --norm robust --healthy-components 12 \
        --tumour-components 2 --context 7 --beta-hier 1 0 0 --slices 4
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bayesian import parameter_diagnostics, run_bayesian_gibbs
from src.config import patient_dir
from src.data_io import list_patients, load_patient
from src.diagnostics import effective_sample_size, split_rhat
from src.mrf2d import (DEFAULT_REGIONS, context_name, fit_class_models, loglik_image,
                       prepare_volume, region_predictions, run_gibbs, softmax_marginals,
                       parse_context_spec)


METHODS = ("no prior", "fixed parameters", "sampled parameters")
LABEL_NAMES = ("healthy", "necrosis", "edema", "non-enhancing", "enhancing")


def pick_slices(truth, n_slices, min_pixels=300):
    area = (truth > 0).reshape(truth.shape[0], -1).sum(axis=1)
    candidates = np.flatnonzero(area >= min_pixels)
    if len(candidates) == 0:
        return []
    idx = np.unique(np.linspace(0, len(candidates) - 1, n_slices).round().astype(int))
    return candidates[idx].tolist()


def counts_for(q, truth_z, mask):
    predictions = region_predictions(q, mask)
    result = np.zeros((3, 3), dtype=float)
    for j, (name, labels) in enumerate(DEFAULT_REGIONS.items()):
        target = np.isin(truth_z, labels) & mask
        pred = predictions[name]
        result[j] = ((pred & target).sum(), pred.sum(), target.sum())
    return result


def dice_from_counts(acc):
    return np.where(acc[..., 1] + acc[..., 2] == 0, 1.0,
                    2.0 * acc[..., 0] / np.maximum(acc[..., 1] + acc[..., 2], 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grade", choices=["HG", "LG"])
    ap.add_argument("--n-train", type=int, default=10)
    ap.add_argument("--n-val", type=int, default=4)
    ap.add_argument("--validation-patients", nargs="+", default=None,
                    help="optional subset of the default validation IDs; test IDs are rejected")
    ap.add_argument("--norm", choices=["zscore", "robust"], default="robust")
    ap.add_argument("--healthy-components", type=int, default=12)
    ap.add_argument("--tumour-components", type=int, default=2)
    ap.add_argument("--context", default="7", help="window or multi-scale windows, e.g. 3+7")
    ap.add_argument("--beta-hier", type=float, nargs=3, default=[1.0, 0.0, 0.0])
    ap.add_argument("--prior-power", type=float, default=1.0)
    ap.add_argument("--slices", type=int, default=4)
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--burn", type=int, default=50)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--thin", type=int, default=1)
    ap.add_argument("--label-sweeps-per-param", type=int, default=1,
                    help="number of label-field Gibbs sweeps between parameter updates")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kappa0", type=float, default=10000.0,
                    help="NIW prior strength for training component means")
    ap.add_argument("--dof-offset", type=float, default=1000.0,
                    help="NIW degrees of freedom are feature_dimension + this value")
    args = ap.parse_args()
    args.context = parse_context_spec(args.context)

    ids = list_patients(args.grade)
    if args.n_train + args.n_val > len(ids):
        sys.exit(f"need {args.n_train + args.n_val} patients but {args.grade} has {len(ids)}")
    train = ids[:args.n_train]
    val = ids[args.n_train:args.n_train + args.n_val]
    if args.validation_patients is not None:
        unknown = sorted(set(args.validation_patients) - set(val))
        if unknown:
            ap.error(f"validation-patients must be from {val}; invalid IDs: {unknown}")
        val = args.validation_patients
    print(f"train {train}\nvalidation {val} (no test evaluation)")
    print(f"features: {args.norm}-normalised, healthy M={args.healthy_components}, "
          f"tumour M={args.tumour_components}, context={context_name(args.context)}")
    print(f"prior: hier{tuple(args.beta_hier)}, {args.chains} chains x "
          f"({args.burn} burn + {args.samples} kept), "
          f"{args.label_sweeps_per_param} label sweeps/parameter update, "
          f"NIW kappa0={args.kappa0}, "
          f"dof offset={args.dof_offset}")

    started = time.time()
    print("fitting training GMMs and empirical-Bayes NIW centres ...")
    models, pi = fit_class_models([patient_dir(args.grade, p) for p in train], norm=args.norm,
                                  healthy_components=args.healthy_components,
                                  tumour_components=args.tumour_components,
                                  context=args.context, verbose=False)

    patient_results = []
    all_area_rhat, all_area_ess, all_param_rhat, all_param_ess = [], [], [], []
    for pid in val:
        # Seeds tied to the patient ID make subset runs exactly comparable to full validation.
        patient_key = int(pid) if pid.isdigit() else sum(ord(ch) for ch in pid)
        vol, truth, _ = load_patient(patient_dir(args.grade, pid))
        features, brain = prepare_volume(vol, args.norm, args.context)
        zs = pick_slices(truth, args.slices)
        acc = np.zeros((len(METHODS), len(DEFAULT_REGIONS), 3))
        worst_area_rhat, min_area_ess = 1.0, float("inf")
        class_diagnostics = []
        feature_slices, mask_slices, truth_slices = [], [], []
        print(f"  {pid}: evaluating {len(zs)} tumour slices ...")
        for slice_index, z in enumerate(zs):
            mask = brain[z]
            ll = loglik_image(features[z], mask, models, pi, args.prior_power)
            acc[0] += counts_for(softmax_marginals(ll, mask), truth[z], mask)

            fixed = run_gibbs(ll, tuple(args.beta_hier), mask,
                              np.random.default_rng(args.seed + 1000 * patient_key + slice_index),
                              n_chains=args.chains,
                              burn=args.burn * args.label_sweeps_per_param,
                              samples=args.samples, thin=args.label_sweeps_per_param)
            acc[1] += counts_for(fixed["q"], truth[z], mask)
            feature_slices.append(features[z])
            mask_slices.append(mask)
            truth_slices.append(truth[z])

        # All selected slices for a patient share the same sampled GMM parameters. Their
        # per-slice label fields remain independent except through those shared parameters.
        sampled = run_bayesian_gibbs(
            np.stack(feature_slices), np.stack(mask_slices), tuple(args.beta_hier), models, pi,
            np.random.default_rng(args.seed + 100000 + patient_key),
            n_chains=args.chains, burn=args.burn, samples=args.samples, thin=args.thin,
            label_sweeps_per_param=args.label_sweeps_per_param,
            prior_power=args.prior_power, kappa0=args.kappa0, dof_offset=args.dof_offset)
        for q, truth_z, mask in zip(sampled["q"], truth_slices, mask_slices):
            acc[2] += counts_for(q, truth_z, mask)
        for area_trace in sampled["areas"].values():
            worst_area_rhat = max(worst_area_rhat, split_rhat(area_trace))
            min_area_ess = min(min_area_ess, effective_sample_size(area_trace))
        class_diagnostics = parameter_diagnostics(sampled["parameter_trace"])
        worst_param_rhat = max(rhat for rhat, _ in class_diagnostics)
        min_param_ess = min(ess for _, ess in class_diagnostics)
        dices = dice_from_counts(acc)
        patient_results.append(dices)
        all_area_rhat.append(worst_area_rhat)
        all_area_ess.append(min_area_ess)
        all_param_rhat.append(worst_param_rhat)
        all_param_ess.append(min_param_ess)
        print(f"    Dice none {dices[0].round(3).tolist()}, fixed {dices[1].round(3).tolist()}, "
              f"Bayesian {dices[2].round(3).tolist()}")
        print(f"    area diagnostics: max R-hat {worst_area_rhat:.3f}, min ESS {min_area_ess:.0f}; "
              f"parameter diagnostics: max R-hat {worst_param_rhat:.3f}, "
              f"min ESS {min_param_ess:.0f}")
        if class_diagnostics:
            details = "; ".join(f"{LABEL_NAMES[k]} R-hat {r:.2f}/ESS {e:.0f}"
                                 for k, (r, e) in enumerate(class_diagnostics))
            print(f"    parameter summaries: {details}")

    patient_results = np.asarray(patient_results)
    means = patient_results.mean(axis=0)
    stds = patient_results.std(axis=0, ddof=1) if len(val) > 1 else np.zeros_like(means)
    print("\nVALIDATION patient-level Dice, mean +/- std (whole / core / enhancing)")
    for method, mean, std in zip(METHODS, means, stds):
        print(f"  {method:>20}: " + " / ".join(f"{m:.3f} +/- {s:.3f}" for m, s in zip(mean, std)))
    print(f"\nworst area R-hat across validation patients: {max(all_area_rhat):.3f}; "
          f"minimum area ESS {min(all_area_ess):.0f} of {args.chains * args.samples}")
    print(f"worst parameter R-hat across validation patients: {max(all_param_rhat):.3f}; "
          f"minimum parameter ESS {min(all_param_ess):.0f} of {args.chains * args.samples}")
    print(f"elapsed {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
