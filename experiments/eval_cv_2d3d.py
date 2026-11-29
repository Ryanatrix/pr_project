"""Patient-level out-of-fold evaluation for LG/HG and 2D versus 3D MRFs.

This is a fixed-configuration cross-validation comparison: every patient is held
out once, while class models are fitted on the other folds. The configuration
must be chosen before this run; folds are not used to tune hyperparameters.

Examples (start with a small pilot, then increase chains/samples):
    python experiments/eval_cv_2d3d.py LG --folds 5 --geometry 2d 3d --context 7
    python experiments/eval_cv_2d3d.py HG --folds 5 --geometry 2d 3d --context 7

For HG the default cross-validation cohort excludes patients 0011-0015, 0022,
0024 and 0025, which were used for prior selection or the earlier test study.
This prevents those earlier results from leaking into the out-of-fold estimate.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import patient_dir
from src.data_io import list_patients, load_patient
from src.diagnostics import effective_sample_size, split_rhat
from src.mrf2d import (DEFAULT_REGIONS, fit_class_models, loglik_image, parse_context_spec,
                       prepare_volume, region_predictions, run_gibbs)
from src.mrf3d import loglik_volume, run_gibbs_3d


def patient_counts(q, truth, mask):
    pred = region_predictions(q, mask)
    out = []
    for name, labels in DEFAULT_REGIONS.items():
        target = np.isin(truth, labels) & mask
        out.append((int((pred[name] & target).sum()), int(pred[name].sum()), int(target.sum())))
    return np.asarray(out, dtype=np.int64)


def dice_from_counts(c):
    den = c[:, 1] + c[:, 2]
    return np.where(den == 0, 1.0, 2.0 * c[:, 0] / np.maximum(den, 1))


def evaluate_2d(features, truth, brain, models, pi, args, beta, seed):
    totals = np.zeros((3, 3), dtype=np.int64)
    area_traces = {name: [] for name in DEFAULT_REGIONS}
    for z in range(brain.shape[0]):
        mask = brain[z]
        if not mask.any():
            continue
        ll = loglik_image(features[z], mask, models, pi, args.prior_power)
        out = run_gibbs(ll, beta, mask, np.random.default_rng(seed + z),
                        n_chains=args.chains, burn=args.burn,
                        samples=args.samples, thin=args.thin)
        totals += patient_counts(out["q"], truth[z], mask)
        for name in area_traces:
            area_traces[name].append(out["areas"][name])
    return dice_from_counts(totals), area_traces


def evaluate_3d(ll, truth, brain, args, beta, seed):
    out = run_gibbs_3d(ll, beta, brain, np.random.default_rng(seed),
                       n_chains=args.chains, burn=args.burn,
                       samples=args.samples, thin=args.thin)
    totals = np.zeros((3, 3), dtype=np.int64)
    for z in range(brain.shape[0]):
        totals += patient_counts(out["q"][:, z], truth[z], brain[z])
    return dice_from_counts(totals), out["areas"]


def trace_diagnostics(traces):
    # 2D traces from separate slices are independent chains, not one long chain.
    vals = []
    for parts in traces.values():
        vals.extend(parts if isinstance(parts, list) else [parts])
    if not vals:
        return float("nan"), float("nan")
    return max(split_rhat(v) for v in vals), min(effective_sample_size(v) for v in vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grade", choices=["HG", "LG"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold-selection", type=int, nargs="+", default=None,
                    help="one-based folds to run from the deterministic fold split; useful for a convergence pilot")
    ap.add_argument("--patient-ids", nargs="+", default=None,
                    help="explicit cohort for folds; by default HG excludes earlier tuning/test patients")
    ap.add_argument("--geometry", nargs="+", choices=["2d", "3d"], default=["2d", "3d"])
    ap.add_argument("--norm", choices=["robust", "zscore"], default="robust")
    ap.add_argument("--healthy-components", type=int, default=12)
    ap.add_argument("--tumour-components", type=int, default=2)
    ap.add_argument("--context", default="7")
    ap.add_argument("--beta-hier", type=float, nargs=3, default=[1.0, 0.0, 0.0])
    ap.add_argument("--prior-power", type=float, default=1.0)
    ap.add_argument("--train-z-stride", type=int, default=2)
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--burn", type=int, default=20)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--thin", type=int, default=1)
    ap.add_argument("--seed", type=int, default=240301)
    ap.add_argument("--output-dir", type=Path,
                    default=Path(__file__).resolve().parents[1] / "results" / "cross_validation")
    args = ap.parse_args()
    args.context = parse_context_spec(args.context)
    all_ids = list_patients(args.grade)
    if args.patient_ids is not None:
        unknown = sorted(set(args.patient_ids) - set(all_ids))
        if unknown:
            ap.error(f"unknown {args.grade} patient IDs: {unknown}")
        ids = [pid for pid in all_ids if pid in set(args.patient_ids)]
    elif args.grade == "HG":
        excluded = {"0011", "0012", "0013", "0014", "0015", "0022", "0024", "0025"}
        ids = [pid for pid in all_ids if pid not in excluded]
        print(f"HG CV cohort excludes earlier tuning/test patients {sorted(excluded)}")
    else:
        ids = all_ids
    if args.folds < 2 or args.folds > len(ids):
        ap.error(f"--folds must be between 2 and {len(ids)} for {args.grade}")
    if args.chains < 2:
        ap.error("use at least two chains for convergence diagnostics")
    if args.healthy_components < 1 or args.tumour_components < 1 or args.train_z_stride < 1:
        ap.error("mixture counts and training z-stride must be positive")

    folds = [list(x) for x in np.array_split(np.asarray(ids), args.folds)]
    if args.fold_selection is not None:
        invalid = sorted(set(args.fold_selection) - set(range(1, args.folds + 1)))
        if invalid:
            ap.error(f"fold indices must be between 1 and {args.folds}: {invalid}")
        selected_folds = set(args.fold_selection)
    else:
        selected_folds = set(range(1, args.folds + 1))
    print(f"{args.grade} patient-level {args.folds}-fold cross-validation")
    print(f"Cohort ({len(ids)} patients): {ids}")
    print("Each patient appears in exactly one held-out fold; no patient volumes are split.")
    print("Fixed configuration (do not tune it using these out-of-fold results):")
    print(f"  norm={args.norm}, healthy M={args.healthy_components}, tumour Mt={args.tumour_components}, "
          f"context={args.context}, hierarchical beta={tuple(args.beta_hier)}")
    geometry = [g for g in ("2d", "3d") if g in args.geometry]
    print(f"  geometries={geometry}, chains={args.chains}, burn={args.burn}, "
          f"samples={args.samples}, train z-stride={args.train_z_stride}")
    if args.fold_selection is not None:
        print(f"Convergence pilot: executing fold(s) {sorted(selected_folds)} only.")

    rows = {g: [] for g in geometry}
    all_diag = {g: [] for g in geometry}
    started = time.time()
    for fold_idx, held_out in enumerate(folds):
        if fold_idx + 1 not in selected_folds:
            continue
        train = [p for p in ids if p not in held_out]
        print(f"\nFold {fold_idx + 1}/{args.folds}: train {len(train)} patients, held out {held_out}")
        models, pi = fit_class_models(
            [patient_dir(args.grade, p) for p in train], norm=args.norm,
            healthy_components=args.healthy_components, tumour_components=args.tumour_components,
            context=args.context, z_stride=args.train_z_stride, verbose=False)
        for pid in held_out:
            vol, truth, _ = load_patient(patient_dir(args.grade, pid))
            features, brain = prepare_volume(vol, args.norm, args.context)
            del vol
            if brain.any():
                coords = np.where(brain)
                bounds = tuple(slice(int(axis.min()), int(axis.max()) + 1) for axis in coords)
                features = features[bounds].copy()
                brain = brain[bounds].copy()
                truth = truth[bounds].copy()
            patient_seed = args.seed + 10000 * fold_idx + int(pid) if pid.isdigit() else args.seed + 10000 * fold_idx
            for geom in geometry:
                print(f"  {pid}: {geom} full-volume inference ...", flush=True)
                inference_started = time.time()
                if geom == "2d":
                    d, traces = evaluate_2d(features, truth, brain, models, pi, args,
                                            tuple(args.beta_hier), patient_seed)
                else:
                    ll = loglik_volume(features, brain, models, pi, args.prior_power)
                    features = None
                    d, traces = evaluate_3d(ll, truth, brain, args,
                                            tuple(args.beta_hier), patient_seed)
                    del ll
                rhat, ess = trace_diagnostics(traces)
                rows[geom].append((pid, d))
                all_diag[geom].append((rhat, ess))
                print(f"    Dice whole/core/enhancing: {d[0]:.3f}/{d[1]:.3f}/{d[2]:.3f}; "
                      f"area max R-hat {rhat:.3f}, min ESS {ess:.0f}; "
                      f"elapsed {time.time() - inference_started:.0f}s", flush=True)
            del features, brain, truth
        del models, pi

    print("\nOUT-OF-FOLD PATIENT-LEVEL RESULTS")
    for geom in geometry:
        vals = np.stack([r[1] for r in rows[geom]])
        mean = vals.mean(axis=0)
        std = vals.std(axis=0, ddof=1) if len(vals) > 1 else np.zeros(3)
        rhat = max(d[0] for d in all_diag[geom])
        ess = min(d[1] for d in all_diag[geom])
        print(f"{geom}: whole {mean[0]:.3f} +/- {std[0]:.3f}, core {mean[1]:.3f} +/- {std[1]:.3f}, "
              f"enhancing {mean[2]:.3f} +/- {std[2]:.3f}; worst area R-hat {rhat:.3f}, "
              f"minimum ESS {ess:.0f}")
    if set(geometry) == {"2d", "3d"}:
        wide = {g: {pid: d for pid, d in rows[g]} for g in geometry}
        paired_ids = [pid for pid in ids if pid in wide["2d"] and pid in wide["3d"]]
        delta = np.stack([wide["3d"][pid] - wide["2d"][pid] for pid in paired_ids])
        print("3D minus 2D Dice (paired patient mean +/- SD): " + ", ".join(
            f"{name} {delta[:, i].mean():+.3f} +/- {delta[:, i].std(ddof=1):.3f}"
            for i, name in enumerate(DEFAULT_REGIONS)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    geometry_tag = "-".join(geometry)
    context_tag = str(args.context).replace(" ", "")
    fold_tag = "" if args.fold_selection is None else "_folds" + "-".join(map(str, sorted(selected_folds)))
    output_path = args.output_dir / f"cv_{args.grade}_{args.folds}fold_{geometry_tag}_ctx{context_tag}{fold_tag}.csv"
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["grade", "fold", "patient", "geometry", "dice_whole", "dice_core",
                         "dice_enhancing", "area_max_rhat", "area_min_ess", "norm",
                         "healthy_components", "tumour_components", "context", "beta_hier",
                         "chains", "burn", "samples"])
        for geom in geometry:
            for (pid, values), (rhat, ess) in zip(rows[geom], all_diag[geom]):
                fold_number = next(i + 1 for i, group in enumerate(folds) if pid in group)
                writer.writerow([args.grade, fold_number, pid, geom, *[f"{x:.6f}" for x in values],
                                 f"{rhat:.6f}", f"{ess:.2f}", args.norm,
                                 args.healthy_components, args.tumour_components, context_tag,
                                 ";".join(map(str, args.beta_hier)), args.chains, args.burn, args.samples])
    print(f"Saved per-patient results to {output_path}")
    print(f"Elapsed {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
