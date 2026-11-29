"""Validation-only probability calibration for nested BRATS tumour regions.

Uses the fixed HG validation split, chosen MRF configuration, and one selected
hierarchical prior. It reports Brier scores, equal-width reliability bins, area
interval coverage, and MCMC diagnostics. Pixels are spatially dependent, so the
pixel-level reliability curve is descriptive rather than an independent-sample
confidence statement.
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
from src.metrics import brier_score, reliability_bins
from src.mrf2d import (DEFAULT_REGIONS, fit_class_models, loglik_image,
                       parse_context_spec, prepare_volume, region_probabilities,
                       run_gibbs)


def pick_slices(truth, n_slices, min_pixels=300):
    """Evenly select tumour slices with at least min_pixels of whole tumour."""
    area = (truth > 0).reshape(truth.shape[0], -1).sum(axis=1)
    candidates = np.flatnonzero(area >= min_pixels)
    if len(candidates) == 0:
        return []
    positions = np.unique(np.linspace(0, len(candidates) - 1, n_slices).round().astype(int))
    return candidates[positions].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grade", choices=["HG", "LG"], default="HG", nargs="?")
    ap.add_argument("--n-train", type=int, default=10)
    ap.add_argument("--n-val", type=int, default=4)
    ap.add_argument("--validation-patients", nargs="+", default=None,
                    help="subset of the default validation IDs only; test IDs are rejected")
    ap.add_argument("--norm", choices=["robust", "zscore"], default="robust")
    ap.add_argument("--healthy-components", type=int, default=12)
    ap.add_argument("--tumour-components", type=int, default=2)
    ap.add_argument("--context", default="7")
    ap.add_argument("--beta-hier", type=float, nargs=3, default=[1.0, 0.4, 0.0])
    ap.add_argument("--prior-power", type=float, default=1.0)
    ap.add_argument("--slices", type=int, default=4)
    ap.add_argument("--min-tumour-pixels", type=int, default=300)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--burn", type=int, default=100)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--thin", type=int, default=1)
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--seed", type=int, default=240301)
    ap.add_argument("--output-dir", type=Path,
                    default=Path(__file__).resolve().parents[1] / "results" / "calibration")
    args = ap.parse_args()
    args.context = parse_context_spec(args.context)
    if args.n_train < 1 or args.n_val < 1 or args.slices < 1:
        ap.error("n-train, n-val, and slices must be positive")
    if args.chains < 2 or args.samples < 4 or args.burn < 0 or args.thin < 1:
        ap.error("use at least 2 chains, 4 samples, non-negative burn, and positive thinning")
    if args.bins < 1:
        ap.error("bins must be positive")

    ids = list_patients(args.grade)
    if args.n_train + args.n_val > len(ids):
        ap.error(f"need {args.n_train + args.n_val} patients but {args.grade} has {len(ids)}")
    train = ids[:args.n_train]
    val = ids[args.n_train:args.n_train + args.n_val]
    if args.validation_patients is not None:
        invalid = sorted(set(args.validation_patients) - set(val))
        if invalid:
            ap.error(f"validation-patients must be from {val}; invalid IDs: {invalid}")
        val = [pid for pid in val if pid in set(args.validation_patients)]
    if not val:
        ap.error("no validation patients selected")

    print(f"train {train}\nvalidation {val} (test patients will not be evaluated)")
    print(f"fixed model: {args.norm}, healthy M={args.healthy_components}, tumour M={args.tumour_components}, "
          f"context={args.context}, hierarchical beta={tuple(args.beta_hier)}")
    print(f"sampling: {args.chains} chains x ({args.burn} burn + {args.samples} kept), "
          f"{args.slices} slices/patient; {args.bins} reliability bins")

    started = time.time()
    models, pi = fit_class_models([patient_dir(args.grade, p) for p in train], norm=args.norm,
                                  healthy_components=args.healthy_components,
                                  tumour_components=args.tumour_components,
                                  context=args.context, verbose=False)

    # Store only compact per-bin sufficient statistics, not all voxel probabilities.
    global_prob_sum = {name: np.zeros(args.bins) for name in DEFAULT_REGIONS}
    global_target_sum = {name: np.zeros(args.bins) for name in DEFAULT_REGIONS}
    global_count = {name: np.zeros(args.bins, dtype=np.int64) for name in DEFAULT_REGIONS}
    metric_rows = []
    max_rhat = {name: 1.0 for name in DEFAULT_REGIONS}
    min_ess = {name: float("inf") for name in DEFAULT_REGIONS}

    for patient_index, pid in enumerate(val):
        volume, truth, _ = load_patient(patient_dir(args.grade, pid))
        features, brain = prepare_volume(volume, args.norm, args.context)
        zs = pick_slices(truth, args.slices, args.min_tumour_pixels)
        if not zs:
            print(f"  {pid}: no slices met the tumour-size threshold; skipped")
            continue
        brier_sums = {name: 0.0 for name in DEFAULT_REGIONS}
        pixel_count = 0
        area_draws = {name: None for name in DEFAULT_REGIONS}
        truth_area = {name: 0 for name in DEFAULT_REGIONS}
        patient_rhat = {name: 1.0 for name in DEFAULT_REGIONS}
        patient_ess = {name: float("inf") for name in DEFAULT_REGIONS}

        print(f"  {pid}: selected slices {zs}", flush=True)
        for slice_index, z in enumerate(zs):
            mask = brain[z]
            ll = loglik_image(features[z], mask, models, pi, args.prior_power)
            rng = np.random.default_rng(args.seed + 10000 * patient_index + int(pid) + int(z))
            out = run_gibbs(ll, tuple(args.beta_hier), mask, rng,
                            n_chains=args.chains, burn=args.burn,
                            samples=args.samples, thin=args.thin)
            probs = region_probabilities(out["q"])
            valid_count = int(mask.sum())
            pixel_count += valid_count
            for name, labels in DEFAULT_REGIONS.items():
                target = np.isin(truth[z], labels)
                # Marginal accumulation can exceed one by machine round-off only.
                p = np.clip(probs[name], 0.0, 1.0)
                brier_sums[name] += brier_score(p, target, mask) * valid_count
                bins = reliability_bins(p, target, args.bins, mask)
                for b, row in enumerate(bins):
                    _, _, mean_p, observed, count = row
                    if count:
                        global_prob_sum[name][b] += mean_p * count
                        global_target_sum[name][b] += observed * count
                        global_count[name][b] += count
                truth_area[name] += int((target & mask).sum())
                draws = out["areas"][name]
                area_draws[name] = draws.copy() if area_draws[name] is None else area_draws[name] + draws
                rhat = split_rhat(draws)
                ess = effective_sample_size(draws)
                patient_rhat[name] = max(patient_rhat[name], rhat)
                patient_ess[name] = min(patient_ess[name], ess)
                max_rhat[name] = max(max_rhat[name], rhat)
                min_ess[name] = min(min_ess[name], ess)
            del ll, out, probs

        for name in DEFAULT_REGIONS:
            brier = brier_sums[name] / max(pixel_count, 1)
            prevalence = truth_area[name] / max(pixel_count, 1)
            baseline_brier = prevalence * (1.0 - prevalence)
            brier_skill = 1.0 - brier / baseline_brier if baseline_brier > 0 else float("nan")
            draws = area_draws[name].reshape(-1)
            lower, upper = np.quantile(draws, [0.025, 0.975])
            mean_area = float(draws.mean())
            covered = bool(lower <= truth_area[name] <= upper)
            metric_rows.append({
                "grade": args.grade, "patient": pid, "region": name,
                "brier": f"{brier:.8f}", "event_prevalence": f"{prevalence:.8f}",
                "prevalence_baseline_brier": f"{baseline_brier:.8f}",
                "brier_skill": f"{brier_skill:.8f}", "expert_area": truth_area[name],
                "posterior_area_mean": f"{mean_area:.2f}",
                "area_ci_lower": f"{lower:.2f}", "area_ci_upper": f"{upper:.2f}",
                "area_interval_covers_truth": int(covered),
                "area_max_rhat": f"{patient_rhat[name]:.6f}",
                "area_min_ess": f"{patient_ess[name]:.2f}", "slices": len(zs),
                "brain_pixels": pixel_count,
            })
        print(f"    completed {len(zs)} slices; elapsed {time.time() - started:.0f}s", flush=True)
        del volume, truth, features, brain

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / f"calibration_{args.grade}_validation.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)

    reliability_path = args.output_dir / f"reliability_{args.grade}_validation.csv"
    with reliability_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["region", "bin_lower", "bin_upper", "mean_predicted", "observed_frequency", "pixels"])
        edges = np.linspace(0.0, 1.0, args.bins + 1)
        for name in DEFAULT_REGIONS:
            for b in range(args.bins):
                count = int(global_count[name][b])
                mean_p = global_prob_sum[name][b] / count if count else ""
                observed = global_target_sum[name][b] / count if count else ""
                writer.writerow([name, edges[b], edges[b + 1], mean_p, observed, count])

    print("\nVALIDATION CALIBRATION (mean patient Brier +/- SD; area interval coverage)")
    summary_rows = []
    for name in DEFAULT_REGIONS:
        vals = [float(row["brier"]) for row in metric_rows if row["region"] == name]
        baselines = [float(row["prevalence_baseline_brier"]) for row in metric_rows if row["region"] == name]
        cover = [int(row["area_interval_covers_truth"]) for row in metric_rows if row["region"] == name]
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        ece_weights = global_count[name] / max(int(global_count[name].sum()), 1)
        bin_p = np.divide(global_prob_sum[name], global_count[name],
                          out=np.zeros(args.bins), where=global_count[name] > 0)
        bin_y = np.divide(global_target_sum[name], global_count[name],
                          out=np.zeros(args.bins), where=global_count[name] > 0)
        ece = float(np.sum(ece_weights * np.abs(bin_p - bin_y)))
        brier_mean = float(np.mean(vals))
        baseline_mean = float(np.mean(baselines))
        brier_skill = 1.0 - brier_mean / baseline_mean if baseline_mean > 0 else float("nan")
        cover_rate = float(np.mean(cover)) if cover else float("nan")
        summary_rows.append({
            "grade": args.grade, "region": name, "mean_patient_brier": f"{brier_mean:.8f}",
            "sd_patient_brier": f"{sd:.8f}", "mean_prevalence_baseline_brier": f"{baseline_mean:.8f}",
            "brier_skill_vs_patient_prevalence": f"{brier_skill:.8f}",
            "pooled_pixel_ece": f"{ece:.8f}", "area_interval_coverage": f"{sum(cover)}/{len(cover)}",
            "worst_area_rhat": f"{max_rhat[name]:.6f}", "minimum_area_ess": f"{min_ess[name]:.2f}",
        })
        print(f"  {name:10s}: Brier {np.mean(vals):.5f} +/- {sd:.5f}; "
              f"skill vs prevalence {brier_skill:+.3f}, ECE {ece:.4f}; "
              f"area interval coverage {sum(cover)}/{len(cover)}; "
              f"worst R-hat {max_rhat[name]:.3f}; minimum ESS {min_ess[name]:.0f}")
    summary_path = args.output_dir / f"calibration_summary_{args.grade}_validation.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved {metrics_path}")
    print(f"Saved {summary_path}")
    print(f"Saved {reliability_path}")
    print(f"Elapsed {time.time() - started:.0f}s")

    # Plot the pooled reliability bins when matplotlib is available.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 6.0))
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfect calibration")
        for name in DEFAULT_REGIONS:
            counts = global_count[name]
            take = counts > 0
            if take.any():
                xp = global_prob_sum[name][take] / counts[take]
                yp = global_target_sum[name][take] / counts[take]
                ax.plot(xp, yp, marker="o", label=name)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
               ylabel="Observed event frequency", title=f"{args.grade} validation reliability")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        figure_path = args.output_dir / f"reliability_{args.grade}_validation.png"
        fig.savefig(figure_path, dpi=180)
        plt.close(fig)
        print(f"Saved {figure_path}")
    except ImportError:
        print("matplotlib unavailable; reliability CSV files were still written")


if __name__ == "__main__":
    main()
