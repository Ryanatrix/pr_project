"""Which per-voxel intensity model is best?  (no spatial prior yet, i.e. beta = 0)

Patients are split by ID into disjoint train / validation / test groups:

    train       fit the class models
    validation  compare the model variants, pick one, and look at its mistakes   <- all tuning
    test        report the single chosen variant, once                           <- never used
                                                                                     for a choice
Variants differ in
    M    Gaussians for the healthy class (grey matter / white matter / CSF are different populations)
    Mt   Gaussians per tumour label (tumour tissue is heterogeneous too)
    ctx  window size of the local-mean context features (0 = a voxel's own intensities only)
Normalisation is robust (median / MAD) and the class prior has its normal strength.

Decision rule: each nested region (whole / core / enhancing) is decided by P(region) > 0.5;
the single-label argmax rule is shown for comparison.

Dice is computed in 3D over every `z_stride`-th slice of each patient, for the nested
BRATS regions: whole (labels 1-4), core (1,3,4) and enhancing (4).

For the four-class experiment, pass --merge-labels-1-3. Original labels 1 and 3 are merged
into one core class; original labels 0, 2 and 4 become classes 0, 2 and 3 respectively.
Use --validation-only to avoid evaluating the test patients during model selection.

    python experiments/eval_classifier.py HG
    python experiments/eval_classifier.py HG --n-train 10 --n-val 4 --n-test 4 --z-stride 2
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import patient_dir
from src.data_io import list_patients
from src.metrics import dice, precision_recall
from src.mrf2d import (DEFAULT_REGIONS, extract_voxels, fit_models, loglik_points,
                       context_name, parse_context_spec, region_predictions)

NORM = "robust"
VARIANTS = [
    dict(M=1, Mt=1, ctx=0),      # a single Gaussian per label (the first model)
    dict(M=4, Mt=1, ctx=0),      # healthy mixture: the best model so far
    dict(M=4, Mt=2, ctx=0),      # + a mixture per tumour label
    dict(M=4, Mt=1, ctx=5),      # + local-mean context features (5x5x5 window)
    dict(M=4, Mt=2, ctx=5),
    dict(M=8, Mt=2, ctx=5),
]
LABELS = ["healthy", "necrosis", "edema", "non-enh", "enhancing"]
MERGED_LABELS = ["healthy", "core (necrosis/non-enh)", "edema", "enhancing"]
MERGED_REGIONS = {"whole": (1, 2, 3), "core": (1, 3), "enhancing": (3,)}


def merge_label_1_3(data):
    """Map original labels [0,1,2,3,4] to [0,1,2,1,3] in extracted voxel sets."""
    merged = []
    for Y, labels in data:
        mapped = labels.copy()
        mapped[labels == 3] = 1
        mapped[labels == 4] = 3
        merged.append((Y, mapped))
    return merged


def name(v):
    return f"healthy M={v['M']}  tumour Mt={v['Mt']}  context={context_name(v['ctx'])}"


def evaluate(models, pi, data, regions=DEFAULT_REGIONS):
    """Per patient: Dice [whole, core, enh] under the region rule, the argmax rule, and
    (precision, recall) of the whole-tumour region.  Returns an array (n_patients, 8)."""
    rows = []
    for Y, t in data:
        ll = loglik_points(Y, models, pi)
        q = softmax(ll, axis=0)
        pred_arg = ll.argmax(axis=0)
        pred_reg = region_predictions(q, regions=regions)
        d_reg, d_arg = [], []
        for rname, labs in regions.items():
            tr = np.isin(t, labs)
            d_reg.append(dice(pred_reg[rname], tr))
            d_arg.append(dice(np.isin(pred_arg, labs), tr))
        pr, rc = precision_recall(pred_reg["whole"], np.isin(t, regions["whole"]))
        rows.append(d_reg + d_arg + [pr, rc])
    return np.array(rows)


def confusion(models, pi, data, K=5):
    """Counts[expert label, predicted label] for the single-label argmax classifier."""
    conf = np.zeros((K, K))
    for Y, t in data:
        pred = loglik_points(Y, models, pi).argmax(axis=0)
        conf += np.bincount(t.astype(int) * K + pred, minlength=K * K).reshape(K, K)
    return conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grade", choices=["HG", "LG"])
    ap.add_argument("--n-train", type=int, default=10)
    ap.add_argument("--n-val", type=int, default=4)
    ap.add_argument("--n-test", type=int, default=4)
    ap.add_argument("--z-stride", type=int, default=2, help="use every k-th slice (saves memory/time)")
    ap.add_argument("--merge-labels-1-3", action="store_true",
                    help="merge necrosis (1) and non-enhancing tumour (3) into one class")
    ap.add_argument("--validation-only", action="store_true",
                    help="stop after validation; do not evaluate test patients")
    ap.add_argument("--contexts", nargs="+", default=None,
                    help="context specs for a Cartesian grid; use 3+7 for multi-scale features")
    ap.add_argument("--healthy-mixtures", type=int, nargs="+", default=None,
                    help="healthy Gaussian mixture sizes for a Cartesian tuning grid")
    ap.add_argument("--tumour-mixtures", type=int, nargs="+", default=None,
                    help="tumour Gaussian mixture sizes for a Cartesian tuning grid")
    args = ap.parse_args()

    grid_args = (args.contexts, args.healthy_mixtures, args.tumour_mixtures)
    if any(value is not None for value in grid_args) and not all(value is not None for value in grid_args):
        ap.error("--contexts, --healthy-mixtures, and --tumour-mixtures must be supplied together")
    variants = VARIANTS
    if all(value is not None for value in grid_args):
        context_specs = [parse_context_spec(value) for value in args.contexts]
        variants = [dict(M=m, Mt=mt, ctx=ctx)
                    for ctx in context_specs
                    for m in args.healthy_mixtures
                    for mt in args.tumour_mixtures]

    regions = MERGED_REGIONS if args.merge_labels_1_3 else DEFAULT_REGIONS
    labels = MERGED_LABELS if args.merge_labels_1_3 else LABELS
    K = len(labels)
    if args.merge_labels_1_3:
        print("four-class mode: labels 1 and 3 merged into core non-enhancing tumour")

    ids = list_patients(args.grade)
    need = args.n_train + args.n_val + args.n_test
    if need > len(ids):
        sys.exit(f"need {need} patients but {args.grade} has {len(ids)}")
    train = ids[:args.n_train]
    val = ids[args.n_train:args.n_train + args.n_val]
    test = ids[args.n_train + args.n_val:need]
    print(f"train {train}\nvalidation {val}\ntest {test}  (disjoint)\n")

    def load(pids, ctx):
        data = [extract_voxels(patient_dir(args.grade, p), NORM, args.z_stride, ctx)
                for p in pids]
        return merge_label_1_3(data) if args.merge_labels_1_3 else data
    fitted, results = {}, {}
    t0 = time.time()
    contexts = sorted({v["ctx"] for v in variants}, key=context_name)
    for ctx in contexts:
        print(f"[context {context_name(ctx)}] reading {len(train) + len(val)} patients ...")
        tr, va = load(train, ctx), load(val, ctx)
        for v in (v for v in variants if v["ctx"] == ctx):
            print(f"   fitting + validating: {name(v)}  ({time.time() - t0:.0f}s)")
            models, pi = fit_models(tr, K=K, healthy_components=v["M"], tumour_components=v["Mt"])
            fitted[name(v)] = (models, pi)
            results[name(v)] = evaluate(models, pi, va, regions=regions).mean(axis=0)
        del tr, va
    print(f"  ({time.time() - t0:.0f}s)\n")

    print(f"VALIDATION Dice (mean over {len(val)} patients, no spatial prior)")
    print(f"{'':<40} {'------ region rule ------':>30}   {'argmax':>7}")
    print(f"{'variant':<40} {'whole':>7} {'core':>7} {'enh.':>7} {'mean':>7}   {'mean':>7}")
    for v in variants:
        r = results[name(v)]
        print(f"{name(v):<40} {r[0]:>7.3f} {r[1]:>7.3f} {r[2]:>7.3f} {r[:3].mean():>7.3f}   {r[3:6].mean():>7.3f}")

    best = max(variants, key=lambda v: results[name(v)][:3].mean())
    print(f"\nbest on validation (region rule): {name(best)}")
    models, pi = fitted[name(best)]

    # ---- where does the chosen model go wrong?  (validation patients only) ----
    conf = confusion(models, pi, load(val, best["ctx"]), K=K)
    print("\nVALIDATION confusion matrix of the best model (single-label argmax); each row = the expert label,")
    print("entries = % of that label's voxels predicted as each label")
    print(f"{'expert \\ predicted':>20} " + " ".join(f"{l:>22}" for l in labels))
    for k, l in enumerate(labels):
        row = 100.0 * conf[k] / max(conf[k].sum(), 1)
        print(f"{l:>20} " + " ".join(f"{x:>22.1f}" for x in row))
    print("A large 'healthy' column for a tumour row means that tumour tissue is being missed.")

    if args.validation_only:
        print("\nvalidation-only mode: test patients were not evaluated")
        return

    # ---- the one test evaluation -------------------------------------------------
    te = evaluate(models, pi, load(test, best["ctx"]), regions=regions)
    print(f"\nTEST of that variant, patients {test} (the only time the test patients are used)")
    print(f"{'patient':>8} {'whole':>7} {'core':>7} {'enh.':>7}   {'whole precision':>16} {'whole recall':>13}")
    for p, r in zip(test, te):
        print(f"{p:>8} {r[0]:>7.3f} {r[1]:>7.3f} {r[2]:>7.3f}   {r[6]:>16.3f} {r[7]:>13.3f}")
    print(f"{'mean':>8} {te[:, 0].mean():>7.3f} {te[:, 1].mean():>7.3f} {te[:, 2].mean():>7.3f}   "
          f"{te[:, 6].mean():>16.3f} {te[:, 7].mean():>13.3f}")
    print(f"{'std':>8} {te[:, 0].std(ddof=1):>7.3f} {te[:, 1].std(ddof=1):>7.3f} {te[:, 2].std(ddof=1):>7.3f}")
    print(f"(same patients with the single-label argmax rule: whole {te[:, 3].mean():.3f}, "
          f"core {te[:, 4].mean():.3f}, enh. {te[:, 5].mean():.3f})")
    print("low recall = tumour is being missed; low precision = healthy tissue is labelled tumour")

    print("\nuse these settings in the other experiments:")
    s = (f"--norm {NORM} --healthy-components {best['M']} --tumour-components {best['Mt']} "
         f"--context {context_name(best['ctx'])}")
    print(f"  python experiments/run_slice.py {args.grade} <test id> {s}")
    print(f"  python experiments/eval_beta.py {args.grade} {s}")


if __name__ == "__main__":
    main()
