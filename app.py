"""Small local desktop viewer for the BRATS MRF segmentation project.

Run from the repository root with ``python app.py``. The UI uses the fixed training split
and offers validation/test patients for inspection. Choose hyperparameters on validation;
reserve test patients for final reporting.
"""
from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from src.config import patient_dir
from src.data_io import list_patients, load_patient
from src.diagnostics import effective_sample_size, split_rhat
from src.metrics import dice
from src.mrf2d import (DEFAULT_REGIONS, context_name, fit_class_models, loglik_image,
                       parse_context_spec, prepare_volume, region_predictions, run_gibbs)


class SegmenterApp:
    def __init__(self, root):
        self.root = root
        root.title("BRATS Bayesian MRF Segmenter")
        root.geometry("1320x900")

        self.grade = "HG"
        self.all_ids = list_patients(self.grade)
        self.n_train = min(10, max(1, len(self.all_ids) - 1))
        self.train_ids = self.all_ids[:self.n_train]
        self.eval_ids = self.all_ids[self.n_train:]
        if not self.eval_ids:
            raise RuntimeError("Need at least one patient outside the training split to use the UI")

        self.models_cache = {}
        self.current_volume = None
        self.current_truth = None
        self.current_pid = None

        self._build_controls()
        self._build_plot()

    def _build_controls(self):
        panel = ttk.Frame(self.root, padding=10)
        panel.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(panel, text="BRATS MRF Segmenter", font=("Segoe UI", 15, "bold")).pack(anchor=tk.W)
        ttk.Label(panel, text="High-grade patients · validation/test inspection").pack(anchor=tk.W, pady=(0, 10))

        self.patient_var = tk.StringVar(value=self.eval_ids[0])
        self.slice_var = tk.StringVar(value="")
        self.context_var = tk.StringVar(value="7")
        self.norm_var = tk.StringVar(value="robust")
        self.healthy_var = tk.StringVar(value="12")
        self.tumour_var = tk.StringVar(value="2")
        self.beta_whole_var = tk.StringVar(value="1.0")
        self.beta_core_var = tk.StringVar(value="0.0")
        self.beta_enh_var = tk.StringVar(value="0.0")
        self.chains_var = tk.StringVar(value="2")
        self.burn_var = tk.StringVar(value="100")
        self.samples_var = tk.StringVar(value="200")
        self.status_var = tk.StringVar(value="Select a patient and run segmentation.")

        self._field(panel, "Patient", self.patient_var, values=self.eval_ids)
        self._field(panel, "Slice (blank = largest tumour)", self.slice_var)
        self._field(panel, "Normalisation", self.norm_var, values=("robust", "zscore"))
        self._field(panel, "Healthy components", self.healthy_var)
        self._field(panel, "Tumour components", self.tumour_var)
        self._field(panel, "Context windows (e.g. 7 or 3+7)", self.context_var)
        ttk.Separator(panel).pack(fill=tk.X, pady=10)
        ttk.Label(panel, text="Hierarchical Potts smoothness").pack(anchor=tk.W)
        self._field(panel, "Whole", self.beta_whole_var)
        self._field(panel, "Core", self.beta_core_var)
        self._field(panel, "Enhancing", self.beta_enh_var)
        ttk.Separator(panel).pack(fill=tk.X, pady=10)
        self._field(panel, "Chains", self.chains_var)
        self._field(panel, "Burn-in sweeps", self.burn_var)
        self._field(panel, "Kept sweeps / chain", self.samples_var)

        self.run_button = ttk.Button(panel, text="Run segmentation", command=self.run)
        self.run_button.pack(fill=tk.X, pady=(14, 8))
        ttk.Label(panel, textvariable=self.status_var, wraplength=260).pack(anchor=tk.W, pady=4)
        ttk.Label(panel,
                  text="Training patients: " + ", ".join(self.train_ids),
                  wraplength=260, foreground="#555").pack(anchor=tk.W, pady=(12, 0))
        ttk.Label(panel,
                  text="Use validation patients to tune settings. Keep test patients for final reporting.",
                  wraplength=260, foreground="#8a4b08").pack(anchor=tk.W, pady=(8, 0))

    @staticmethod
    def _field(parent, label, variable, values=None):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=3)
        ttk.Label(row, text=label, width=29).pack(side=tk.LEFT)
        if values is None:
            widget = ttk.Entry(row, textvariable=variable, width=12)
        else:
            widget = ttk.Combobox(row, textvariable=variable, values=values,
                                  state="readonly", width=10)
        widget.pack(side=tk.RIGHT)

    def _build_plot(self):
        self.figure = Figure(figsize=(10.2, 7.5), dpi=100)
        self.axes = self.figure.subplots(2, 4)
        self.figure.tight_layout(pad=2.0)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=8, pady=8)
        self._placeholder()

    def _placeholder(self):
        for ax in self.axes.ravel():
            ax.clear()
            ax.axis("off")
        self.axes[0, 0].text(0.5, 0.5, "Run segmentation to view results", ha="center", va="center")
        self.canvas.draw_idle()

    def run(self):
        try:
            config = {
                "pid": self.patient_var.get(),
                "norm": self.norm_var.get(),
                "healthy": int(self.healthy_var.get()),
                "tumour": int(self.tumour_var.get()),
                "context": parse_context_spec(self.context_var.get()),
                "beta": (float(self.beta_whole_var.get()), float(self.beta_core_var.get()),
                         float(self.beta_enh_var.get())),
                "chains": int(self.chains_var.get()),
                "burn": int(self.burn_var.get()),
                "samples": int(self.samples_var.get()),
                "slice": self.slice_var.get().strip(),
            }
            if config["healthy"] < 1 or config["tumour"] < 1:
                raise ValueError("Mixture component counts must be positive")
            if config["chains"] < 2 or config["burn"] < 0 or config["samples"] < 4:
                raise ValueError("Use at least 2 chains, nonnegative burn-in, and 4 kept sweeps")
            if config["pid"] in self.train_ids:
                raise ValueError("Choose a validation/test patient, not a training patient")
        except (ValueError, TypeError) as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return

        self.run_button.configure(state=tk.DISABLED)
        self.status_var.set("Loading data and fitting/reusing training models…")
        threading.Thread(target=self._worker, args=(config,), daemon=True).start()

    def _worker(self, config):
        try:
            pid = config["pid"]
            if self.current_volume is None or self.current_pid != pid:
                volume, truth, _ = load_patient(patient_dir(self.grade, pid))
            else:
                volume, truth = self.current_volume, self.current_truth

            key = (config["norm"], config["healthy"], config["tumour"], config["context"])
            models, pi = self.models_cache.get(key, (None, None))
            if models is None:
                models, pi = fit_class_models(
                    [patient_dir(self.grade, p) for p in self.train_ids],
                    norm=config["norm"], healthy_components=config["healthy"],
                    tumour_components=config["tumour"], context=config["context"], verbose=False)
                self.models_cache[key] = (models, pi)

            features, brain = prepare_volume(volume, config["norm"], config["context"])
            if config["slice"]:
                z = int(config["slice"])
                if not 0 <= z < len(truth):
                    raise ValueError(f"Slice must be between 0 and {len(truth) - 1}")
            else:
                area = (truth > 0).reshape(truth.shape[0], -1).sum(axis=1)
                z = int(np.argmax(area))

            mask, truth_z, Y = brain[z], truth[z], features[z]
            ll = loglik_image(Y, mask, models, pi)
            out = run_gibbs(ll, config["beta"], mask, np.random.default_rng(0),
                            n_chains=config["chains"], burn=config["burn"],
                            samples=config["samples"])
            predictions = region_predictions(out["q"], mask)
            truth_regions = {name: np.isin(truth_z, labs) & mask
                             for name, labs in DEFAULT_REGIONS.items()}
            dices = {name: dice(predictions[name], truth_regions[name])
                     for name in DEFAULT_REGIONS}
            area_stats = {}
            for name, trace in out["areas"].items():
                area_stats[name] = (split_rhat(trace), effective_sample_size(trace))

            result = {"pid": pid, "z": z, "Y": Y, "mask": mask, "truth": truth_z,
                      "truth_regions": truth_regions, "predictions": predictions,
                      "q": out["q"], "dices": dices, "area_stats": area_stats,
                      "beta": config["beta"], "pi": pi,
                      "volume": volume, "truth_volume": truth}
            self.root.after(0, lambda: self._show_result(result))
        except Exception as exc:  # surface worker errors in the GUI thread
            self.root.after(0, lambda err=exc: self._show_error(err))

    def _show_error(self, error):
        self.run_button.configure(state=tk.NORMAL)
        self.status_var.set("Run failed.")
        messagebox.showerror("Segmentation failed", str(error))

    def _show_result(self, result):
        self.current_volume = result["volume"]
        self.current_truth = result["truth_volume"]
        self.current_pid = result["pid"]
        Y, mask = result["Y"], result["mask"]
        truth_regions, predictions = result["truth_regions"], result["predictions"]
        levels_truth = sum(truth_regions[n].astype(int) for n in ("whole", "core", "enhancing"))
        levels_pred = sum(predictions[n].astype(int) for n in ("whole", "core", "enhancing"))
        whole_prob = result["q"][list(DEFAULT_REGIONS["whole"])].sum(axis=0)
        binary_entropy = -(whole_prob * np.log(np.clip(whole_prob, 1e-12, 1.0)) +
                           (1 - whole_prob) * np.log(np.clip(1 - whole_prob, 1e-12, 1.0)))
        images = [np.where(mask, Y[..., c], np.nan) for c in range(4)]
        titles = ["FLAIR", "T1", "T1C", "T2"]
        for ax, img, title in zip(self.axes[0], images, titles):
            ax.clear()
            ax.imshow(img, cmap="gray")
            ax.set_title(title)
            ax.axis("off")

        panels = [
            (levels_truth, "Expert nested regions", "viridis", 0, 3),
            (levels_pred, "Predicted nested regions", "viridis", 0, 3),
            (np.where(mask, whole_prob, np.nan), "P(whole tumour)", "magma", 0, 1),
            (np.where(mask, binary_entropy, np.nan), "Whole-tumour entropy", "magma", 0, np.log(2)),
        ]
        for ax, (img, title, cmap, vmin, vmax) in zip(self.axes[1], panels):
            ax.clear()
            ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(title)
            ax.axis("off")
        self.figure.suptitle(f"HG/{result['pid']} · slice {result['z']} · hier{result['beta']}")
        self.figure.tight_layout(pad=2.0)
        self.canvas.draw_idle()

        dice_text = " / ".join(f"{name} {score:.3f}" for name, score in result["dices"].items())
        diagnostic_text = " / ".join(f"{name} R-hat {stat[0]:.3f}, ESS {stat[1]:.0f}"
                                      for name, stat in result["area_stats"].items())
        self.status_var.set(f"Dice: {dice_text}\nArea diagnostics: {diagnostic_text}")
        self.run_button.configure(state=tk.NORMAL)


def main():
    root = tk.Tk()
    try:
        SegmenterApp(root)
    except Exception as exc:
        messagebox.showerror("Cannot start", str(exc))
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
