# Bayesian MRF Segmentation of Brain Tumours

A Probabilistic Reasoning course project for segmenting glioma regions in multimodal BRATS MRI. The main model combines Gaussian-mixture appearance likelihoods with a hierarchical Potts Markov random field (MRF). Gibbs sampling approximates posterior distributions over voxel labels and provides probability and uncertainty maps.

The project uses conventional probabilistic/statistical models and Monte Carlo inference. It does not use neural networks or deep learning. Gaussian-mixture parameters are estimated from labelled training data using EM.

## Model

Each brain voxel receives one of five labels:

| Label | Meaning |
|---:|---|
| 0 | Healthy |
| 1 | Necrosis |
| 2 | Edema |
| 3 | Non-enhancing tumour |
| 4 | Enhancing tumour |

The evaluated nested regions are whole tumour (labels 1–4), core (labels 1, 3 and 4), and enhancing tumour (label 4).

For each voxel, features consist of the four MRI modalities (FLAIR, T1, T1-contrast and T2) and local means from a 3D context window. The selected context width is 7, giving eight features per voxel. Intensities are robustly normalised per volume using the median and median absolute deviation.

The class-conditional likelihood is a Gaussian mixture. The selected validation configuration uses 8 components for healthy tissue and 2 components for each tumour label. Mixture parameters are fitted on training patients. The posterior over labels also includes empirical class frequencies and a spatial prior:

\[
P(z\mid y)\propto \exp\left(\sum_i \left[\log p(y_i\mid z_i)+\log \pi_{z_i}\right] + \sum_{(i,j)\in E}\Phi(z_i,z_j)\right).
\]

Here, \(y_i\) is the feature vector, \(z_i\) is its label, \(\pi_k\) is the training frequency of label \(k\), and \(E\) contains neighbouring voxel pairs. The hierarchical Potts pair score is

\[
\Phi(z_i,z_j)=\beta_W\mathbf{1}[\text{same whole-tumour side}]
+\beta_C\mathbf{1}[\text{same core side}]
+\beta_E\mathbf{1}[\text{same enhancing side}].
\]

The validation-selected weights are \((\beta_W,\beta_C,\beta_E)=(1.0,0.4,0)\). The main slice model uses 2D four-neighbour MRF updates; 3D local context features are computed from the volume. Separate full-volume 2D-versus-3D experiments are exploratory pilots.

Checkerboard Gibbs sampling updates voxel labels from their conditional probabilities. Posterior sample frequencies estimate label and region probabilities. Region masks use a 0.5 probability threshold. Split R-hat and effective sample size (ESS) are used to assess chain mixing; entropy and sampled area intervals describe model uncertainty.

## Current selected configuration

| Setting | Value |
|---|---|
| Grade for the fixed-split experiments | HG |
| Normalisation | Robust |
| Healthy Gaussian components | 8 |
| Tumour Gaussian components | 2 per tumour label |
| Local context width | 7 |
| Hierarchical Potts weights | Whole 1.0, core 0.4, enhancing 0 |
| Main validation split | 10 train, 4 validation, 4 test patients |

Settings were selected on the four validation patients. The validation improvement is therefore optimistic and should not be presented as an independent estimate of generalisation. Keep the test group separate from model selection.

## Results and limitations

### Likelihood and context tuning

The classifier grid selected M=8 healthy components, 2 tumour components and context 7. On the every-other-slice validation experiment, this configuration achieved a region-rule mean Dice of 0.521 (argmax mean 0.524). With the same component counts, tested context widths scored 0.512 at width 5, 0.521 at width 7, 0.514 at width 9 and 0.500 at width 11.

### Spatial prior

On four validation patients and four selected tumour-bearing slices per patient, the no-prior model scored 0.755 / 0.599 / 0.666 Dice for whole / core / enhancing regions (mean 0.673). The validation-selected hierarchical prior scored 0.799 / 0.638 / 0.667 (mean 0.701), a mean increase of 0.028 on the same validation cohort. This gain is optimistic because the prior was selected on those patients.

An earlier context-5 comparison evaluated a hierarchical prior on the held-out test group and reported an all-region mean increase of 0.021 versus no prior, helping 3 of 4 patients. That comparison used different likelihood and prior settings from the later context-7 selection, so it is not a test estimate for the current selected configuration.

### Probability calibration

The validation calibration run used the context-7, M8/T2 model and hierarchical weights (1.0, 0.4, 0), with four chains, 100 burn-in sweeps and 200 retained samples per chain. Results are descriptive because there were only four patients and four tumour-bearing slices per patient.

| Region | Brier (mean ± SD) | Brier skill vs. patient prevalence | Pooled pixel ECE | 95% area coverage | Worst area R-hat | Minimum ESS |
|---|---:|---:|---:|---:|---:|---:|
| Whole | 0.0241 ± 0.0130 | +0.684 | 0.0216 | 0/4 | 1.115 | 65 |
| Core | 0.0168 ± 0.0145 | +0.607 | 0.0145 | 0/4 | 1.038 | 87 |
| Enhancing | 0.0097 ± 0.0147 | +0.602 | 0.0078 | 0/4 | 1.036 | 101 |

Positive Brier skill means the probabilities beat a constant patient-prevalence baseline. However, the sampled 95% area intervals covered the expert area in 0 of 4 patients for every region. Area uncertainty is not calibrated on this small validation sample. ECE pools spatially dependent pixels and is descriptive.

### Full-volume 2D/3D pilot

The saved five-fold pilot used robust normalisation, 12 healthy components, 2 tumour components, context 7, hierarchical weights (1, 0, 0), two chains, 20 burn-in sweeps and 40 retained samples. This is a different configuration from the M8/T2 model selected for the fixed-split validation work.

| Cohort | Geometry | Whole Dice | Core Dice | Enhancing Dice |
|---|---|---:|---:|---:|
| HG, reduced 12-patient cohort | 2D | 0.649 ± 0.117 | 0.578 ± 0.208 | 0.613 ± 0.177 |
| HG, reduced 12-patient cohort | 3D | 0.658 ± 0.121 | 0.587 ± 0.217 | 0.622 ± 0.184 |
| LG, 10-patient cohort | 2D | 0.525 ± 0.301 | 0.348 ± 0.231 | 0.100 ± 0.316 |
| LG, 10-patient cohort | 3D | 0.537 ± 0.307 | 0.355 ± 0.235 | 0.100 ± 0.316 |

The short pilot chains mixed poorly: worst area R-hat was 5.107 for HG and 4.925 for LG, with minimum ESS of 7 in both. The small 2D/3D score differences do not establish that 3D is better. A longer two-patient HG pilot improved diagnostics (R-hat 1.131–1.261; ESS 41–85) but still did not demonstrate adequate convergence.

### Main limitations

- The fixed-split validation and test groups each contain only four HG patients.
- The model can under-segment tumour, especially on difficult patients.
- Area intervals missed expert areas on all calibration validation cases.
- The full-volume 2D/3D comparison used short chains and is not reliable evidence of a geometry advantage.
- The primary model samples voxel labels conditional on fitted GMM parameters. The Normal–Inverse-Wishart parameter-sampling extension is implemented as an experiment, but its results are not included in the saved result files listed here.

## Data

BRATS 2013 image files are MetaImage (`.mha`). The real-data loader expects this layout:

```text
data/BRATS2013/Image_Data/HG/<patient-id>/...
data/BRATS2013/Image_Data/LG/<patient-id>/...
```

Each patient folder should contain FLAIR, T1, T1-contrast, T2 and an expert label volume. The loader prefers bias-corrected `N4ITK` images when present. Data is excluded from Git because of its size and license; obtain it from an authorised source. The project data is distributed under CC BY-NC 3.0 terms.

`src/config.py` points to `data/BRATS2013/Image_Data`. The real-patient dropdown currently uses HG. The `Synthetic_Data` tree is not loaded by the patient-list code; synthetic cases can be submitted through the UI upload controls.

## Setup

From the repository root, install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the desktop UI

```powershell
python app.py
```

The UI uses a dark theme and starts with the validation-selected defaults: robust normalisation, 8 healthy components, 2 tumour components, context 7, hierarchical weights (1.0, 0.4, 0), four chains, 100 burn-in sweeps and 200 retained samples. It fits class models from the first 10 HG patients for the current session; use validation patients for inspection and do not tune on held-out test patients.

To segment a synthetic case, select its four aligned `.mha` or `.mhd` modality volumes (FLAIR, T1, T1C, T2). An aligned expert label volume is optional; without it the UI shows predictions and uncertainty but cannot calculate Dice. Uploaded labels must use values 0–4. The UI checks volume geometry before segmentation.

## Run experiments

All commands below run from the repository root.

```powershell
# Unit and brute-force sampler checks
python tests/test_mrf2d.py

# Compare likelihood settings on the fixed HG validation split
python experiments/eval_classifier.py HG --validation-only --n-train 10 --n-val 4 --n-test 4 --z-stride 2 --contexts 0 3 5 7 9 11 --healthy-mixtures 4 8 --tumour-mixtures 1 2

# Compare additional tumour mixture counts at the selected context
python experiments/eval_classifier.py HG --validation-only --n-train 10 --n-val 4 --n-test 4 --z-stride 2 --contexts 7 --healthy-mixtures 8 --tumour-mixtures 1 2 3

# Tune the spatial prior on validation patients only
python experiments/eval_beta.py HG --norm robust --healthy-components 8 --tumour-components 2 --context 7 --hier --bw 0.4 0.8 1.0 --bc 0 0.4 --be 0 0.2 --slices 4 --validation-only

# Evaluate probability calibration for the selected configuration
python experiments/eval_calibration.py HG --norm robust --healthy-components 8 --tumour-components 2 --context 7 --beta-hier 1.0 0.4 0 --n-train 10 --n-val 4 --slices 4 --chains 4 --burn 100 --samples 200 --bins 10

# Show a patient slice (example; do not use this test patient to tune settings)
python experiments/run_slice.py HG 0015 --norm robust --healthy-components 8 --tumour-components 2 --context 7 --beta-hier 1.0 0.4 0 --chains 4 --burn 500 --samples 1000

# Full-volume cross-validation pilots; these can take a long time
python experiments/eval_cv_2d3d.py HG --folds 5 --geometry 2d 3d --context 7 --healthy-components 12 --tumour-components 2 --beta-hier 1 0 0 --chains 2 --burn 20 --samples 40
python experiments/eval_cv_2d3d.py LG --folds 5 --geometry 2d 3d --context 7 --healthy-components 12 --tumour-components 2 --beta-hier 1 0 0 --chains 2 --burn 20 --samples 40

# Optional validation-only Bayesian Gaussian-parameter comparison
python experiments/eval_bayesian_params.py HG --norm robust --healthy-components 8 --tumour-components 2 --context 7 --beta-hier 1 0.4 0 --slices 4
```

The CV pilot uses intentionally short chains for runtime and should be treated as a diagnostic pilot, not a final performance estimate. The Bayesian parameter comparison can also be computationally expensive.

## Repository map

```text
app.py                         Tkinter desktop UI
src/data_io.py                 BRATS MetaImage loading and preprocessing helpers
src/mrf2d.py                   GMM likelihood, hierarchical Potts MRF and 2D Gibbs sampler
src/mrf3d.py                   Six-neighbour 3D Potts sampler
src/bayesian.py                Experimental NIW Gaussian-parameter sampling
src/mrf1d.py                   1D Potts model with exact forward-backward inference
src/metrics.py                 Dice, entropy, precision/recall and calibration metrics
src/diagnostics.py             Split R-hat and effective sample size
experiments/                   Tuning, calibration, slice, parameter and CV scripts
tests/test_mrf2d.py            Brute-force and sampler/metric checks
results/                       Cached models, figures, calibration and pilot CSV outputs
```
