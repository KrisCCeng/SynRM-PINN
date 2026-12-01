# SynRM-PINN

[中文说明](README_zh.md)

This repository provides the official PyTorch implementation for identifying flux linkage in synchronous reluctance motors at standstill. Use it to train a model on standstill hysteresis voltage-injection data or compare the supplied models against a constant-speed flux map.

**Paper**  
[**High-Precision Standstill Flux Linkage Identification for Synchronous Reluctance Motors Based on Gradient Projection and Implicit Inductance Modeling**](https://doi.org/10.30941/CESTEMS.2026.00029)  
*CES Transactions on Electrical Machines and Systems*, vol. 10, no. 3, pp. 257–271, 2026.

**Main result.** On the 40 × 40 constant-speed flux map reserved for evaluation, the proposed model achieved a mean absolute error (MAE) of **0.01248 ± 0.00254 Wb** across three random seeds (mean ± sample standard deviation). [See the model comparison](results/experimental/baseline_comparison.csv).

## Installation

Python 3.11 is the reference environment. The code runs on CPU or on a compatible GPU with a CUDA-enabled PyTorch installation.

```bash
git clone https://github.com/KrisCCeng/SynRM-PINN.git
cd SynRM-PINN
python -m venv .venv
```

Activate the virtual environment in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

With the environment active, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Evaluate the pretrained models

```bash
python evaluate.py --config configs/evaluate_pretrained.yaml
```

This command evaluates the ANN, SCN, proposed physics-informed neural network (PINN), analytical flux–current model, and third-order polynomial model on the same flux map. It uses the representative seed-21 checkpoints and writes metrics and plots to `outputs/pretrained/D130-Q100-D110Q200-2C/evaluation_results/`. For the three-seed comparison reported in the paper, see the [results index](results/README.md).

## Train and evaluate the PINN

```bash
python train.py --config configs/pinn.yaml
python evaluate.py --config configs/pinn.yaml
```

For a quick check of the training and evaluation workflow, use the three-epoch configuration:

```bash
python train.py --config configs/smoke.yaml
python evaluate.py --config configs/smoke.yaml --no-generate_plots --no-include_baselines
```

To check benchmark dimensions, CSV schemas, finite data values, checkpoint metadata, and PCGrad behavior, run:

```bash
python scripts/validate_release.py
python -m unittest discover -s tests
```

## Method and training settings

The implicit secant-inductance network maps d- and q-axis currents to flux linkages. Its architecture enforces zero flux at zero current and preserves the parity symmetries of the flux linkages with respect to each current. Training windows span complete hysteresis cycles. The training objective combines the mean squared flux-fitting error, Maxwell reciprocity, and separate discrete voltage-equation residuals for the d and q axes. Before each parameter update, pairwise PCGrad compares the gradients of objectives with nonzero weights and projects conflicting gradients.

The [PINN configuration](configs/pinn.yaml) uses the following settings.

| Parameter | Configuration field | Value |
|---|---|---|
| Hidden layer widths | `hidden_dim` | `[6, 4]` |
| Batch size | `batch_size` | `128` |
| Maximum epochs | `epochs` | `1000` |
| Initial learning rate | `lr` | `1e-2` |
| Learning rate for early stopping | `early_stop_lr` | `1e-5` |
| Flux-fitting weight | `w_mse` | `1.0` |
| Reciprocity weight | `w_sym` | `0.5` |
| Voltage-equation weight | `w_pde` | `0.1` |
| Gradient projection mode | `pcgrad_mode` | `pairwise` |

## Data and models

| Location | Contents and use |
|---|---|
| [data/processed/](data/processed/) | Processed experimental training data (CSV) and the constant-speed flux map used for evaluation (`filtered_gt_cache.npz`). |
| [data/simulation/](data/simulation/) | Simulation error datasets and their reference benchmark (`simulation_gt_cache.npz`). |
| [outputs/pretrained/](outputs/pretrained/) | Representative seed-21 model checkpoints for benchmark evaluation and error plots. |
| [results/](results/) | Numerical tables and selected SVG figures from the paper. |

The [data guide](docs/DATA.md) describes the origin and coverage of the datasets.

## Reproduce the experiments

For the full set of experiments, run the scripts in the order shown. The [reproducibility guide](docs/REPRODUCIBILITY.md) maps each study to its result files and describes the computational requirements.

```bash
# Benchmark comparisons, initial parameter scans, ablations, and seed-21 checks
python scripts/run_experimental_studies.py --phase all

# Sensitivity to each physics weight (three seeds)
python scripts/run_independent_weight_multiseed.py

# Interaction between the two weights (3 × 3 grid, three seeds)
python scripts/run_local_weight_robustness.py

# Complete-cycle windows, voltage replacement, and multiple windows (three seeds)
python scripts/run_dataset_multiseed.py

# Simulation error propagation and network architectures on clean simulation data
python scripts/run_simulation_error_propagation.py

# Five architectures on C2_medium and experimental data (five paired seeds)
python scripts/run_practical_network_size_multiseed.py

# Benchmark error maps from the supplied checkpoints
python scripts/generate_representative_error_heatmaps.py
```

The scripts write generated YAML configurations to `outputs/generated_configs/`, trained models and logs to `outputs/runs/`, and regenerated summaries to `results/generated/`.

## Citation

Please cite the following article when using this method. If you reuse the processed datasets, please also cite the [code and data repository](https://github.com/KrisCCeng/SynRM-PINN).

```bibtex
@article{Ye2026SynRMPINN,
  author  = {Ye, Cheng and Jia, Yankai and Song, Yusheng and Guo, Changxing and Shen, Chuanwen},
  title   = {High-Precision Standstill Flux Linkage Identification for Synchronous Reluctance Motors Based on Gradient Projection and Implicit Inductance Modeling},
  journal = {CES Transactions on Electrical Machines and Systems},
  year    = {2026},
  volume  = {10},
  number  = {3},
  pages   = {257--271},
  doi     = {10.30941/CESTEMS.2026.00029}
}
```

## Licenses

The source code is available under the [MIT License](LICENSE). The released data and numerical result tables are available under [CC BY 4.0](DATA_LICENSE.md).
