# Reproducibility Guide

## Reproduction levels

### Level 1: package and checkpoint verification

```bash
python scripts/validate_release.py
python -m unittest discover -s tests
python evaluate.py --config configs/evaluate_pretrained.yaml --no-generate_plots
```

This level validates the public data and reproduces the numerical evaluation of
the representative models without retraining.

### Level 2: short training-path verification

```bash
python train.py --config configs/smoke.yaml
python evaluate.py --config configs/smoke.yaml --no-generate_plots --no-include_baselines
```

The smoke run is intentionally limited to three epochs.

### Level 3: complete main experiment matrix

Run the scripts in this order:

1. `python scripts/run_experimental_studies.py --phase all`
2. `python scripts/run_independent_weight_multiseed.py`
3. `python scripts/run_local_weight_robustness.py`
4. `python scripts/run_dataset_multiseed.py`
5. `python scripts/run_simulation_error_propagation.py`
6. `python scripts/run_practical_network_size_multiseed.py`
7. `python scripts/generate_representative_error_heatmaps.py`

The runners reuse a checkpoint only when its metadata match the requested mode,
seed, architecture, physics weights, PDE switch, and PCGrad setting.

## Paper experiment mapping

| Study | Script | Released reference results |
|---|---|---|
| ANN/SCN/PINN and analytical baselines | `run_experimental_studies.py` | `results/experimental/baseline_comparison.csv` |
| Independent reciprocity/PDE sensitivity | `run_independent_weight_multiseed.py` | `results/weights/independent/summary.csv` |
| 3 x 3 weight interaction | `run_local_weight_robustness.py` | `results/weights/interaction/multiseed_grid_summary.csv` |
| PCGrad and loss ablations | `run_experimental_studies.py` | `results/experimental/pcgrad_ablation.csv` |
| Cycle, voltage, and multi-window datasets | `run_dataset_multiseed.py` | `results/experimental/table_vi_*.csv` |
| Simulation error propagation | `run_simulation_error_propagation.py` | `results/simulation/error_propagation_metrics.csv` |
| Five architectures x five paired seeds | `run_practical_network_size_multiseed.py` | `results/network_size/network_size_summary.csv` |
| Representative error maps | `generate_representative_error_heatmaps.py` | `results/figures/*error_maps.svg` |

## Fixed protocol

Unless a sensitivity or ablation factor is intentionally changed:

- seeds for three-run studies: `21`, `42`, `84`;
- seeds for architecture studies: `21`, `42`, `84`, `126`, `168`;
- architecture: `[6,4]`;
- batch size: `128`;
- maximum epochs: `1000`;
- `early_stop_lr=1e-5`;
- `w_mse=1`, `w_sym=0.5`, `w_pde=0.1`;
- pairwise PCGrad enabled.

## Compute notes

The complete matrix contains many independent training runs. CUDA is strongly
recommended. Numerical equality across GPU models, PyTorch versions, and CPU
execution is not guaranteed, but paired-seed conclusions should be evaluated
using the same environment and benchmark caches.

The repository reports sample standard deviation across repeated random
initializations. These repeats characterize initialization robustness; they are
not statistical-significance tests over a motor population.

## Generated files

- generated YAML: `outputs/generated_configs/`;
- models and logs: `outputs/runs/`;
- regenerated summaries: `results/generated/`.

All three paths are kept separate from the released reference results.
