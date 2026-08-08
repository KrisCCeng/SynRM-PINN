# Released Data

## Processed experimental datasets

Path: `data/processed/experimental/`

These CSV files are processed standstill hysteresis-voltage-injection data. The
processing applied before release includes complete-cycle selection, channel
offset compensation, and offline flux-linkage integration. They are suitable
for reproducing the paper training tasks but are not raw sensor records.

Each dataset directory contains some or all of:

- `d_axis/`: d-axis self-saturation acquisition;
- `q_axis/`: q-axis self-saturation acquisition;
- `cross/`: cross-saturation acquisition.

Training CSV columns:

| Column | Unit | Meaning |
|---|---|---|
| `t` | s | Sample time |
| `Ud` | V | Processed d-axis voltage |
| `Uq` | V | Processed q-axis voltage |
| `Psi_d` | Wb | Offline-integrated d-axis flux linkage |
| `Psi_q` | Wb | Offline-integrated q-axis flux linkage |
| `Id` | A | Processed d-axis current |
| `Iq` | A | Processed q-axis current |

Dataset naming follows the paper:

- `Dxxx`: d-axis injection-voltage condition;
- `Qxxx`: q-axis injection-voltage condition;
- `DxxxQxxx`: cross-saturation injection-voltage condition;
- `1C` and `2C`: one or two retained complete hysteresis cycles;
- `Dall`, `Qall`, and `CrossAll`: merged independently acquired short windows.

`dataset_manifest.csv` records the composition and sample-pair count of each
dataset view.

## Experimental benchmark

Path: `data/processed/filtered_gt_cache.npz`

This cache contains `Psid_gt` and `Psiq_gt` on a `40 x 40` current grid. It was
constructed from the independent constant-speed dynamometer reference and is
used only for evaluation. It is not used in gradient training or weight updates.

## Simulation error datasets

Path: `data/simulation/standstill_error_sensitivity/`

The released files are processed simulation outputs for clean, single-factor,
and combined-error cases. The original Simulink model is not distributed. The
training subsets use the same CSV schema as the processed experimental data.
The three CSV files under `clean_runs/` retain the electrical and flux-linkage
trajectories needed to inspect integration drift. Mechanical speed, angle,
torque, and load-torque channels are omitted from the public files.

Path: `data/simulation/simulation_gt_cache.npz`

This cache contains the analytical `40 x 40` simulation benchmark used by
`evaluate.py` for paths containing `simulation`.

## Explicit exclusions

The following assets are intentionally not included:

- original experimental acquisition files;
- torque and rotor-angle diagnostic records;
- DSP firmware and control source code;
- Simulink models, cached models, and generated build folders.

These exclusions do not affect reproduction of the released training and
benchmark experiments because the required processed inputs are provided.

## License

The released data are available under CC BY 4.0. See `DATA_LICENSE.md`.
