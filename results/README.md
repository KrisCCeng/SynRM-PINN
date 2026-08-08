# Released Results

The files in this directory are fixed reference outputs from the reported
experiments. They allow readers to inspect the reported values without
rerunning the complete matrix.

## Directories

- `experimental/`: benchmark, ablation, cycle, voltage, and multi-window tables;
- `weights/`: three-seed independent and interaction sensitivity summaries;
- `simulation/`: error propagation, drift-window, and noise summaries;
- `network_size/`: five-architecture paired-seed accuracy and complexity tables;
- `error_maps/`: numerical metrics associated with representative heatmaps;
- `figures/`: selected SVG figures generated from public data or public summary
  tables.

New runs write to `results/generated/` and do not overwrite these reference
files.

## Interpretation boundary

`filtered_gt_cache.npz` is an external constant-speed benchmark. It is never
used for gradient training. Consequently, the tables report out-of-training
benchmark accuracy for the tested motor, not a claim of motor-independent
absolute accuracy.
