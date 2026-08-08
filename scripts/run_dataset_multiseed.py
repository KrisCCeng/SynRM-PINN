from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_experimental_studies import (
    ExperimentSpec,
    ROOT,
    evaluate_dataset,
    run_spec,
)


DATA_ROOT = ROOT / "data" / "processed" / "experimental"
RESULT_ROOT = ROOT / "results" / "generated" / "experimental" / "table_vi"
SEEDS = (21, 42, 84)

BASE_1C = "D130-Q100-D110Q200-1C"
BASE_2C = "D130-Q100-D110Q200-2C"

CYCLE_AND_WINDOW_DATASETS = (
    BASE_1C,
    BASE_2C,
    "D130-Q100-CrossAll-1C",
    "D130-Q100-CrossAll-2C",
    "Dall-Qall-CrossAll-1C",
    "Dall-Qall-CrossAll-2C",
)

VOLTAGE_DATASETS = (
    BASE_2C,
    "D100-Q100-D110Q200-2C",
    "D160-Q100-D110Q200-2C",
    "D130-Q80-D110Q200-2C",
    "D130-Q90-D110Q200-2C",
    "D130-Q110-D110Q200-2C",
    "D130-Q100-D90Q210-2C",
    "D130-Q100-D140Q180-2C",
)

MERGED_SELF_DATASETS = (
    BASE_2C,
    "Dall-Qall-D110Q200-2C",
)

ALL_DATASETS = tuple(
    dict.fromkeys(
        (*CYCLE_AND_WINDOW_DATASETS, *VOLTAGE_DATASETS, *MERGED_SELF_DATASETS)
    )
)


def model_id(dataset: str, seed: int) -> str:
    if dataset == BASE_1C:
        return f"f1s{seed}"
    if dataset == BASE_2C:
        return f"x1s{seed}"
    return f"f{seed}"


def make_spec(dataset: str, seed: int) -> ExperimentSpec:
    return ExperimentSpec(
        model_id=model_id(dataset, seed),
        group="dataset_multiseed",
        dataset=dataset,
        mode="PINN",
        seed=seed,
        hidden_dim=(6, 4),
        w_sym=0.5,
        w_pde=0.1,
        use_pde_loss=True,
        use_pcgrad=True,
        method="MSE+R+PDE",
        label_cn="Table VI dataset robustness",
    )


def sample_pairs(dataset: str) -> int:
    root = DATA_ROOT / dataset
    if not root.is_dir():
        raise FileNotFoundError(f"Missing processed dataset: {root.relative_to(ROOT)}")
    csv_files = sorted(root.glob("*/*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {root.relative_to(ROOT)}")
    return sum(max(0, len(pd.read_csv(path)) - 1) for path in csv_files)


def collect_runs(timeout: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dataset in ALL_DATASETS:
        metrics = evaluate_dataset(
            dataset,
            timeout,
            include_baselines=(dataset == BASE_2C),
        )
        pairs = sample_pairs(dataset)
        for seed in SEEDS:
            identifier = model_id(dataset, seed)
            matched = metrics[metrics["Model"] == identifier]
            if len(matched) != 1:
                raise RuntimeError(
                    f"Expected one metric row for {dataset}/{identifier}, found {len(matched)}"
                )
            row = matched.iloc[0]
            rows.append(
                {
                    "Dataset": dataset,
                    "Seed": seed,
                    "Model": identifier,
                    "Pairs": pairs,
                    "Psid MAE": float(row["Psid MAE"]),
                    "Psiq MAE": float(row["Psiq MAE"]),
                    "Average benchmark MAE": float(
                        (row["Psid MAE"] + row["Psiq MAE"]) / 2.0
                    ),
                    "Psid RMSE": float(row["Psid RMSE"]),
                    "Psiq RMSE": float(row["Psiq RMSE"]),
                    "Stop Epoch": int(row["Stop Epoch"]),
                    "Train Time (s)": float(row["Train Time (s)"]),
                }
            )
    return pd.DataFrame(rows).sort_values(["Dataset", "Seed"]).reset_index(drop=True)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    return (
        runs.groupby(["Dataset", "Pairs"], as_index=False)
        .agg(
            avg_mae_mean=("Average benchmark MAE", "mean"),
            avg_mae_sd=("Average benchmark MAE", "std"),
            psid_mae_mean=("Psid MAE", "mean"),
            psid_mae_sd=("Psid MAE", "std"),
            psiq_mae_mean=("Psiq MAE", "mean"),
            psiq_mae_sd=("Psiq MAE", "std"),
            stop_epoch_mean=("Stop Epoch", "mean"),
            train_time_mean_s=("Train Time (s)", "mean"),
        )
        .sort_values("Dataset")
        .reset_index(drop=True)
    )


def ordered_subset(summary: pd.DataFrame, datasets: tuple[str, ...]) -> pd.DataFrame:
    order = {dataset: index for index, dataset in enumerate(datasets)}
    selected = summary[summary["Dataset"].isin(datasets)].copy()
    selected["_order"] = selected["Dataset"].map(order)
    return selected.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce the three-seed processed-dataset comparisons."
    )
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Skip training and evaluate checkpoints already present in outputs/runs.",
    )
    args = parser.parse_args()

    specs = [make_spec(dataset, seed) for dataset in ALL_DATASETS for seed in SEEDS]
    if not args.evaluate_only:
        for spec in specs:
            run_spec(spec, args.timeout)

    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    runs = collect_runs(args.timeout)
    summary = summarize(runs)
    runs.to_csv(RESULT_ROOT / "runs.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(RESULT_ROOT / "summary.csv", index=False, encoding="utf-8-sig")
    ordered_subset(summary, CYCLE_AND_WINDOW_DATASETS).to_csv(
        RESULT_ROOT / "table_vi_a_cycle_multiwindow.csv",
        index=False,
        encoding="utf-8-sig",
    )
    ordered_subset(summary, VOLTAGE_DATASETS).to_csv(
        RESULT_ROOT / "table_vi_b_voltage_replacement.csv",
        index=False,
        encoding="utf-8-sig",
    )
    ordered_subset(summary, MERGED_SELF_DATASETS).to_csv(
        RESULT_ROOT / "table_vi_c_merged_self.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(f"[OK] Dataset comparison results: {RESULT_ROOT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
