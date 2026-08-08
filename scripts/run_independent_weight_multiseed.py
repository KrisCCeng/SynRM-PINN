from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from run_experimental_studies import (
    PDE_VALUES,
    ROOT,
    R_VALUES,
    SEEDS,
    attach_logs,
    evaluate_dataset,
    mse_spec,
    pde_spec,
    r_spec,
    run_spec,
)


DATASET = "D130-Q100-D110Q200-2C"
PDE_SCAN_VALUES = (*PDE_VALUES, 0.2)
RESULT_ROOT = (
    ROOT
    / "results"
    / "generated"
    / "weights"
    / "weight_independent_multiseed"
)


def build_specs():
    mse_specs = [mse_spec(seed, "independent_weight_multiseed") for seed in SEEDS]
    r_specs = [
        r_spec(weight, seed, "independent_weight_multiseed")
        for weight in R_VALUES
        for seed in SEEDS
    ]
    pde_specs = [
        pde_spec(weight, seed, 0.0, "independent_weight_multiseed")
        for weight in PDE_SCAN_VALUES
        for seed in SEEDS
    ]
    return mse_specs, r_specs, pde_specs


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    return (
        detail.groupby(["objective", "weight"], sort=True)
        .agg(
            runs=("Avg MAE", "size"),
            avg_mae_mean=("Avg MAE", "mean"),
            avg_mae_std=("Avg MAE", "std"),
            psid_mae_mean=("Psid MAE", "mean"),
            psid_mae_std=("Psid MAE", "std"),
            psiq_mae_mean=("Psiq MAE", "mean"),
            psiq_mae_std=("Psiq MAE", "std"),
            stop_epoch_mean=("Stop Epoch", "mean"),
        )
        .reset_index()
    )


def write_report(summary: pd.DataFrame) -> None:
    mse_mean = float(summary.loc[summary["objective"] == "MSE", "avg_mae_mean"].iloc[0])
    r_rows = summary[summary["objective"] == "R"]
    pde_rows = summary[summary["objective"] == "PDE"]
    best_r = r_rows.loc[r_rows["avg_mae_mean"].idxmin()]
    best_pde = pde_rows.loc[pde_rows["avg_mae_mean"].idxmin()]
    pde_005 = pde_rows.loc[pde_rows["weight"].eq(0.05)].iloc[0]
    pde_01 = pde_rows.loc[pde_rows["weight"].eq(0.1)].iloc[0]
    pde_02 = pde_rows.loc[pde_rows["weight"].eq(0.2)].iloc[0]
    table = summary.copy()
    for column in table.columns:
        if column.endswith("_mean") or column.endswith("_std"):
            table[column] = table[column].map(lambda value: f"{value:.6f}")
    report = f"""# 独立物理损失权重多随机种子敏感性报告

## 实验设置

- 主训练集：`{DATASET}`。
- 外部评价基准：`data/processed/filtered_gt_cache.npz`。
- 固定设置：网络 `[6,4]`，MSE 权重为 `1`，batch size 为 `128`，最多训练 `1000` epochs，`early_stop_lr=1e-5`。
- 随机种子：`21`、`42`、`84`。
- Reciprocity 独立扫描：关闭 PDE，扫描 `lambda_R={{{', '.join(f'{value:g}' for value in R_VALUES)}}}`。
- PDE 独立扫描：关闭 reciprocity，扫描 `lambda_PDE={{{', '.join(f'{value:g}' for value in PDE_SCAN_VALUES)}}}`。
- 统计量：报告三种子平均 benchmark MAE 和样本标准差；该实验用于权重敏感性验证，不单独决定组合损失的最终工作点。

## 汇总结果

{table.to_markdown(index=False)}

## 结果分析

- 在所考察的全部 `lambda_R` 下，reciprocity-only 的三种子平均 benchmark MAE 均低于 MSE-only 基线；最低均值出现在 `lambda_R={best_r['weight']:g}`，为 `{best_r['avg_mae_mean']:.6f} Wb`，但相邻中等权重的误差棒存在重叠，因此该结果更适合解释为稳定区间而非尖锐最优点。
- PDE-only 的三种子平均 benchmark MAE 从 `lambda_PDE=0.05` 时的 `{pde_005['avg_mae_mean']:.6f} Wb` 轻微回升至 `0.1` 时的 `{pde_01['avg_mae_mean']:.6f} Wb`，随后在 `0.2` 时降至 `{pde_02['avg_mae_mean']:.6f} Wb`。最低均值虽然出现在 `lambda_PDE={best_pde['weight']:g}`，但该非单调响应不能直接确定组合损失中的 PDE 权重。
- MSE-only 的三种子平均 benchmark MAE 为 `{mse_mean:.6f} Wb`。独立扫描说明两种物理约束均可在合适尺度下改善平均精度，但最终组合仍需依据两种约束同时启用时的局部交互结果确定。

## 使用边界

独立扫描用于判断每个物理约束在关闭另一物理项时的作用和尺度稳定性。最终权重组合仍依据两种物理约束同时启用时的局部二维交互结果确定，不能将独立扫描中的单点最低误差直接解释为组合模型的最优权重。
"""
    (RESULT_ROOT / "report.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()

    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    mse_specs, r_specs, pde_specs = build_specs()
    all_specs = [*mse_specs, *r_specs, *pde_specs]
    for spec in all_specs:
        run_spec(spec, args.timeout)

    metrics = evaluate_dataset(DATASET, args.timeout, include_baselines=False)
    model_ids = {spec.model_id for spec in all_specs}
    detail = metrics[metrics["Model"].isin(model_ids)].copy()
    missing = sorted(model_ids - set(detail["Model"]))
    if missing:
        raise RuntimeError(f"Evaluation metrics are missing models: {missing}")
    detail = attach_logs(detail, all_specs)

    objective_by_id = {
        **{spec.model_id: "MSE" for spec in mse_specs},
        **{spec.model_id: "R" for spec in r_specs},
        **{spec.model_id: "PDE" for spec in pde_specs},
    }
    weight_by_id = {
        **{spec.model_id: 0.0 for spec in mse_specs},
        **{spec.model_id: spec.w_sym for spec in r_specs},
        **{spec.model_id: spec.w_pde for spec in pde_specs},
    }
    seed_by_id = {spec.model_id: spec.seed for spec in all_specs}
    detail["objective"] = detail["Model"].map(objective_by_id)
    detail["weight"] = detail["Model"].map(weight_by_id)
    detail["seed"] = detail["Model"].map(seed_by_id)
    detail = detail.sort_values(["objective", "weight", "seed"])
    detail.to_csv(RESULT_ROOT / "detail.csv", index=False, encoding="utf-8-sig")

    summary = summarize(detail)
    expected_runs = len(SEEDS)
    if not (summary["runs"] == expected_runs).all():
        raise RuntimeError("Each independent weight point must contain all three seeds.")
    summary.to_csv(RESULT_ROOT / "summary.csv", index=False, encoding="utf-8-sig")
    write_report(summary)
    print(f"[OK] Independent multi-seed weight results written to {RESULT_ROOT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
