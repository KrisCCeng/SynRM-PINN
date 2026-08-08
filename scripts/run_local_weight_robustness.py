from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_experimental_studies import (
    ExperimentSpec,
    ROOT,
    attach_logs,
    evaluate_dataset,
    log_path,
    model_path,
    run_spec,
    short_weight,
)


DATASET = "D130-Q100-D110Q200-2C"
LAMBDAS = (0.25, 0.5, 1.0)
PDE_WEIGHTS = (0.05, 0.1, 0.2)
SEEDS = (21, 42, 84)
CENTER = (0.5, 0.1)
LOW_BOUNDARY = (0.25, 0.05)
HIGH_BOUNDARY = (1.0, 0.2)
RESULT_ROOT = ROOT / "results" / "generated" / "weights" / "weight_local_2d"
FIG_ROOT = RESULT_ROOT / "fig"


# These checkpoints were produced with the same data, network, optimizer,
# stopping rule, loss weights, and random seeds as the local study.
REUSED_IDS = {
    (0.5, 0.05, 21): "x05s21",
    (0.5, 0.1, 21): "x1s21",
    (0.5, 0.2, 21): "x02s21",
    (0.5, 0.1, 42): "x1s42",
    (0.5, 0.1, 84): "x1s84",
}


def point_key(lambda_r: float, w_pde: float, seed: int) -> tuple[float, float, int]:
    return (round(float(lambda_r), 6), round(float(w_pde), 6), int(seed))


def local_model_id(lambda_r: float, w_pde: float, seed: int) -> str:
    return f"lw_r{short_weight(lambda_r)}_p{short_weight(w_pde)}_s{seed}"


def make_spec(lambda_r: float, w_pde: float, seed: int) -> ExperimentSpec:
    key = point_key(lambda_r, w_pde, seed)
    model_id = REUSED_IDS.get(key, local_model_id(lambda_r, w_pde, seed))
    return ExperimentSpec(
        model_id=model_id,
        group="local_weight_2d",
        dataset=DATASET,
        mode="PINN",
        seed=int(seed),
        hidden_dim=(6, 4),
        w_sym=float(lambda_r),
        w_pde=float(w_pde),
        use_pde_loss=True,
        use_pcgrad=True,
        method="R+PDE",
        label_cn=f"局部权重交互：lambda_R={lambda_r:g}, w_PDE={w_pde:g}",
    )


def planned_points() -> list[tuple[float, float, int]]:
    return [
        (lambda_r, w_pde, seed)
        for lambda_r in LAMBDAS
        for w_pde in PDE_WEIGHTS
        for seed in SEEDS
    ]


def point_role(lambda_r: float, w_pde: float) -> str:
    point = (round(lambda_r, 6), round(w_pde, 6))
    if point == CENTER:
        return "center"
    if point == LOW_BOUNDARY:
        return "low_boundary"
    if point == HIGH_BOUNDARY:
        return "high_boundary"
    return "grid"


def endpoint_diagnostics(spec: ExperimentSpec) -> dict[str, float | int | str]:
    log = pd.read_csv(log_path(spec))
    tail_count = max(10, int(math.ceil(len(log) * 0.1)))
    tail = log.tail(tail_count)

    def numeric(column: str) -> pd.Series:
        if column not in tail:
            return pd.Series(dtype=float)
        return pd.to_numeric(tail[column], errors="coerce").dropna()

    pde1 = numeric("loss_pde1")
    pde2 = numeric("loss_pde2")
    reciprocity = numeric("loss_sym")
    mse = numeric("mse_loss")
    row: dict[str, float | int | str] = {
        "Model": spec.model_id,
        "tail_epochs": tail_count,
        "tail_mse_mean": float(mse.mean()) if len(mse) else np.nan,
        "tail_pde_mean": float((pde1 + pde2).mean()) if len(pde1) and len(pde2) else np.nan,
        "tail_reciprocity_mean": float(reciprocity.mean()) if len(reciprocity) else np.nan,
    }
    return row


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIG_ROOT.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_ROOT / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIG_ROOT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_ROOT / f"{stem}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_seed21_grid(grid: pd.DataFrame) -> None:
    matrix = (
        grid.pivot(index="lambda_R", columns="w_PDE", values="Avg MAE")
        .reindex(index=LAMBDAS, columns=PDE_WEIGHTS)
    )
    values = matrix.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    image = ax.imshow(values, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(PDE_WEIGHTS)), [f"{value:g}" for value in PDE_WEIGHTS])
    ax.set_yticks(range(len(LAMBDAS)), [f"{value:g}" for value in LAMBDAS])
    ax.set_xlabel(r"$w_{\mathrm{PDE}}$")
    ax.set_ylabel(r"$\lambda_R$")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            color = "white" if value > 0.5 * (np.nanmin(values) + np.nanmax(values)) else "black"
            ax.text(column, row, f"{value:.4f}", ha="center", va="center", color=color, fontsize=7)
    cbar = fig.colorbar(image, ax=ax, pad=0.03)
    cbar.set_label("Average benchmark MAE (Wb)")
    save_figure(fig, "local_weight_seed21_heatmap")


def plot_boundary_summary(summary: pd.DataFrame) -> None:
    order = ["low_boundary", "center", "high_boundary"]
    labels = [r"$(0.25,0.05)$", r"$(0.5,0.1)$", r"$(1.0,0.2)$"]
    indexed = summary.set_index("role").reindex(order)
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    x = np.arange(len(order))
    ax.errorbar(
        x,
        indexed["avg_mae_mean"],
        yerr=indexed["avg_mae_std"],
        fmt="o",
        color="black",
        ecolor="#4472C4",
        capsize=3,
        markersize=4,
    )
    ax.set_xticks(x, labels)
    ax.set_xlabel(r"$(\lambda_R,w_{\mathrm{PDE}})$")
    ax.set_ylabel("Average benchmark MAE (Wb)")
    ax.grid(axis="y", color="0.85", linewidth=0.6)
    save_figure(fig, "local_weight_boundary_multiseed")


def plot_multiseed_grid(summary: pd.DataFrame, value: str, stem: str, colorbar_label: str) -> None:
    matrix = (
        summary.pivot(index="lambda_R", columns="w_PDE", values=value)
        .reindex(index=LAMBDAS, columns=PDE_WEIGHTS)
    )
    values = matrix.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    image = ax.imshow(values, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(PDE_WEIGHTS)), [f"{item:g}" for item in PDE_WEIGHTS])
    ax.set_yticks(range(len(LAMBDAS)), [f"{item:g}" for item in LAMBDAS])
    ax.set_xlabel(r"$w_{\mathrm{PDE}}$")
    ax.set_ylabel(r"$\lambda_R$")
    midpoint = 0.5 * (np.nanmin(values) + np.nanmax(values))
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            cell = values[row, column]
            color = "white" if cell > midpoint else "black"
            ax.text(column, row, f"{cell:.4f}", ha="center", va="center", color=color, fontsize=7)
    cbar = fig.colorbar(image, ax=ax, pad=0.03)
    cbar.set_label(colorbar_label)
    save_figure(fig, stem)


def summarize_multiseed(selected: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if selected.groupby(["lambda_R", "w_PDE"])["planned_seed"].nunique().min() != len(SEEDS):
        raise RuntimeError("Every local weight point must contain all paired seeds before aggregation.")

    detail = selected.copy()
    center_by_seed = (
        detail[
            np.isclose(detail["lambda_R"], CENTER[0])
            & np.isclose(detail["w_PDE"], CENTER[1])
        ]
        .set_index("planned_seed")["Avg MAE"]
    )
    detail["center_avg_mae_same_seed"] = detail["planned_seed"].map(center_by_seed)
    detail["paired_improvement_percent"] = 100.0 * (
        detail["center_avg_mae_same_seed"] - detail["Avg MAE"]
    ) / detail["center_avg_mae_same_seed"]
    detail["paired_win_vs_center"] = detail["Avg MAE"] < detail["center_avg_mae_same_seed"]

    summary = (
        detail.groupby(["lambda_R", "w_PDE"], sort=True)
        .agg(
            runs=("Avg MAE", "size"),
            avg_mae_mean=("Avg MAE", "mean"),
            avg_mae_std=("Avg MAE", "std"),
            psid_mae_mean=("Psid MAE", "mean"),
            psiq_mae_mean=("Psiq MAE", "mean"),
            imbalance_mean=("MAE imbalance", "mean"),
            paired_wins=("paired_win_vs_center", "sum"),
            paired_improvement_mean=("paired_improvement_percent", "mean"),
            stop_epoch_mean=("Stop Epoch", "mean"),
            tail_pde_mean=("tail_pde_mean", "mean"),
            tail_reciprocity_mean=("tail_reciprocity_mean", "mean"),
        )
        .reset_index()
    )
    center = summary[
        np.isclose(summary["lambda_R"], CENTER[0])
        & np.isclose(summary["w_PDE"], CENTER[1])
    ].iloc[0]
    summary["mean_improvement_vs_center_percent"] = 100.0 * (
        center["avg_mae_mean"] - summary["avg_mae_mean"]
    ) / center["avg_mae_mean"]
    imbalance_limit = float(center["imbalance_mean"]) + max(
        0.10 * float(center["imbalance_mean"]), 0.001
    )
    summary["imbalance_acceptance_limit"] = imbalance_limit
    summary["passes_5pct_mean"] = summary["mean_improvement_vs_center_percent"] >= 5.0
    summary["passes_2of3_paired"] = summary["paired_wins"] >= 2
    summary["passes_imbalance"] = summary["imbalance_mean"] <= imbalance_limit
    summary["clearly_better_than_center"] = (
        summary["passes_5pct_mean"]
        & summary["passes_2of3_paired"]
        & summary["passes_imbalance"]
    )
    return detail, summary


def markdown_table(frame: pd.DataFrame, digits: int = 6) -> str:
    return frame.to_markdown(index=False, floatfmt=f".{digits}f")


def write_report(
    all_results: pd.DataFrame,
    grid: pd.DataFrame,
    boundary: pd.DataFrame,
    multiseed: pd.DataFrame,
    paired_detail: pd.DataFrame,
) -> None:
    center_seed21 = float(
        grid.loc[
            np.isclose(grid["lambda_R"], CENTER[0]) & np.isclose(grid["w_PDE"], CENTER[1]),
            "Avg MAE",
        ].iloc[0]
    )
    best_row = grid.loc[grid["Avg MAE"].idxmin()]
    within5 = grid[grid["relative_to_center_percent"] <= 5.0]
    within10 = grid[grid["relative_to_center_percent"] <= 10.0]
    max_degradation = float(grid["relative_to_center_percent"].max())

    center_multi = boundary.loc[boundary["role"] == "center"].iloc[0]
    low_multi = boundary.loc[boundary["role"] == "low_boundary"].iloc[0]
    high_multi = boundary.loc[boundary["role"] == "high_boundary"].iloc[0]
    low_degradation = 100.0 * (low_multi["avg_mae_mean"] / center_multi["avg_mae_mean"] - 1.0)
    high_degradation = 100.0 * (high_multi["avg_mae_mean"] / center_multi["avg_mae_mean"] - 1.0)
    center_full = multiseed[
        np.isclose(multiseed["lambda_R"], CENTER[0])
        & np.isclose(multiseed["w_PDE"], CENTER[1])
    ].iloc[0]
    best_full = multiseed.loc[multiseed["avg_mae_mean"].idxmin()]
    qualified = multiseed[
        multiseed["clearly_better_than_center"]
        & ~(
            np.isclose(multiseed["lambda_R"], CENTER[0])
            & np.isclose(multiseed["w_PDE"], CENTER[1])
        )
    ]
    if qualified.empty:
        selection_cn = (
            "没有其他网格点同时满足预注册的 5% 三种子均值改善、至少 2/3 配对种子胜出和误差不均衡限制，"
            "因此保留 `(0.5,0.1)`，后续实验无需重做。"
        )
        selection_en = (
            "No other grid point simultaneously met the preregistered requirements of at least 5% mean improvement, "
            "wins for at least two of the three paired seeds, and the d/q imbalance limit. "
            "The setting `(0.5,0.1)` was therefore retained without rerunning downstream experiments."
        )
    else:
        candidates = ", ".join(
            f"({row.lambda_R:g},{row.w_PDE:g})" for row in qualified.itertuples()
        )
        selection_cn = (
            f"组合 {candidates} 满足预注册的明显改善判据，不能仅凭保持旧配置的便利性忽略该结果；"
            "在决定是否重跑下游实验前应先复核其训练日志和物理残差。"
        )
        selection_en = (
            f"The setting(s) {candidates} met the preregistered clear-improvement rule. "
            "This result must be reviewed before retaining the previous operating point solely for convenience."
        )

    if len(within10) == len(grid):
        robustness_cn = "九个网格点均位于中心点 10% 误差容差内，支持存在较宽的局部稳定区间。"
        robustness_en = "All nine grid points remain within 10% of the center error, supporting a broad local stability region."
    else:
        robustness_cn = (
            f"九个网格点中有 {len(within10)} 个不劣于中心点误差的 10% 容差；"
            "其余组合出现明显退化，说明两个物理权重存在交互，不能将整个扫描范围描述为权重不敏感。"
        )
        robustness_en = (
            f"{len(within10)} of the nine grid points do not exceed the center error by more than 10%. "
            "The marked degradation of the remaining combinations demonstrates interaction between the two physics weights; "
            "the complete scanned range should therefore not be described as weight insensitive."
        )

    grid_view = grid[
        [
            "lambda_R",
            "w_PDE",
            "Psid MAE",
            "Psiq MAE",
            "Avg MAE",
            "relative_to_center_percent",
            "within_5_percent",
            "within_10_percent",
            "tail_pde_mean",
            "tail_reciprocity_mean",
        ]
    ].sort_values(["lambda_R", "w_PDE"])
    boundary_view = boundary[
        [
            "role",
            "lambda_R",
            "w_PDE",
            "runs",
            "avg_mae_mean",
            "avg_mae_std",
            "psid_mae_mean",
            "psiq_mae_mean",
        ]
    ]
    multiseed_view = multiseed[
        [
            "lambda_R",
            "w_PDE",
            "avg_mae_mean",
            "avg_mae_std",
            "imbalance_mean",
            "paired_wins",
            "mean_improvement_vs_center_percent",
            "clearly_better_than_center",
        ]
    ]

    report = f"""# 局部二维物理损失权重稳健性报告

## Material Passport

- **研究问题**：在主训练集和固定归一化下，reciprocity 与 PDE 权重的交互是否会使最终基准误差对小范围权重变化高度敏感？
- **数据集**：`{DATASET}`。
- **独立基准**：`data/processed/filtered_gt_cache.npz`。
- **固定设置**：`[6,4]`、MSE 权重 1、PCGrad、batch size 128、最多 1000 epochs、`early_stop_lr=1e-5`。
- **局部网格**：`lambda_R={{0.25,0.5,1.0}}`，`w_PDE={{0.05,0.1,0.2}}`。
- **随机种子**：全部九个网格点统一使用配对 seeds 21/42/84，共 27 次训练结果。
- **复用**：与本设计完全同配置的既有 checkpoint 直接复用；本轮在原有 15 次结果基础上补齐 12 次训练。
- **主判据**：独立 benchmark 的 average MAE；物理残差、收敛和梯度冲突仅作辅助诊断。
- **预注册判据**：只有当其他组合平均 MAE 至少改善 5%、至少 2/3 配对种子胜出，且平均 d/q MAE 不均衡未超过中心点 `max(10%,0.001 Wb)` 容差时，才重新讨论最终权重。
- **统计边界**：三 seed 只报告均值、样本标准差和配对方向，不进行显著性推断。

## 1. 为什么需要该实验

原有单因素实验回答了 reciprocity 和 PDE 各自是否有效，固定 `lambda_R=0.5` 的 PDE 扫描进一步确定了组合模型的工作点，但没有直接展示两个物理权重的局部交互。审稿人可能据此质疑组合后的权重是否需要重新调节。九点二维网格补足这一证据，同时避免把论文扩展为大规模超参数搜索。

该实验不能证明数值权重适用于其他电机。它只检验本文电机、主训练集和固定缩放附近是否存在性能平台，并判断后续实验固定使用 `(0.5,0.1)` 是否依赖单一尖锐最优点。

## 2. 实际权重确定流程

1. MSE 权重固定为 1，关闭 PDE，扫描 `lambda_R`，评价 reciprocity 的独立作用与尺度。
2. 关闭 reciprocity，扫描 `w_PDE`，评价 PDE 的独立作用与尺度。
3. 将两种物理约束组合，在已选 `lambda_R=0.5` 下扫描 `w_PDE`，获得中心工作点 `(0.5,0.1)`。
4. 使用本报告的局部二维网格检查两个物理权重的交互和中心点附近的稳定性。
5. 将中心权重固定用于损失组合、PCGrad、数据集和网络规模实验，避免逐组后验调参。

## 3. Seed 21 二维网格

中心点 seed-21 average MAE 为 {center_seed21:.6f} Wb。网格最小值位于 `(lambda_R,w_PDE)=({best_row['lambda_R']:.2f},{best_row['w_PDE']:.2f})`，为 {best_row['Avg MAE']:.6f} Wb；整个网格相对中心点的最大退化为 {max_degradation:.2f}%。{robustness_cn}

{markdown_table(grid_view)}

## 4. 完整 3x3x3 配对种子结果

{markdown_table(multiseed_view)}

三种子均值最小点为 `(lambda_R,w_PDE)=({best_full['lambda_R']:.2f},{best_full['w_PDE']:.2f})`，Avg MAE 为 {best_full['avg_mae_mean']:.6f} +/- {best_full['avg_mae_std']:.6f} Wb；中心点为 {center_full['avg_mae_mean']:.6f} +/- {center_full['avg_mae_std']:.6f} Wb。{selection_cn}

## 5. 中心与对角边界摘要

{markdown_table(boundary_view)}

中心点的三 seed average MAE 为 {center_multi['avg_mae_mean']:.6f} +/- {center_multi['avg_mae_std']:.6f} Wb；低边界为 {low_multi['avg_mae_mean']:.6f} +/- {low_multi['avg_mae_std']:.6f} Wb，高边界为 {high_multi['avg_mae_mean']:.6f} +/- {high_multi['avg_mae_std']:.6f} Wb。两边界均值分别比中心点高 {low_degradation:.2f}% 和 {high_degradation:.2f}%。该比较用于判断网格趋势是否被单次初始化主导，不用于宣称统计显著性。

## 6. 审稿人视角下的结论

1. 独立扫描与局部二维验证的职责不同：前者说明每种物理约束的独立贡献，后者检验组合后的交互和工作点稳健性。
2. `lambda_R=0.5`、`w_PDE=0.1` 应称为本文归一化和数据条件下的统一工作点，不称为理论或跨电机最优值。
3. 单 seed 网格只能揭示交互形态，完整配对种子矩阵用于判断该形态是否由初始化偶然性造成。
4. {selection_cn}
5. PCGrad 缓解负梯度内积，但不消除权重尺度的作用。权重决定各目标进入投影前的梯度幅值，PCGrad 决定冲突分量如何处理，二者是互补机制。
6. 无独立磁链真值时，自一致性指标只能排除明显失效配置，不能证明绝对磁链精度。新电机仍需应用级验证，或在可行时使用独立参考磁链图。

## 7. 可用于论文的中英双语段落

**English:** The data-loss weight was fixed at unity. The reciprocity and voltage-equation weights were first examined independently by disabling the other physics term. After combining both constraints, a limited 3x3 interaction study was performed using `lambda_R` in {{0.25, 0.5, 1.0}} and `w_PDE` in {{0.05, 0.1, 0.2}}, with all settings repeated using the paired seeds 21, 42, and 84. {selection_en} This operating point is specific to the present normalization and motor rather than a universal optimum.

**中文：** 数据损失权重固定为 1。首先关闭另一物理项，分别考察互易权重和电压方程权重。组合两种约束后，取 `lambda_R` 为 {{0.25, 0.5, 1.0}}、`w_PDE` 为 {{0.05, 0.1, 0.2}} 进行 3x3 局部交互研究，并对全部设置使用配对随机种子 21、42 和 84 重复训练。{selection_cn} 该工作点仅适用于本文归一化和电机，而不是通用最优值。

## 8. 新电机上的使用边界

对于其他电机，建议先按目标电流和磁链范围重新确定缩放基值，再以本文权重为中心测试少量倍数变化。可使用未参与训练的完整注入周期检查预测误差，并同时检查互易残差、电压方程残差、有限性、收敛稳定性和梯度冲突率。这些指标可识别过强物理约束、无法收敛或明显违反物理关系的配置，但在没有独立真值时不能判定绝对磁链误差。最终可信度仍需通过参考磁链图或电流控制、转矩/MTPA、无位置传感器运行等应用级任务验证。

## 9. 输出文件

- `all_results.csv`
- `seed21_grid.csv`
- `paired_seed_detail.csv`
- `multiseed_grid_summary.csv`
- `boundary_multiseed_summary.csv`
- `experiment_manifest.csv`
- `fig/local_weight_seed21_heatmap.svg|pdf|png`
- `fig/local_weight_multiseed_mean_heatmap.svg|pdf|png`
- `fig/local_weight_multiseed_std_heatmap.svg|pdf|png`
- `fig/local_weight_boundary_multiseed.svg|pdf|png`
"""
    (RESULT_ROOT / "weight_local_2d_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local 2D physics-loss weight robustness study.")
    parser.add_argument("--timeout", type=int, default=1800, help="Per-command timeout in seconds.")
    args = parser.parse_args()

    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    points = planned_points()
    specs = [make_spec(*point) for point in points]

    manifest_rows = []
    for point, spec in zip(points, specs):
        lambda_r, w_pde, seed = point
        reused = point_key(*point) in REUSED_IDS
        if reused:
            if not model_path(spec).exists() or not log_path(spec).exists():
                raise FileNotFoundError(f"Reusable checkpoint/log missing for {spec.model_id}")
            print(f"[REUSE] {spec.model_id}: lambda_R={lambda_r:g}, w_PDE={w_pde:g}, seed={seed}")
        else:
            run_spec(spec, args.timeout)
        row = asdict(spec)
        row.update(
            {
                "lambda_R": lambda_r,
                "w_PDE": w_pde,
                "role": point_role(lambda_r, w_pde),
                "source": "reused" if reused else "new",
                "model_path": model_path(spec).relative_to(ROOT).as_posix(),
                "log_path": log_path(spec).relative_to(ROOT).as_posix(),
            }
        )
        manifest_rows.append(row)

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(RESULT_ROOT / "experiment_manifest.csv", index=False, encoding="utf-8-sig")

    # Keep the shared evaluation table complete; evaluate.py overwrites it on each run.
    evaluated = evaluate_dataset(DATASET, args.timeout, include_baselines=True)
    model_ids = [spec.model_id for spec in specs]
    selected = evaluated[evaluated["Model"].isin(model_ids)].copy()
    missing = sorted(set(model_ids) - set(selected["Model"]))
    if missing:
        raise RuntimeError(f"Evaluation metrics missing: {missing}")

    selected = attach_logs(selected, specs)
    endpoint = pd.DataFrame([endpoint_diagnostics(spec) for spec in specs])
    selected = selected.merge(endpoint, on="Model", how="left")
    metadata = manifest[["model_id", "lambda_R", "w_PDE", "seed", "role", "source"]].rename(
        columns={"model_id": "Model", "seed": "planned_seed"}
    )
    selected = selected.merge(metadata, on="Model", how="left")
    selected.to_csv(RESULT_ROOT / "all_results.csv", index=False, encoding="utf-8-sig")

    grid = selected[selected["planned_seed"] == 21].copy()
    grid = grid.sort_values(["lambda_R", "w_PDE"])
    center_error = float(
        grid.loc[
            np.isclose(grid["lambda_R"], CENTER[0]) & np.isclose(grid["w_PDE"], CENTER[1]),
            "Avg MAE",
        ].iloc[0]
    )
    grid["relative_to_center_percent"] = 100.0 * (grid["Avg MAE"] - center_error) / center_error
    grid["within_5_percent"] = grid["Avg MAE"] <= 1.05 * center_error
    grid["within_10_percent"] = grid["Avg MAE"] <= 1.10 * center_error
    grid.to_csv(RESULT_ROOT / "seed21_grid.csv", index=False, encoding="utf-8-sig")

    paired_detail, multiseed = summarize_multiseed(selected)
    paired_detail.to_csv(RESULT_ROOT / "paired_seed_detail.csv", index=False, encoding="utf-8-sig")
    multiseed.to_csv(RESULT_ROOT / "multiseed_grid_summary.csv", index=False, encoding="utf-8-sig")

    boundary_points = selected[selected["role"].isin(["center", "low_boundary", "high_boundary"])].copy()
    boundary = (
        boundary_points.groupby(["role", "lambda_R", "w_PDE"], sort=False)
        .agg(
            runs=("Avg MAE", "size"),
            avg_mae_mean=("Avg MAE", "mean"),
            avg_mae_std=("Avg MAE", "std"),
            psid_mae_mean=("Psid MAE", "mean"),
            psiq_mae_mean=("Psiq MAE", "mean"),
            stop_epoch_mean=("Stop Epoch", "mean"),
            tail_pde_mean=("tail_pde_mean", "mean"),
            tail_reciprocity_mean=("tail_reciprocity_mean", "mean"),
        )
        .reset_index()
    )
    boundary.to_csv(RESULT_ROOT / "boundary_multiseed_summary.csv", index=False, encoding="utf-8-sig")

    configure_plot_style()
    plot_seed21_grid(grid)
    plot_multiseed_grid(
        multiseed,
        "avg_mae_mean",
        "local_weight_multiseed_mean_heatmap",
        "Three-seed mean benchmark MAE (Wb)",
    )
    plot_multiseed_grid(
        multiseed,
        "avg_mae_std",
        "local_weight_multiseed_std_heatmap",
        "Sample standard deviation (Wb)",
    )
    plot_boundary_summary(boundary)
    write_report(selected, grid, boundary, multiseed, paired_detail)
    print(f"[OK] Local weight study written to {RESULT_ROOT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
