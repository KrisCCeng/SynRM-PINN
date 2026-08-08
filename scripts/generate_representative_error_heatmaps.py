from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate import GRID_STEPS, I_MAX, get_ground_truth, load_experimental_data_dict
from src import AnalyticalFluxCurrentModel, SymmetricSynRMModel, TraditionalANN, TraditionalPolynomialModel
from src.utils import get_device, set_seed


OUTPUT_ROOT = ROOT / "outputs" / "pretrained"
DATA_ROOT = ROOT / "data" / "processed" / "experimental"
RESULT_ROOT = ROOT / "results" / "generated" / "representative_error_heatmaps"
FIG_ROOT = RESULT_ROOT / "fig"
BASE_DATASET = "D130-Q100-D110Q200-2C"
ERROR_LIMIT = 0.04


@dataclass(frozen=True)
class MapSpec:
    key: str
    label: str
    dataset: str | None = None
    model_ids: tuple[str, ...] = ()
    baseline: str | None = None


MAIN_SPECS = (
    MapSpec("ann", "ANN", BASE_DATASET, ("a21",)),
    MapSpec("scn", "SCN", BASE_DATASET, ("s21",)),
    MapSpec("proposed", "Proposed PINN", BASE_DATASET, ("x1s21",)),
    MapSpec("analytical", "Analytical model", baseline="analytical"),
    MapSpec("polynomial", "Polynomial", baseline="polynomial"),
)

LOSS_PERIOD_SPECS = (
    MapSpec("pde_only", "PDE only", BASE_DATASET, ("d05s21",)),
    MapSpec("r_only", "R only", BASE_DATASET, ("r5s21",)),
    MapSpec("final_adam", "R+PDE, direct sum", BASE_DATASET, ("nfs21",)),
    MapSpec("one_cycle", "1 cycle", "D130-Q100-D110Q200-1C", ("f1s21",)),
    MapSpec("two_cycles", "2 cycles", BASE_DATASET, ("x1s21",)),
)

CROSS_SPECS = (
    MapSpec("cross_d90q210", "D90Q210", "D130-Q100-D90Q210-2C", ("f21",)),
    MapSpec("cross_d110q200", "D110Q200", BASE_DATASET, ("x1s21",)),
    MapSpec("cross_d140q180", "D140Q180", "D130-Q100-D140Q180-2C", ("f21",)),
)

MERGED_SPECS = (
    MapSpec("merged_base", "Base", BASE_DATASET, ("x1s21",)),
    MapSpec("merged_allself", "AllSelf", "Dall-Qall-D110Q200-2C", ("f21",)),
    MapSpec("merged_allcross", "AllCross", "D130-Q100-CrossAll-2C", ("f21",)),
    MapSpec("merged_alldata", "AllData", "Dall-Qall-CrossAll-2C", ("f21",)),
)


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.titlesize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.linewidth": 0.65,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def load_checkpoint_prediction(
    dataset: str,
    model_id: str,
    inputs: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int | None]:
    path = OUTPUT_ROOT / dataset / "models" / f"{model_id}.pth"
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    checkpoint = torch.load(path, map_location=device)
    metadata = checkpoint.get("metadata", {}) if isinstance(checkpoint, dict) else {}
    mode = str(metadata.get("mode", "PINN"))
    hidden_dim = [int(value) for value in metadata.get("hidden_dim", [6, 4])]
    i_norm = float(metadata.get("i_norm", 4.2144))
    psi_norm = float(metadata.get("psi_norm", 1.5))
    dt = float(metadata.get("dt", 1e-4))

    if mode == "ANN":
        model = TraditionalANN(i_norm=i_norm, psi_norm=psi_norm, hidden_dim=hidden_dim).to(device)
    else:
        model = SymmetricSynRMModel(
            mode=mode,
            dt=dt,
            i_norm=i_norm,
            psi_norm=psi_norm,
            hidden_dim=hidden_dim,
        ).to(device)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    with torch.no_grad():
        prediction = model.forward_flux(inputs).cpu().numpy()
    shape = (GRID_STEPS, GRID_STEPS)
    return prediction[:, 0].reshape(shape), prediction[:, 1].reshape(shape), metadata.get("seed")


def build_maps(
    specs: tuple[MapSpec, ...],
    inputs: torch.Tensor,
    psid_gt: np.ndarray,
    psiq_gt: np.ndarray,
    device: torch.device,
    baseline_predictions: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], list[dict[str, object]]]:
    maps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    rows: list[dict[str, object]] = []
    for spec in specs:
        seed_values: list[int | None] = []
        if spec.baseline:
            psid_pred, psiq_pred = baseline_predictions[spec.baseline]
            abs_d = np.abs(psid_pred - psid_gt)
            abs_q = np.abs(psiq_pred - psiq_gt)
        else:
            errors_d = []
            errors_q = []
            for model_id in spec.model_ids:
                psid_pred, psiq_pred, seed = load_checkpoint_prediction(
                    spec.dataset or BASE_DATASET, model_id, inputs, device
                )
                errors_d.append(np.abs(psid_pred - psid_gt))
                errors_q.append(np.abs(psiq_pred - psiq_gt))
                seed_values.append(seed)
            abs_d = np.mean(np.stack(errors_d, axis=0), axis=0)
            abs_q = np.mean(np.stack(errors_q, axis=0), axis=0)

        maps[spec.key] = (abs_d, abs_q)
        rows.append(
            {
                "key": spec.key,
                "label": spec.label,
                "dataset": spec.dataset or "deterministic baseline fitted on Base",
                "model_ids": ";".join(spec.model_ids) if spec.model_ids else spec.baseline,
                "seeds": ";".join(str(value) for value in seed_values if value is not None),
                "runs": len(spec.model_ids) if spec.model_ids else 1,
                "psid_mae": float(abs_d.mean()),
                "psiq_mae": float(abs_q.mean()),
                "avg_mae": float(0.5 * (abs_d.mean() + abs_q.mean())),
                "psid_clipped_fraction": float(np.mean(abs_d > ERROR_LIMIT)),
                "psiq_clipped_fraction": float(np.mean(abs_q > ERROR_LIMIT)),
            }
        )
    return maps, rows


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIG_ROOT.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_ROOT / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIG_ROOT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_ROOT / f"{stem}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_panel(
    specs: tuple[MapSpec, ...],
    maps: dict[str, tuple[np.ndarray, np.ndarray]],
    metrics: pd.DataFrame,
    id_grid: np.ndarray,
    iq_grid: np.ndarray,
    stem: str,
) -> None:
    columns = len(specs)
    height = 3.55 if columns >= 5 else 3.70
    fig, axes = plt.subplots(2, columns, figsize=(7.16, height), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.085, right=0.92, bottom=0.27, top=0.94, wspace=0.08, hspace=0.10)
    metric_lookup = metrics.set_index("key")
    image = None
    for column, spec in enumerate(specs):
        error_d, error_q = maps[spec.key]
        for row, error in enumerate((error_d, error_q)):
            ax = axes[row, column]
            image = ax.pcolormesh(
                id_grid,
                iq_grid,
                error,
                cmap="viridis",
                vmin=0.0,
                vmax=ERROR_LIMIT,
                shading="auto",
                rasterized=True,
            )
            ax.set_aspect("equal", adjustable="box")
            if row == 0:
                ax.set_title(spec.label, pad=2.0)
            if row == 1:
                ax.set_xlabel(r"$i_d$ (A)", labelpad=1.0)
            if column == 0:
                ax.set_ylabel(r"$i_q$ (A)", labelpad=1.0)
            ax.tick_params(length=2.0, width=0.6, pad=1.0)

        values = metric_lookup.loc[spec.key]
        box = axes[1, column].get_position()
        center_x = 0.5 * (box.x0 + box.x1)
        fig.add_artist(
            plt.Line2D(
                [box.x0 + 0.01, box.x1 - 0.01],
                [0.205, 0.205],
                transform=fig.transFigure,
                color="0.55",
                linewidth=0.5,
            )
        )
        metric_fontsize = 5.5 if columns >= 5 else 6.5
        if columns >= 5:
            metric_lines = (
                rf"$d$: {values['psid_mae']:.4f}",
                rf"$q$: {values['psiq_mae']:.4f}",
                rf"avg: {values['avg_mae']:.4f}",
            )
        else:
            metric_lines = (
                rf"$\mathrm{{MAE}}_d$  {values['psid_mae']:.4f}",
                rf"$\mathrm{{MAE}}_q$  {values['psiq_mae']:.4f}",
                rf"Avg.  {values['avg_mae']:.4f}",
            )
        for y_pos, line in zip((0.170, 0.120, 0.070), metric_lines):
            fig.text(center_x, y_pos, line, ha="center", va="center", fontsize=metric_fontsize)

    axes[0, 0].text(-0.34, 0.5, r"$|e_d|$", transform=axes[0, 0].transAxes, rotation=90, va="center", fontsize=8)
    axes[1, 0].text(-0.34, 0.5, r"$|e_q|$", transform=axes[1, 0].transAxes, rotation=90, va="center", fontsize=8)
    colorbar_ax = fig.add_axes([0.935, 0.31, 0.012, 0.59])
    colorbar = fig.colorbar(image, cax=colorbar_ax, extend="max")
    colorbar.set_label("Absolute flux error (Wb)", fontsize=7)
    colorbar.ax.tick_params(labelsize=6.5, length=2.0)
    save_figure(fig, stem)


def write_report(metrics: pd.DataFrame) -> None:
    report = f"""# 代表性模型磁链误差热力图报告

## 1. 统一评价定义

- 所有实验模型均在 `evaluate.py` 使用的 40x40 电流网格和 `filtered_gt_cache.npz` 恒转速 benchmark 上重新计算。
- 为保证各图之间可直接比较，所有神经网络热力图均显示同一 seed-21 设置下的单模型绝对误差；三种子均值与标准差在统计表中单独报告。
- 每列热力图下方给出该模型的 d 轴 MAE、q 轴 MAE 和两轴平均 MAE，单位均为 Wb。
- 所有面板统一使用 0--{ERROR_LIMIT:.2f} Wb 色标；超出上限的区域饱和显示，实际裁剪比例记录在 CSV 中。
- PDF 中坐标与文字保持矢量，40x40 色块栅格化，以控制 Word 文档大小。

## 2. 输出图

1. `fig/main_benchmark_error_maps.svg|pdf|png`：正文 Fig. 9，2x5 双栏布局。
2. `fig/supp_loss_period_error_maps.svg|pdf|png`：PDE-only、R-only、最终组合无 PCGrad 及 1C/2C。
3. `fig/supp_cross_voltage_error_maps.svg|pdf|png`：三种交叉饱和注入电压。
4. `fig/supp_merged_data_error_maps.svg|pdf|png`：Base、AllSelf、AllCross 和 AllData。

## 3. 指标核对

{metrics.to_markdown(index=False, floatfmt='.6f')}

## 4. 建议图题

**正文英文：** Flux-linkage absolute-error maps on the external constant-speed benchmark for the common seed-21 setting. The values below each column give the d-axis, q-axis, and average MAEs in Wb. All panels share the same color scale.

**正文中文：** 统一 seed-21 设置下各模型在外部恒转速基准上的磁链绝对误差图。各列下方依次给出 d 轴、q 轴和两轴平均 MAE，单位为 Wb；所有面板采用统一色标。

**补充材料英文：** Representative seed-21 absolute-error maps for the loss ablation, complete-cycle comparison, injection-voltage replacement, and merged-data studies. The d-axis, q-axis, and average MAEs are reported below each column, and all panels share the same color scale.

**补充材料中文：** 损失消融、完整周期、注入电压替换和数据合并实验在统一 seed-21 设置下的代表性绝对误差图。各列下方报告 d 轴、q 轴和两轴平均 MAE，所有面板采用统一色标。
"""
    (RESULT_ROOT / "representative_error_heatmap_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    set_seed(42)
    device = get_device()
    configure_plot_style()
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)

    current = np.linspace(-I_MAX, I_MAX, GRID_STEPS)
    id_grid, iq_grid = np.meshgrid(current, current)
    inputs = torch.tensor(
        np.stack([id_grid.ravel(), iq_grid.ravel()], axis=1), dtype=torch.float32
    ).to(device)
    psid_gt, psiq_gt = get_ground_truth(id_grid, iq_grid, is_simulation=False)

    training_data = load_experimental_data_dict(str(DATA_ROOT / BASE_DATASET))
    analytical = AnalyticalFluxCurrentModel()
    analytical.fit(training_data)
    analytical_d, analytical_q = analytical.numerical_inverse(id_grid.ravel(), iq_grid.ravel())
    analytical_prediction = (
        analytical_d.reshape(id_grid.shape),
        analytical_q.reshape(iq_grid.shape),
    )
    polynomial = TraditionalPolynomialModel(degree=3, current_scale=I_MAX)
    polynomial.fit(training_data)
    polynomial_prediction = polynomial.predict(id_grid, iq_grid)
    baseline_predictions = {
        "analytical": analytical_prediction,
        "polynomial": polynomial_prediction,
    }

    all_specs = MAIN_SPECS + LOSS_PERIOD_SPECS + CROSS_SPECS + MERGED_SPECS
    maps, rows = build_maps(
        all_specs, inputs, psid_gt, psiq_gt, device, baseline_predictions
    )
    metrics = pd.DataFrame(rows).drop_duplicates(subset=["key"], keep="first")
    metrics.to_csv(RESULT_ROOT / "representative_error_map_metrics.csv", index=False, encoding="utf-8-sig")

    npz_payload: dict[str, np.ndarray] = {"id_grid": id_grid, "iq_grid": iq_grid}
    for key, (error_d, error_q) in maps.items():
        npz_payload[f"{key}_abs_error_d"] = error_d
        npz_payload[f"{key}_abs_error_q"] = error_q
    np.savez_compressed(RESULT_ROOT / "representative_error_maps.npz", **npz_payload)

    plot_panel(MAIN_SPECS, maps, metrics, id_grid, iq_grid, "main_benchmark_error_maps")
    plot_panel(LOSS_PERIOD_SPECS, maps, metrics, id_grid, iq_grid, "supp_loss_period_error_maps")
    plot_panel(CROSS_SPECS, maps, metrics, id_grid, iq_grid, "supp_cross_voltage_error_maps")
    plot_panel(MERGED_SPECS, maps, metrics, id_grid, iq_grid, "supp_merged_data_error_maps")
    write_report(metrics)
    print(f"[OK] Representative error maps written to {RESULT_ROOT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
