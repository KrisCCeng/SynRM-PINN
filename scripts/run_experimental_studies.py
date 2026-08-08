from __future__ import annotations

import argparse
import json
import math
import queue
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "processed" / "experimental"
CONFIG_ROOT = ROOT / "outputs" / "generated_configs" / "experimental"
OUTPUT_ROOT = ROOT / "outputs" / "runs" / "experimental"
COMMAND_ROOT = OUTPUT_ROOT / "cmd"
RESULT_ROOT = ROOT / "results" / "generated" / "experimental"
MANIFEST_PATH = RESULT_ROOT / "experiments.csv"
STATE_PATH = RESULT_ROOT / "selection.json"

SEEDS = (21, 42, 84)
R_VALUES = (0.05, 0.1, 0.25, 0.5, 1.0)
PDE_VALUES = (0.01, 0.025, 0.05, 0.1)
GENERALIZATION_DATASETS = (
    "D130-Q100-D110Q200-2C",
    "D100-Q100-D110Q200-2C",
    "D160-Q100-D110Q200-2C",
    "D130-Q80-D110Q200-2C",
    "D130-Q90-D110Q200-2C",
    "D130-Q110-D110Q200-2C",
    "D130-Q100-D90Q210-2C",
    "D130-Q100-D140Q180-2C",
    "Dall-Qall-D110Q200-2C",
    "D130-Q100-CrossAll-2C",
    "Dall-Qall-CrossAll-2C",
)


@dataclass(frozen=True)
class ExperimentSpec:
    model_id: str
    group: str
    dataset: str
    mode: str
    seed: int
    hidden_dim: tuple[int, int] = (6, 4)
    w_sym: float = 0.0
    w_pde: float = 0.0
    use_pde_loss: bool = False
    use_pcgrad: bool = True
    method: str = ""
    label_cn: str = ""


def value_token(value: float) -> str:
    return f"{float(value):g}".replace(".", "p").replace("-", "m")


def short_weight(value: float) -> str:
    mapping = {0.01: "01", 0.025: "025", 0.05: "05", 0.1: "1", 0.25: "25", 0.5: "5", 1.0: "10", 2.0: "20", 4.0: "40"}
    return mapping.get(round(float(value), 6), value_token(value).replace("p", ""))


def config_path(spec: ExperimentSpec) -> Path:
    return CONFIG_ROOT / f"{spec.dataset}_{spec.model_id}.yaml"


def output_dir(dataset: str) -> Path:
    return OUTPUT_ROOT / dataset


def model_path(spec: ExperimentSpec) -> Path:
    return output_dir(spec.dataset) / "models" / f"{spec.model_id}.pth"


def log_path(spec: ExperimentSpec) -> Path:
    return output_dir(spec.dataset) / "logs" / f"{spec.model_id}.csv"


def make_config(spec: ExperimentSpec, include_baselines: bool = False) -> dict[str, object]:
    return {
        "mode": spec.mode,
        "seed": int(spec.seed),
        "data": {
            "data_dir": (DATA_ROOT / spec.dataset).relative_to(ROOT).as_posix(),
            "folders": ["d_axis", "q_axis", "cross"],
            "batch_size": 128,
            "i_norm": 4.2144,
            "psi_norm": 1.5,
        },
        "training": {
            "epochs": 1000,
            "lr": 1e-2,
            "dt": 1e-4,
            "hidden_dim": list(spec.hidden_dim),
            "w_mse": 1.0,
            "w_sym": float(spec.w_sym),
            "w_pde": float(spec.w_pde),
            "w_cross": 0.0,
            "use_pde_loss": bool(spec.use_pde_loss),
            "use_cross_loss": False,
            "use_pcgrad": bool(spec.use_pcgrad),
            "log_gradient_cosine": spec.mode == "PINN",
            "grad_cosine_batches": 1,
            "early_stop_lr": 1e-5,
        },
        "output": {
            "dir": output_dir(spec.dataset).relative_to(ROOT).as_posix(),
            "model_id": spec.model_id,
        },
        "evaluation": {
            "generate_plots": False,
            "include_baselines": include_baselines,
        },
        "experiment": {
            "group": spec.group,
            "method": spec.method,
            "label_cn": spec.label_cn,
        },
    }


def write_config(spec: ExperimentSpec, include_baselines: bool = False) -> Path:
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    path = config_path(spec)
    path.write_text(
        yaml.safe_dump(make_config(spec, include_baselines), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def run_command(command: list[str], tag: str, timeout: int) -> None:
    COMMAND_ROOT.mkdir(parents=True, exist_ok=True)
    command_log = COMMAND_ROOT / f"{tag}.log"
    print(f"\n[RUN] {' '.join(command)}")
    print(f"[LOG] {command_log.relative_to(ROOT)}")
    started = time.time()

    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    output_queue: queue.Queue[str | None] = queue.Queue()

    def reader() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            output_queue.put(line)
        output_queue.put(None)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    last_monitor = started
    stream_done = False
    with command_log.open("w", encoding="utf-8") as handle:
        while process.poll() is None or not stream_done:
            try:
                item = output_queue.get(timeout=1.0)
            except queue.Empty:
                item = ""
            if item is None:
                stream_done = True
            elif item:
                handle.write(item)
                handle.flush()
                print(item, end="")

            now = time.time()
            if now - last_monitor >= 30:
                print(f"[MONITOR] {tag}: alive, elapsed={now-started:.0f}s, log_bytes={command_log.stat().st_size}")
                last_monitor = now
            if now - started > timeout:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                raise TimeoutError(f"Command exceeded {timeout}s: {' '.join(command)}")

    return_code = process.wait()
    elapsed = time.time() - started
    if return_code != 0:
        raise RuntimeError(f"Command failed with exit code {return_code}: {' '.join(command)}; log={command_log}")
    print(f"[DONE] {tag}: {elapsed:.1f}s")


def checkpoint_matches(spec: ExperimentSpec) -> bool:
    path = model_path(spec)
    if not path.exists():
        return False
    checkpoint = torch.load(path, map_location="cpu")
    metadata = checkpoint.get("metadata", {}) if isinstance(checkpoint, dict) else {}
    expected = {
        "model_id": spec.model_id,
        "mode": spec.mode,
        "seed": spec.seed,
        "hidden_dim": list(spec.hidden_dim),
        "w_pde": float(spec.w_pde if spec.use_pde_loss else 0.0),
        "w_sym": float(spec.w_sym),
        "use_pde_loss": bool(spec.use_pde_loss),
        "use_pcgrad": bool(spec.use_pcgrad if spec.mode == "PINN" else False),
    }
    for key, value in expected.items():
        actual = metadata.get(key)
        if isinstance(value, float):
            if actual is None or not math.isclose(float(actual), value, rel_tol=0, abs_tol=1e-12):
                return False
        elif actual != value:
            return False
    return True


def update_manifest(spec: ExperimentSpec, status: str) -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    if MANIFEST_PATH.exists():
        rows = pd.read_csv(MANIFEST_PATH).to_dict("records")
    row = asdict(spec)
    row.update({
        "hidden_dim": "-".join(map(str, spec.hidden_dim)),
        "status": status,
        "config": config_path(spec).relative_to(ROOT).as_posix(),
        "model": model_path(spec).relative_to(ROOT).as_posix(),
        "log": log_path(spec).relative_to(ROOT).as_posix(),
    })
    rows = [existing for existing in rows if not (existing.get("dataset") == spec.dataset and existing.get("model_id") == spec.model_id)]
    rows.append(row)
    pd.DataFrame(rows).sort_values(["group", "dataset", "model_id"]).to_csv(MANIFEST_PATH, index=False, encoding="utf-8-sig")


def run_spec(spec: ExperimentSpec, timeout: int) -> None:
    path = write_config(spec)
    if model_path(spec).exists():
        if not checkpoint_matches(spec):
            raise RuntimeError(f"Existing checkpoint does not match config: {model_path(spec).relative_to(ROOT)}")
        if not log_path(spec).exists():
            raise RuntimeError(f"Checkpoint exists but log is missing: {log_path(spec).relative_to(ROOT)}")
        print(f"[SKIP] verified existing run: {spec.dataset}/{spec.model_id}")
        update_manifest(spec, "completed_reused")
        return

    run_command(
        [sys.executable, "-u", "train.py", "--config", path.relative_to(ROOT).as_posix()],
        f"train_{spec.dataset}_{spec.model_id}",
        timeout,
    )
    if not model_path(spec).exists() or not log_path(spec).exists():
        raise RuntimeError(f"Training completed without expected model/log: {spec.dataset}/{spec.model_id}")
    log = pd.read_csv(log_path(spec))
    if log.empty or not np.isfinite(log["train_loss"].to_numpy(dtype=float)).all():
        raise RuntimeError(f"Invalid training log: {log_path(spec).relative_to(ROOT)}")
    update_manifest(spec, "completed")


def evaluation_config(dataset: str, include_baselines: bool) -> Path:
    path = CONFIG_ROOT / f"eval_{dataset}.yaml"
    config = {
        "seed": 21,
        "data": {
            "data_dir": (DATA_ROOT / dataset).relative_to(ROOT).as_posix(),
            "folders": ["d_axis", "q_axis", "cross"],
            "batch_size": 128,
            "i_norm": 4.2144,
            "psi_norm": 1.5,
        },
        "training": {"hidden_dim": [6, 4], "dt": 1e-4},
        "output": {"dir": output_dir(dataset).relative_to(ROOT).as_posix()},
        "evaluation": {"generate_plots": False, "include_baselines": include_baselines},
    }
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def evaluate_dataset(dataset: str, timeout: int, include_baselines: bool = False) -> pd.DataFrame:
    path = evaluation_config(dataset, include_baselines)
    run_command(
        [sys.executable, "-u", "evaluate.py", "--config", path.relative_to(ROOT).as_posix()],
        f"eval_{dataset}_{int(include_baselines)}",
        timeout,
    )
    metrics_path = output_dir(dataset) / "evaluation_results" / "evaluation_metrics.csv"
    if not metrics_path.exists():
        raise RuntimeError(f"Evaluation metrics missing: {metrics_path.relative_to(ROOT)}")
    frame = pd.read_csv(metrics_path)
    frame["Avg MAE"] = (frame["Psid MAE"] + frame["Psiq MAE"]) / 2.0
    frame["MAE imbalance"] = (frame["Psid MAE"] - frame["Psiq MAE"]).abs()
    return frame


def metric_rows(dataset: str, ids: list[str], timeout: int) -> pd.DataFrame:
    frame = evaluate_dataset(dataset, timeout, include_baselines=False)
    result = frame[frame["Model"].isin(ids)].copy()
    missing = sorted(set(ids) - set(result["Model"]))
    if missing:
        raise RuntimeError(f"Metrics missing for {dataset}: {missing}")
    return result


def r_spec(value: float, seed: int, group: str = "lambda") -> ExperimentSpec:
    return ExperimentSpec(
        model_id=f"r{short_weight(value)}s{seed}",
        group=group,
        dataset="D130-Q100-D110Q200-2C",
        mode="PINN",
        seed=seed,
        w_sym=value,
        use_pcgrad=True,
        method="R",
        label_cn=f"MSE+R, lambda_R={value:g}",
    )


def pde_spec(value: float, seed: int, lambda_r: float = 0.0, group: str = "pde") -> ExperimentSpec:
    prefix = "x" if lambda_r > 0 else "d"
    method = "R+PDE" if lambda_r > 0 else "PDE"
    return ExperimentSpec(
        model_id=f"{prefix}{short_weight(value)}s{seed}",
        group=group,
        dataset="D130-Q100-D110Q200-2C",
        mode="PINN",
        seed=seed,
        w_sym=lambda_r,
        w_pde=value,
        use_pde_loss=True,
        use_pcgrad=True,
        method=method,
        label_cn=f"MSE+{method}, w_PDE={value:g}",
    )


def mse_spec(seed: int, group: str = "replicate") -> ExperimentSpec:
    return ExperimentSpec(
        model_id=f"s{seed}",
        group=group,
        dataset="D130-Q100-D110Q200-2C",
        mode="SCN",
        seed=seed,
        use_pcgrad=False,
        method="MSE",
        label_cn="结构约束网络，仅 MSE",
    )


def method_spec(method: dict[str, object], dataset: str, seed: int, model_id: str, group: str, hidden: tuple[int, int] = (6, 4), pcgrad: bool | None = None) -> ExperimentSpec:
    mode = str(method["mode"])
    use_pcgrad = bool(method.get("use_pcgrad", True) if pcgrad is None else pcgrad)
    return ExperimentSpec(
        model_id=model_id,
        group=group,
        dataset=dataset,
        mode=mode,
        seed=seed,
        hidden_dim=hidden,
        w_sym=float(method.get("w_sym", 0.0)),
        w_pde=float(method.get("w_pde", 0.0)),
        use_pde_loss=bool(method.get("use_pde_loss", False)),
        use_pcgrad=use_pcgrad,
        method=str(method["name"]),
        label_cn=f"最终方法 {method['name']}",
    )


def save_state(state: dict[str, object]) -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_state() -> dict[str, object]:
    if not STATE_PATH.exists():
        raise FileNotFoundError("selection.json 不存在，请先执行 scan 阶段。")
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def summarize_log(spec: ExperimentSpec) -> dict[str, object]:
    log = pd.read_csv(log_path(spec))
    row: dict[str, object] = {
        "Model": spec.model_id,
        "epochs_run": int(log["epoch"].iloc[-1]),
        "final_lr": float(log["lr"].iloc[-1]),
        "final_train_loss": float(log["train_loss"].iloc[-1]),
        "final_mse_loss": float(log["mse_loss"].iloc[-1]),
    }
    for column in (
        "loss_pde1", "loss_pde2", "loss_sym",
        "cos_mse_pde", "cos_mse_sym", "cos_pde_sym",
        "conflict_mse_pde", "conflict_mse_sym", "conflict_pde_sym",
    ):
        if column in log:
            values = pd.to_numeric(log[column], errors="coerce").dropna()
            if len(values):
                row[f"{column}_mean"] = float(values.mean())
                row[f"{column}_median"] = float(values.median())
                row[f"{column}_min"] = float(values.min())
                row[f"{column}_p95"] = float(values.quantile(0.95))
    return row


def attach_logs(frame: pd.DataFrame, specs: list[ExperimentSpec]) -> pd.DataFrame:
    logs = pd.DataFrame([summarize_log(spec) for spec in specs])
    return frame.merge(logs, on="Model", how="left")


def run_scan(timeout: int) -> None:
    print("\n===== STAGE 1: lambda_R sensitivity =====")
    mse = mse_spec(21, "lambda")
    run_spec(mse, timeout)
    r_specs = [r_spec(value, 21) for value in R_VALUES]
    for spec in r_specs:
        run_spec(spec, timeout)

    scan_specs = [mse, *r_specs]
    frame = attach_logs(metric_rows("D130-Q100-D110Q200-2C", [spec.model_id for spec in scan_specs], timeout), scan_specs)
    frame["lambda_R"] = frame["Model"].map({mse.model_id: 0.0, **{spec.model_id: spec.w_sym for spec in r_specs}})
    r_only = frame[frame["lambda_R"] > 0].sort_values("Avg MAE")
    best_r = float(r_only.iloc[0]["lambda_R"])

    if math.isclose(best_r, min(R_VALUES)):
        additions = (0.01, 0.025)
    elif math.isclose(best_r, max(R_VALUES)):
        additions = (2.0, 4.0)
    else:
        additions = ()
    for value in additions:
        spec = r_spec(value, 21)
        run_spec(spec, timeout)
        r_specs.append(spec)
    if additions:
        scan_specs = [mse, *r_specs]
        frame = attach_logs(metric_rows("D130-Q100-D110Q200-2C", [spec.model_id for spec in scan_specs], timeout), scan_specs)
        frame["lambda_R"] = frame["Model"].map({mse.model_id: 0.0, **{spec.model_id: spec.w_sym for spec in r_specs}})
        best_r = float(frame[frame["lambda_R"] > 0].sort_values("Avg MAE").iloc[0]["lambda_R"])
    frame.sort_values("lambda_R").to_csv(RESULT_ROOT / "lambda_scan.csv", index=False, encoding="utf-8-sig")
    print(f"[SELECT] lambda_R={best_r:g}")

    print("\n===== STAGE 2: PDE sensitivity =====")
    pde_specs = [pde_spec(value, 21, 0.0) for value in PDE_VALUES]
    rpde_specs = [pde_spec(value, 21, best_r) for value in PDE_VALUES]
    for spec in [*pde_specs, *rpde_specs]:
        run_spec(spec, timeout)
    pde_frame = attach_logs(
        metric_rows("D130-Q100-D110Q200-2C", [spec.model_id for spec in [*pde_specs, *rpde_specs]], timeout),
        [*pde_specs, *rpde_specs],
    )
    id_to_spec = {spec.model_id: spec for spec in [*pde_specs, *rpde_specs]}
    pde_frame["method"] = pde_frame["Model"].map(lambda value: id_to_spec[value].method)
    pde_frame["w_pde"] = pde_frame["Model"].map(lambda value: id_to_spec[value].w_pde)
    pde_frame["lambda_R"] = pde_frame["Model"].map(lambda value: id_to_spec[value].w_sym)
    pde_frame.sort_values(["method", "w_pde"]).to_csv(RESULT_ROOT / "pde_scan.csv", index=False, encoding="utf-8-sig")
    best_pde_spec = id_to_spec[pde_frame[pde_frame["method"] == "PDE"].sort_values("Avg MAE").iloc[0]["Model"]]
    best_rpde_spec = id_to_spec[pde_frame[pde_frame["method"] == "R+PDE"].sort_values("Avg MAE").iloc[0]["Model"]]
    print(f"[SELECT] PDE-only w={best_pde_spec.w_pde:g}; R+PDE w={best_rpde_spec.w_pde:g}")

    print("\n===== STAGE 3: three-seed confirmation =====")
    candidate_specs: dict[str, list[ExperimentSpec]] = {
        "MSE": [mse],
        "R": [r_spec(best_r, 21, "replicate")],
        "PDE": [pde_spec(best_pde_spec.w_pde, 21, 0.0, "replicate")],
        "R+PDE": [pde_spec(best_rpde_spec.w_pde, 21, best_r, "replicate")],
    }
    for seed in SEEDS[1:]:
        candidate_specs["MSE"].append(mse_spec(seed))
        candidate_specs["R"].append(r_spec(best_r, seed, "replicate"))
        candidate_specs["PDE"].append(pde_spec(best_pde_spec.w_pde, seed, 0.0, "replicate"))
        candidate_specs["R+PDE"].append(pde_spec(best_rpde_spec.w_pde, seed, best_r, "replicate"))
    all_candidate_specs = [spec for specs in candidate_specs.values() for spec in specs]
    for spec in all_candidate_specs:
        run_spec(spec, timeout)
    candidate_frame = attach_logs(
        metric_rows("D130-Q100-D110Q200-2C", [spec.model_id for spec in all_candidate_specs], timeout),
        all_candidate_specs,
    )
    candidate_frame["Candidate"] = candidate_frame["Model"].map({spec.model_id: name for name, specs in candidate_specs.items() for spec in specs})
    candidate_frame.to_csv(RESULT_ROOT / "candidate_repeats.csv", index=False, encoding="utf-8-sig")
    summary = candidate_frame.groupby("Candidate").agg(
        avg_mae_mean=("Avg MAE", "mean"),
        avg_mae_std=("Avg MAE", "std"),
        psid_mae_mean=("Psid MAE", "mean"),
        psiq_mae_mean=("Psiq MAE", "mean"),
        imbalance_mean=("MAE imbalance", "mean"),
    ).reset_index()
    summary.to_csv(RESULT_ROOT / "candidate_summary.csv", index=False, encoding="utf-8-sig")

    best_mean = float(summary["avg_mae_mean"].min())
    r_mean = float(summary.loc[summary["Candidate"] == "R", "avg_mae_mean"].iloc[0])
    if r_mean <= best_mean * 1.03:
        selected_name = "R"
        selection_reason = "MSE+R 位于最优均值 3% 范围内，按预注册规则优先保留原论文主线。"
    else:
        eligible = summary[summary["avg_mae_mean"] <= best_mean * 1.03].copy()
        complexity = {"MSE": 0, "R": 1, "PDE": 1, "R+PDE": 2}
        eligible["complexity"] = eligible["Candidate"].map(complexity)
        selected_name = str(eligible.sort_values(["complexity", "avg_mae_mean"]).iloc[0]["Candidate"])
        selection_reason = "MSE+R 超出最优均值 3% 范围，选择 3% 候选集中的最简组合。"

    method_defs = {
        "MSE": {"name": "MSE", "mode": "SCN", "w_sym": 0.0, "w_pde": 0.0, "use_pde_loss": False, "use_pcgrad": False},
        "R": {"name": "R", "mode": "PINN", "w_sym": best_r, "w_pde": 0.0, "use_pde_loss": False, "use_pcgrad": True},
        "PDE": {"name": "PDE", "mode": "PINN", "w_sym": 0.0, "w_pde": best_pde_spec.w_pde, "use_pde_loss": True, "use_pcgrad": True},
        "R+PDE": {"name": "R+PDE", "mode": "PINN", "w_sym": best_r, "w_pde": best_rpde_spec.w_pde, "use_pde_loss": True, "use_pcgrad": True},
    }
    state = {
        "lambda_R": best_r,
        "best_pde_weight": best_pde_spec.w_pde,
        "best_rpde_weight": best_rpde_spec.w_pde,
        "final_method": method_defs[selected_name],
        "selection_reason_cn": selection_reason,
        "candidate_ids": {name: {str(spec.seed): spec.model_id for spec in specs} for name, specs in candidate_specs.items()},
    }
    save_state(state)
    print(f"[FINAL METHOD] {selected_name}: {selection_reason}")


def run_remaining(timeout: int) -> None:
    state = load_state()
    final_method = dict(state["final_method"])
    best_r = float(state["lambda_R"])

    print("\n===== STAGE 4: PCGrad ablation =====")
    no_pcgrad_specs = [
        ExperimentSpec(
            model_id=f"nrs{seed}", group="pcgrad", dataset="D130-Q100-D110Q200-2C", mode="PINN", seed=seed,
            w_sym=best_r, use_pcgrad=False, method="R_no_PCGrad", label_cn="MSE+R，普通 Adam",
        )
        for seed in SEEDS
    ]
    for spec in no_pcgrad_specs:
        run_spec(spec, timeout)

    conditional_no_pcgrad: list[ExperimentSpec] = []
    if final_method["name"] in ("PDE", "R+PDE"):
        conditional_no_pcgrad = [
            method_spec(final_method, "D130-Q100-D110Q200-2C", seed, f"nfs{seed}", "pcgrad_final", pcgrad=False)
            for seed in SEEDS
        ]
        for spec in conditional_no_pcgrad:
            run_spec(spec, timeout)

    print("\n===== STAGE 5: one-cycle vs two-cycle =====")
    period_specs = [method_spec(final_method, "D130-Q100-D110Q200-1C", seed, f"f1s{seed}", "period") for seed in SEEDS]
    for spec in period_specs:
        run_spec(spec, timeout)

    print("\n===== STAGE 6: ANN/SCN baselines =====")
    ann_specs = [
        ExperimentSpec(f"a{seed}", "baseline", "D130-Q100-D110Q200-2C", "ANN", seed, use_pcgrad=False, method="ANN", label_cn="传统黑箱 ANN")
        for seed in SEEDS
    ]
    for spec in ann_specs:
        run_spec(spec, timeout)
    for seed in SEEDS:
        run_spec(mse_spec(seed, "baseline"), timeout)

    print("\n===== STAGE 7: dataset generalization =====")
    generalization_specs: list[ExperimentSpec] = []
    for dataset in GENERALIZATION_DATASETS:
        if dataset == "D130-Q100-D110Q200-2C":
            continue
        spec = method_spec(final_method, dataset, 21, "f21", "generalization")
        run_spec(spec, timeout)
        generalization_specs.append(spec)

    print("\n===== STAGE 8: network size =====")
    network_specs: list[ExperimentSpec] = []
    for hidden in ((4, 4), (8, 6), (16, 8), (32, 16)):
        spec = method_spec(final_method, "D130-Q100-D110Q200-2C", 21, f"n{hidden[0]}x{hidden[1]}", "network", hidden=hidden)
        run_spec(spec, timeout)
        network_specs.append(spec)

    print("\n===== FINAL EVALUATIONS =====")
    evaluate_dataset("D130-Q100-D110Q200-1C", timeout, include_baselines=False)
    for dataset in GENERALIZATION_DATASETS:
        evaluate_dataset(dataset, timeout, include_baselines=(dataset == "D130-Q100-D110Q200-2C"))

    # D130-Q100-D110Q200-2C was evaluated in the loop above, so read the existing table.
    base_metrics_path = output_dir("D130-Q100-D110Q200-2C") / "evaluation_results" / "evaluation_metrics.csv"
    base_metrics = pd.read_csv(base_metrics_path)
    base_metrics["Avg MAE"] = (base_metrics["Psid MAE"] + base_metrics["Psiq MAE"]) / 2.0
    base_metrics["MAE imbalance"] = (base_metrics["Psid MAE"] - base_metrics["Psiq MAE"]).abs()
    manifest = pd.read_csv(MANIFEST_PATH)

    def as_bool(value: object) -> bool:
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y"}
        return bool(value)

    log_summaries = []
    for _, row in manifest.iterrows():
        spec = ExperimentSpec(
            model_id=str(row["model_id"]), group=str(row["group"]), dataset=str(row["dataset"]), mode=str(row["mode"]), seed=int(row["seed"]),
            hidden_dim=tuple(int(x) for x in str(row["hidden_dim"]).split("-")),
            w_sym=float(row["w_sym"]), w_pde=float(row["w_pde"]), use_pde_loss=as_bool(row["use_pde_loss"]),
            use_pcgrad=as_bool(row["use_pcgrad"]), method=str(row.get("method", "")), label_cn=str(row.get("label_cn", "")),
        )
        if log_path(spec).exists():
            summary = summarize_log(spec)
            summary["dataset"] = spec.dataset
            log_summaries.append(summary)
    pd.DataFrame(log_summaries).to_csv(RESULT_ROOT / "log_summary.csv", index=False, encoding="utf-8-sig")
    base_metrics.to_csv(RESULT_ROOT / "base_all_metrics.csv", index=False, encoding="utf-8-sig")

    print("[OK] Stages 0-8 training and evaluation completed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the processed experimental-data studies.")
    parser.add_argument("--phase", choices=("scan", "remaining", "all"), default="all")
    parser.add_argument("--timeout", type=int, default=7200, help="Hard timeout for each train/evaluate command in seconds.")
    args = parser.parse_args()
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    if args.phase in ("scan", "all"):
        run_scan(args.timeout)
    if args.phase in ("remaining", "all"):
        run_remaining(args.timeout)


if __name__ == "__main__":
    main()
