# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "simulation" / "standstill_error_sensitivity"
ERROR_DATA_ROOT = DATA_ROOT / "error_datasets"
CONFIG_ROOT = ROOT / "outputs" / "generated_configs" / "simulation_error_propagation"
OUTPUT_ROOT = ROOT / "outputs" / "runs" / "simulation_error_propagation"
RESULT_ROOT = (
    ROOT
    / "results"
    / "generated"
    / "simulation_error_propagation"
)
COMMAND_ROOT = OUTPUT_ROOT / "cmd"
MANIFEST_PATH = RESULT_ROOT / "training_manifest.csv"

ERROR_CASES = (
    "S0_clean",
    "S5_Vp2",
    "S6_Vm2",
    "S7_N0p5_seed21",
    "S7_N0p5_seed42",
    "S7_N0p5_seed84",
    "S8_N1p0_seed21",
    "S8_N1p0_seed42",
    "S8_N1p0_seed84",
    "S9_N2p0_seed21",
    "S9_N2p0_seed42",
    "S9_N2p0_seed84",
    "S12_Rsp10",
    "S13_Rsm10",
    "S15_Delay1Ts",
    "C1_mild",
    "C2_medium",
    "C3_severe",
)
NETWORK_SIZES = ((4, 4), (8, 6), (16, 8), (32, 16))


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    group: str
    data_case: str
    data_dir: str
    output_dir: str
    model_id: str
    hidden_1: int
    hidden_2: int
    seed: int = 21

    @property
    def hidden_dim(self) -> tuple[int, int]:
        return (self.hidden_1, self.hidden_2)


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def error_output(case_id: str) -> Path:
    return OUTPUT_ROOT / "error_cases" / case_id


def network_output(hidden: tuple[int, int]) -> Path:
    return OUTPUT_ROOT / "network_size" / f"N{hidden[0]}x{hidden[1]}"


def build_specs() -> list[ExperimentSpec]:
    specs: list[ExperimentSpec] = []
    for case_id in ERROR_CASES:
        data_dir = ERROR_DATA_ROOT / case_id
        output_dir = error_output(case_id)
        specs.append(
            ExperimentSpec(
                experiment_id=f"error_{case_id}",
                group="error_propagation",
                data_case=case_id,
                data_dir=relative(data_dir),
                output_dir=relative(output_dir),
                model_id=f"sim_{case_id}_n6x4_s21",
                hidden_1=6,
                hidden_2=4,
            )
        )

    clean_data = ERROR_DATA_ROOT / "S0_clean"
    for hidden in NETWORK_SIZES:
        output_dir = network_output(hidden)
        specs.append(
            ExperimentSpec(
                experiment_id=f"network_N{hidden[0]}x{hidden[1]}",
                group="network_size",
                data_case="S0_clean",
                data_dir=relative(clean_data),
                output_dir=relative(output_dir),
                model_id=f"sim_clean_n{hidden[0]}x{hidden[1]}_s21",
                hidden_1=hidden[0],
                hidden_2=hidden[1],
            )
        )
    return specs


def config_path(spec: ExperimentSpec) -> Path:
    return CONFIG_ROOT / spec.group / f"{spec.experiment_id}.yaml"


def output_path(spec: ExperimentSpec) -> Path:
    return ROOT / spec.output_dir


def model_path(spec: ExperimentSpec) -> Path:
    return output_path(spec) / "models" / f"{spec.model_id}.pth"


def log_path(spec: ExperimentSpec) -> Path:
    return output_path(spec) / "logs" / f"{spec.model_id}.csv"


def eval_path(spec: ExperimentSpec) -> Path:
    return output_path(spec) / "evaluation_results" / "evaluation_metrics.csv"


def make_config(spec: ExperimentSpec) -> dict[str, object]:
    return {
        "mode": "PINN",
        "seed": spec.seed,
        "data": {
            "data_dir": spec.data_dir,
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
            "w_sym": 0.5,
            "w_pde": 0.1,
            "w_cross": 0.0,
            "use_pde_loss": True,
            "use_cross_loss": False,
            "use_pcgrad": True,
            "log_gradient_cosine": True,
            "grad_cosine_batches": 1,
            "early_stop_lr": 1e-5,
        },
        "output": {"dir": spec.output_dir, "model_id": spec.model_id},
        "evaluation": {"generate_plots": False, "include_baselines": False},
        "experiment": {
            "group": spec.group,
            "case": spec.data_case,
            "protocol": "MSE+R+PDE+PCGrad",
            "benchmark": "data/simulation/simulation_gt_cache.npz",
        },
    }


def write_configs(specs: list[ExperimentSpec]) -> None:
    for spec in specs:
        path = config_path(spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(make_config(spec), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )


def audit_inputs(specs: list[ExperimentSpec]) -> None:
    errors: list[str] = []
    benchmark = ROOT / "data" / "simulation" / "simulation_gt_cache.npz"
    if not benchmark.exists():
        errors.append(f"Missing benchmark: {relative(benchmark)}")

    for case_id in ERROR_CASES:
        case_root = ERROR_DATA_ROOT / case_id
        for folder in ("d_axis", "q_axis", "cross"):
            files = sorted((case_root / folder).glob("*.csv"))
            files = [path for path in files if not path.name.endswith("_diagnostic.csv")]
            if len(files) != 1:
                errors.append(f"{relative(case_root / folder)}: expected 1 training CSV, got {len(files)}")
                continue
            frame = pd.read_csv(files[0])
            if list(frame.columns) != ["t", "Ud", "Uq", "Psi_d", "Psi_q", "Id", "Iq"]:
                errors.append(f"{relative(files[0])}: invalid columns {list(frame.columns)}")
            if len(frame) < 2:
                errors.append(f"{relative(files[0])}: fewer than two rows")

    unique_ids = {spec.experiment_id for spec in specs}
    if len(unique_ids) != len(specs):
        errors.append("Experiment IDs are not unique")
    if len(specs) != 22:
        errors.append(f"Expected 22 training specs, got {len(specs)}")
    if errors:
        raise RuntimeError("Input audit failed:\n- " + "\n- ".join(errors))


def validate_existing(spec: ExperimentSpec) -> bool:
    if not model_path(spec).exists() or not log_path(spec).exists():
        return False
    try:
        checkpoint = torch.load(model_path(spec), map_location="cpu")
        metadata = checkpoint.get("metadata", {})
        log = pd.read_csv(log_path(spec))
        return bool(
            metadata.get("model_id") == spec.model_id
            and list(metadata.get("hidden_dim", [])) == list(spec.hidden_dim)
            and int(metadata.get("seed", -1)) == spec.seed
            and abs(float(metadata.get("w_sym", -1)) - 0.5) < 1e-12
            and abs(float(metadata.get("w_pde", -1)) - 0.1) < 1e-12
            and bool(metadata.get("use_pde_loss"))
            and bool(metadata.get("use_pcgrad"))
            and not log.empty
            and float(log["lr"].iloc[-1]) <= 1e-5 + 1e-12
        )
    except Exception:
        return False


def run_command(command: list[str], tag: str, timeout_s: int) -> float:
    COMMAND_ROOT.mkdir(parents=True, exist_ok=True)
    log_file = COMMAND_ROOT / f"{tag}.log"
    print(f"\n[RUN] {' '.join(command)}", flush=True)
    print(f"[LOG] {relative(log_file)}", flush=True)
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
    stream_done = False
    last_monitor = started
    last_line = ""
    with log_file.open("w", encoding="utf-8") as handle:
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
                if item.strip():
                    last_line = item.strip()

            elapsed = time.time() - started
            if elapsed > timeout_s:
                process.kill()
                raise TimeoutError(f"{tag} exceeded {timeout_s} s")
            if time.time() - last_monitor >= 30:
                print(f"[MONITOR] {tag}: {elapsed:.0f} s; {last_line[-140:]}", flush=True)
                last_monitor = time.time()

    return_code = process.wait()
    elapsed = time.time() - started
    if return_code != 0:
        raise RuntimeError(f"{tag} failed with exit code {return_code}; see {relative(log_file)}")
    print(f"[DONE] {tag}: {elapsed:.1f} s", flush=True)
    return elapsed


def manifest_rows(specs: list[ExperimentSpec]) -> list[dict[str, object]]:
    previous: dict[str, dict[str, object]] = {}
    if MANIFEST_PATH.exists():
        for row in pd.read_csv(MANIFEST_PATH).to_dict("records"):
            previous[str(row["experiment_id"])] = row
    rows: list[dict[str, object]] = []
    for spec in specs:
        row: dict[str, object] = asdict(spec)
        old = previous.get(spec.experiment_id, {})
        row.update(
            {
                "hidden_dim": f"{spec.hidden_1}-{spec.hidden_2}",
                "config": relative(config_path(spec)),
                "model": relative(model_path(spec)),
                "log": relative(log_path(spec)),
                "evaluation": relative(eval_path(spec)),
                "status": old.get("status", "prepared"),
                "train_wall_time_s": old.get("train_wall_time_s", ""),
            }
        )
        rows.append(row)
    return rows


def save_manifest(rows: list[dict[str, object]]) -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(MANIFEST_PATH, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--train-timeout", type=int, default=1800)
    args = parser.parse_args()

    specs = build_specs()
    audit_inputs(specs)
    write_configs(specs)
    rows = manifest_rows(specs)
    save_manifest(rows)
    print(f"[PREPARED] {len(specs)} configs; manifest={relative(MANIFEST_PATH)}", flush=True)
    if args.prepare_only:
        return

    for index, (spec, row) in enumerate(zip(specs, rows), start=1):
        print(f"\n=== [{index}/{len(specs)}] {spec.experiment_id} ===", flush=True)
        complete = validate_existing(spec)
        if complete and not args.force:
            print("[SKIP] Existing model/log passed metadata and early-stop checks.", flush=True)
            row["status"] = "completed_existing"
        else:
            row["status"] = "training"
            save_manifest(rows)
            try:
                elapsed = run_command(
                    [sys.executable, "-u", "train.py", "--config", relative(config_path(spec))],
                    f"train_{spec.experiment_id}",
                    args.train_timeout,
                )
            except Exception as exc:
                row["status"] = f"failed: {exc}"
                save_manifest(rows)
                raise
            row["status"] = "trained"
            row["train_wall_time_s"] = round(elapsed, 3)
            save_manifest(rows)

        if not eval_path(spec).exists() or not complete or args.force:
            row["status"] = "evaluating"
            save_manifest(rows)
            try:
                run_command(
                    [
                        sys.executable,
                        "-u",
                        "evaluate.py",
                        "--config",
                        relative(config_path(spec)),
                        "--no-generate_plots",
                        "--no-include_baselines",
                    ],
                    f"evaluate_{spec.experiment_id}",
                    300,
                )
            except Exception as exc:
                row["status"] = f"evaluation_failed: {exc}"
                save_manifest(rows)
                raise
        row["status"] = "completed"
        save_manifest(rows)

    summary = {
        "status": "completed",
        "training_runs": len(specs),
        "error_cases": len(ERROR_CASES),
        "additional_network_sizes": len(NETWORK_SIZES),
        "protocol": {
            "loss": "MSE+R+PDE",
            "lambda_R": 0.5,
            "w_PDE": 0.1,
            "PCGrad": True,
            "batch_size": 128,
            "max_epochs": 1000,
            "early_stop_lr": 1e-5,
            "seed": 21,
        },
    }
    (RESULT_ROOT / "execution_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[COMPLETE] {len(specs)} training/evaluation runs.", flush=True)


if __name__ == "__main__":
    main()
