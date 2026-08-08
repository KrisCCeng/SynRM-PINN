# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_simulation_error_propagation import run_command


CONFIG_ROOT = ROOT / "outputs" / "generated_configs" / "practical_network_size_multiseed"
OUTPUT_ROOT = ROOT / "outputs" / "runs" / "practical_network_size_multiseed"
RESULT_ROOT = (
    ROOT
    / "results"
    / "generated"
    / "practical_network_size_multiseed"
)
MANIFEST_PATH = RESULT_ROOT / "execution_manifest.csv"
ARCHITECTURES = ((4, 4), (6, 4), (8, 6), (16, 8), (32, 16))
SEEDS = (21, 42, 84, 126, 168)
DOMAINS = ("c2_medium", "experiment")
DATA_DIRS = {
    "c2_medium": "data/simulation/standstill_error_sensitivity/error_datasets/C2_medium",
    "experiment": "data/processed/experimental/D130-Q100-D110Q200-2C",
}


@dataclass(frozen=True)
class Spec:
    domain: str
    architecture: str
    hidden_1: int
    hidden_2: int
    seed: int
    config: str
    output_dir: str
    model_id: str
    source: str

    @property
    def hidden_dim(self) -> tuple[int, int]:
        return self.hidden_1, self.hidden_2

    @property
    def config_path(self) -> Path:
        return ROOT / self.config

    @property
    def output_path(self) -> Path:
        return ROOT / self.output_dir

    @property
    def model_path(self) -> Path:
        return self.output_path / "models" / f"{self.model_id}.pth"

    @property
    def log_path(self) -> Path:
        return self.output_path / "logs" / f"{self.model_id}.csv"

    @property
    def evaluation_path(self) -> Path:
        return self.output_path / "evaluation_results" / "evaluation_metrics.csv"


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def c2_seed21(hidden: tuple[int, int]) -> tuple[Path, Path, str]:
    h1, h2 = hidden
    config = (
        ROOT
        / "configs"
        / "simulation_error_propagation"
        / "nonideal_network_size"
        / f"network_C2_medium_N{h1}x{h2}_seed21.yaml"
    )
    if hidden == (6, 4):
        output = ROOT / "outputs" / "simulation_error_propagation" / "error_cases" / "C2_medium"
    else:
        output = (
            ROOT
            / "outputs"
            / "simulation_error_propagation"
            / "nonideal_network_size"
            / "C2_medium"
            / f"N{h1}x{h2}"
        )
    return config, output, f"sim_C2_medium_n{h1}x{h2}_s21"


def experiment_existing(hidden: tuple[int, int], seed: int) -> tuple[Path, Path, str] | None:
    h1, h2 = hidden
    output = ROOT / "outputs" / "nr" / "D130-Q100-D110Q200-2C"
    if seed == 21 and hidden != (6, 4):
        model_id = f"n{h1}x{h2}"
        return ROOT / "configs" / "nr" / f"D130-Q100-D110Q200-2C_{model_id}.yaml", output, model_id
    if hidden == (6, 4) and seed in (21, 42, 84):
        model_id = f"x1s{seed}"
        return ROOT / "configs" / "nr" / f"D130-Q100-D110Q200-2C_{model_id}.yaml", output, model_id
    return None


def build_specs() -> list[Spec]:
    specs: list[Spec] = []
    for domain in DOMAINS:
        for hidden in ARCHITECTURES:
            h1, h2 = hidden
            for seed in SEEDS:
                config = CONFIG_ROOT / domain / f"network_N{h1}x{h2}_seed{seed}.yaml"
                output = OUTPUT_ROOT / domain / f"N{h1}x{h2}" / f"seed{seed}"
                prefix = "c2" if domain == "c2_medium" else "exp"
                model_id = f"{prefix}_n{h1}x{h2}_s{seed}"
                source = "new"

                specs.append(
                    Spec(
                        domain=domain,
                        architecture=f"[{h1},{h2}]",
                        hidden_1=h1,
                        hidden_2=h2,
                        seed=seed,
                        config=relative(config),
                        output_dir=relative(output),
                        model_id=model_id,
                        source=source,
                    )
                )
    return specs


def make_config(spec: Spec) -> dict[str, object]:
    benchmark = (
        "data/simulation/simulation_gt_cache.npz"
        if spec.domain == "c2_medium"
        else "data/processed/filtered_gt_cache.npz"
    )
    return {
        "mode": "PINN",
        "seed": spec.seed,
        "data": {
            "data_dir": DATA_DIRS[spec.domain],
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
            "group": "practical_network_size_multiseed",
            "domain": spec.domain,
            "protocol": "MSE+R+PDE+PCGrad",
            "benchmark": benchmark,
        },
    }


def write_new_configs(specs: list[Spec]) -> None:
    for spec in specs:
        if spec.source != "new":
            continue
        spec.config_path.parent.mkdir(parents=True, exist_ok=True)
        spec.config_path.write_text(
            yaml.safe_dump(make_config(spec), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )


def validate_result(spec: Spec, *, require_evaluation: bool) -> bool:
    if not spec.model_path.exists() or not spec.log_path.exists():
        return False
    if require_evaluation and not spec.evaluation_path.exists():
        return False
    try:
        checkpoint = torch.load(spec.model_path, map_location="cpu")
        metadata = checkpoint.get("metadata", {})
        log = pd.read_csv(spec.log_path)
        valid = bool(
            metadata.get("model_id") == spec.model_id
            and list(metadata.get("hidden_dim", [])) == list(spec.hidden_dim)
            and int(metadata.get("seed", -1)) == spec.seed
            and int(metadata.get("batch_size", -1)) == 128
            and int(metadata.get("max_epochs", -1)) == 1000
            and abs(float(metadata.get("early_stop_lr", -1)) - 1e-5) < 1e-12
            and abs(float(metadata.get("w_sym", -1)) - 0.5) < 1e-12
            and abs(float(metadata.get("w_pde", -1)) - 0.1) < 1e-12
            and bool(metadata.get("use_pde_loss"))
            and bool(metadata.get("use_pcgrad"))
            and not log.empty
            and float(log["lr"].iloc[-1]) <= 1e-5 + 1e-12
        )
        if require_evaluation:
            evaluation = pd.read_csv(spec.evaluation_path)
            valid = valid and len(evaluation[evaluation["Model"] == spec.model_id]) == 1
        return valid
    except Exception:
        return False


def audit_data() -> list[str]:
    errors: list[str] = []
    for domain, data_dir in DATA_DIRS.items():
        root = ROOT / data_dir
        for folder in ("d_axis", "q_axis", "cross"):
            files = [
                path
                for path in sorted((root / folder).glob("*.csv"))
                if not path.name.endswith("_diagnostic.csv")
            ]
            if len(files) != 1:
                errors.append(f"{domain}/{folder}: expected 1 training CSV, got {len(files)}")
                continue
            frame = pd.read_csv(files[0])
            expected = ["t", "Ud", "Uq", "Psi_d", "Psi_q", "Id", "Iq"]
            if list(frame.columns) != expected:
                errors.append(f"{relative(files[0])}: invalid columns {list(frame.columns)}")
            if len(frame) < 2:
                errors.append(f"{relative(files[0])}: fewer than two rows")

    for benchmark in (
        ROOT / "data" / "simulation" / "simulation_gt_cache.npz",
        ROOT / "data" / "processed" / "filtered_gt_cache.npz",
    ):
        if not benchmark.exists():
            errors.append(f"Missing benchmark: {relative(benchmark)}")
    return errors


def audit(specs: list[Spec]) -> None:
    errors = audit_data()
    if len(specs) != 50:
        errors.append(f"Expected 50 domain/architecture/seed specs, got {len(specs)}")
    keys = {(spec.domain, spec.architecture, spec.seed) for spec in specs}
    if len(keys) != 50:
        errors.append("Domain/architecture/seed keys are not unique")
    for spec in specs:
        if spec.source == "existing" and not validate_result(spec, require_evaluation=True):
            errors.append(
                f"Existing result failed metadata/log/evaluation validation: "
                f"{spec.domain} {spec.architecture} seed={spec.seed} ({spec.model_id})"
            )
    if errors:
        raise RuntimeError("Practical network-size audit failed:\n- " + "\n- ".join(errors))


def manifest_rows(specs: list[Spec]) -> list[dict[str, object]]:
    previous: dict[tuple[str, str, int], dict[str, object]] = {}
    if MANIFEST_PATH.exists():
        for row in pd.read_csv(MANIFEST_PATH).to_dict("records"):
            previous[(str(row["domain"]), str(row["architecture"]), int(row["seed"]))] = row

    rows: list[dict[str, object]] = []
    for spec in specs:
        row = asdict(spec)
        old = previous.get((spec.domain, spec.architecture, spec.seed), {})
        row.update(
            {
                "data_dir": DATA_DIRS[spec.domain],
                "model": relative(spec.model_path),
                "log": relative(spec.log_path),
                "evaluation": relative(spec.evaluation_path),
                "status": "completed_existing" if spec.source == "existing" else old.get("status", "prepared"),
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
    parser.add_argument("--domain", choices=("all",) + DOMAINS, default="all")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--train-timeout", type=int, default=1800)
    args = parser.parse_args()

    specs = build_specs()
    write_new_configs(specs)
    audit(specs)
    rows = manifest_rows(specs)
    save_manifest(rows)

    selected = [
        (spec, row)
        for spec, row in zip(specs, rows)
        if spec.source == "new" and (args.domain == "all" or spec.domain == args.domain)
    ]
    existing_count = sum(
        1
        for spec in specs
        if spec.source == "existing" and (args.domain == "all" or spec.domain == args.domain)
    )
    print(
        f"[PREPARED] domain={args.domain}; reused={existing_count}; "
        f"new_or_resumable={len(selected)}; manifest={relative(MANIFEST_PATH)}",
        flush=True,
    )
    if args.prepare_only:
        return

    for index, (spec, row) in enumerate(selected, start=1):
        tag = f"{spec.domain}_N{spec.hidden_1}x{spec.hidden_2}_seed{spec.seed}"
        print(f"\n=== [{index}/{len(selected)}] {tag} ===", flush=True)
        complete = validate_result(spec, require_evaluation=True)
        if complete and not args.force:
            row["status"] = "completed_existing"
            save_manifest(rows)
            print("[SKIP] Existing model/log/evaluation passed validation.", flush=True)
            continue

        model_complete = validate_result(spec, require_evaluation=False)
        if not model_complete or args.force:
            row["status"] = "training"
            save_manifest(rows)
            try:
                elapsed = run_command(
                    [sys.executable, "-u", "train.py", "--config", spec.config],
                    f"train_{tag}",
                    args.train_timeout,
                )
            except Exception as exc:
                row["status"] = f"failed: {exc}"
                save_manifest(rows)
                raise
            row["train_wall_time_s"] = round(elapsed, 3)

        row["status"] = "evaluating"
        save_manifest(rows)
        try:
            run_command(
                [
                    sys.executable,
                    "-u",
                    "evaluate.py",
                    "--config",
                    spec.config,
                    "--no-generate_plots",
                    "--no-include_baselines",
                ],
                f"evaluate_{tag}",
                300,
            )
        except Exception as exc:
            row["status"] = f"evaluation_failed: {exc}"
            save_manifest(rows)
            raise
        row["status"] = "completed"
        save_manifest(rows)

    print(f"\n[COMPLETE] domain={args.domain}", flush=True)


if __name__ == "__main__":
    main()
