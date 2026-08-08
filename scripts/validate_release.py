from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


REQUIRED_COLUMNS = ("t", "Ud", "Uq", "Psi_d", "Psi_q", "Id", "Iq")
RESTRICTED_SUFFIXES = {".slx", ".slxc", ".c", ".h", ".out", ".obj", ".mat"}


def check_cache(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing benchmark cache: {path.relative_to(ROOT)}")
    with np.load(path) as cache:
        for key in ("Psid_gt", "Psiq_gt"):
            if key not in cache:
                raise KeyError(f"{path.relative_to(ROOT)} does not contain {key}")
            values = np.asarray(cache[key])
            if values.shape != (40, 40):
                raise ValueError(
                    f"{path.relative_to(ROOT)}:{key} has shape {values.shape}, expected (40, 40)"
                )
            if not np.isfinite(values).all():
                raise ValueError(f"{path.relative_to(ROOT)}:{key} contains non-finite values")


def check_csv(path: Path) -> int:
    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.relative_to(ROOT)} is missing columns: {missing}")
    numeric = frame.loc[:, REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if len(numeric) < 2:
        raise ValueError(f"{path.relative_to(ROOT)} contains fewer than two rows")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(f"{path.relative_to(ROOT)} contains non-finite numeric values")
    return len(frame) - 1


def check_processed_datasets() -> tuple[int, int]:
    data_root = ROOT / "data" / "processed" / "experimental"
    manifest_path = data_root / "dataset_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError("Missing processed dataset manifest")
    manifest = pd.read_csv(manifest_path)
    datasets = sorted(set(manifest["dataset"].astype(str)))
    csv_count = 0
    sample_pairs = 0
    for dataset in datasets:
        root = data_root / dataset
        if not root.is_dir():
            raise FileNotFoundError(f"Missing processed dataset: {root.relative_to(ROOT)}")
        files = sorted(root.glob("*/*.csv"))
        if not files:
            raise FileNotFoundError(f"No CSV files found in {root.relative_to(ROOT)}")
        for path in files:
            sample_pairs += check_csv(path)
            csv_count += 1
    return csv_count, sample_pairs


def check_simulation_datasets() -> tuple[int, int]:
    root = (
        ROOT
        / "data"
        / "simulation"
        / "standstill_error_sensitivity"
        / "error_datasets"
    )
    case_count = 0
    csv_count = 0
    for case_root in sorted(path for path in root.iterdir() if path.is_dir()):
        case_count += 1
        for folder in ("d_axis", "q_axis", "cross"):
            files = [
                path
                for path in sorted((case_root / folder).glob("*.csv"))
                if not path.name.endswith("_diagnostic.csv")
            ]
            if len(files) != 1:
                raise ValueError(
                    f"{(case_root / folder).relative_to(ROOT)} contains {len(files)} training CSV files; expected 1"
                )
            check_csv(files[0])
            csv_count += 1
    return case_count, csv_count


def check_checkpoints() -> int:
    model_paths = sorted((ROOT / "outputs" / "pretrained").glob("**/*.pth"))
    if not model_paths:
        raise FileNotFoundError("No pretrained checkpoints were found")
    for path in model_paths:
        checkpoint = torch.load(path, map_location="cpu")
        if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
            raise ValueError(f"Invalid checkpoint structure: {path.relative_to(ROOT)}")
        metadata = checkpoint.get("metadata", {})
        for key in ("mode", "hidden_dim", "i_norm", "psi_norm"):
            if key not in metadata:
                raise KeyError(f"{path.relative_to(ROOT)} is missing metadata.{key}")
    return len(model_paths)


def check_restricted_assets() -> None:
    forbidden_dirs = {"PaperWriting", "0.55kW_SynRM_PINN", "slprj", "raw"}
    for path in ROOT.rglob("*"):
        relative_parts = set(path.relative_to(ROOT).parts)
        if relative_parts & forbidden_dirs:
            raise ValueError(f"Restricted directory present: {path.relative_to(ROOT)}")
        if path.is_file() and path.suffix.lower() in RESTRICTED_SUFFIXES:
            raise ValueError(f"Restricted source/model file present: {path.relative_to(ROOT)}")
        if path.is_file() and path.name.lower().endswith("_diagnostic.csv"):
            raise ValueError(f"Restricted diagnostic record present: {path.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the public release package.")
    parser.add_argument(
        "--skip-restricted-check",
        action="store_true",
        help="Skip the check for non-public hardware and model-source files.",
    )
    args = parser.parse_args()

    check_cache(ROOT / "data" / "processed" / "filtered_gt_cache.npz")
    check_cache(ROOT / "data" / "simulation" / "simulation_gt_cache.npz")
    processed_csvs, processed_pairs = check_processed_datasets()
    simulation_cases, simulation_csvs = check_simulation_datasets()
    checkpoints = check_checkpoints()
    if not args.skip_restricted_check:
        check_restricted_assets()

    print("[OK] Public release validation passed")
    print(f"  processed CSV files: {processed_csvs}")
    print(f"  processed sample-pair total across dataset views: {processed_pairs}")
    print(f"  simulation error cases: {simulation_cases}")
    print(f"  simulation training CSV files: {simulation_csvs}")
    print(f"  representative checkpoints: {checkpoints}")


if __name__ == "__main__":
    main()
