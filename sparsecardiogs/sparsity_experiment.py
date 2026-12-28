"""Frozen dev20 K={3,4,6} temporal-sparsity experiment orchestration."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

from sparsecardiogs.config import load_config

SPARSITY_COUNTS = (3, 4, 6)
ARRAY_TASK_COUNT = 60
MANIFEST_PATHS = {k: f"splits/acdc_dev20_k{k}.json" for k in SPARSITY_COUNTS}
CONFIG_PATHS = {
    k: {
        "stage1": f"configs/hpc_h100_dev20_sparsity_k{k}_stage1.yaml",
        "registration": f"configs/hpc_h100_dev20_sparsity_k{k}_registration.yaml",
        "fourier": "configs/hpc_h100_dev20_sparsity_fourier.yaml",
        "training": f"configs/hpc_h100_dev20_sparsity_k{k}_training.yaml",
    }
    for k in SPARSITY_COUNTS
}


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _without_hash(payload: dict[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    result.pop("manifest_hash", None)
    return result


def load_sparsity_manifest(
    path: str | Path, development_manifest: str | Path
) -> dict[str, Any]:
    """Authenticate one K manifest against dev20 without opening any locked manifest."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    expected_hash = stable_hash(_without_hash(payload))
    if payload.get("manifest_hash") != expected_hash:
        raise ValueError(f"Temporal-sparsity manifest hash mismatch: {path}")
    development = json.loads(Path(development_manifest).read_text(encoding="utf-8"))
    if development.get("role") != "development":
        raise PermissionError("Temporal sparsity requires the development manifest")
    if payload.get("subjects") != development.get("subjects"):
        raise PermissionError("Temporal-sparsity subjects must equal dev20 exactly")
    if payload.get("source_manifest_hash") != stable_hash(development):
        raise ValueError("Temporal-sparsity source dev20 manifest hash mismatch")
    if payload.get("observed_phases") not in SPARSITY_COUNTS:
        raise ValueError("Frozen temporal-sparsity K must be exactly one of {3,4,6}")
    if payload.get("unseen_es") is not True:
        raise ValueError("Frozen temporal-sparsity protocol must hide ES")
    if payload.get("locked80_access_permitted") is not False:
        raise PermissionError("Locked80 access must remain forbidden")
    if payload.get("automatic_hyperparameter_selection") is not False:
        raise PermissionError("Automatic hyperparameter selection must remain disabled")
    return payload


def array_mapping(project_root: str | Path) -> list[dict[str, Any]]:
    """Map array indices deterministically in K-major, dev20-manifest order."""

    root = Path(project_root)
    development_path = root / "splits" / "acdc_dev20.json"
    mappings = []
    for k in SPARSITY_COUNTS:
        manifest = load_sparsity_manifest(root / MANIFEST_PATHS[k], development_path)
        for subject in manifest["subjects"]:
            mappings.append(
                {
                    "array_index": len(mappings),
                    "subject_id": subject["subject_id"],
                    "diagnosis": subject["group"],
                    "k": k,
                    "manifest": MANIFEST_PATHS[k],
                    "manifest_hash": manifest["manifest_hash"],
                }
            )
    if len(mappings) != ARRAY_TASK_COUNT:
        raise RuntimeError("Frozen array mapping must contain exactly 60 tasks")
    return mappings


def temporal_sampling_geometry(
    total_frames: int, observed_indices: tuple[int, ...]
) -> dict[str, Any]:
    """Describe periodic gaps using indices only, never image or segmentation values."""

    observed = tuple(sorted(observed_indices))
    if not observed or observed[0] != 0:
        raise ValueError("Observed indices must include ED at zero")
    gaps = [
        (observed[(index + 1) % len(observed)] - observed[index]) % total_frames
        for index in range(len(observed))
    ]
    held_out = [index for index in range(total_frames) if index not in set(observed)]
    nearest = [
        min(min(abs(index - item), total_frames - abs(index - item)) for item in observed)
        for index in held_out
    ]
    return {
        "maximum_temporal_gap": max(gaps),
        "mean_held_out_distance_to_nearest_observation": sum(nearest) / len(nearest),
        "held_out_count": len(held_out),
    }


def _scientific_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    """Remove identifiers and the declared K variable before equality comparison."""

    snapshot = deepcopy(config)
    for section, keys in {
        "experiment": ("name",),
        "governance": ("split_manifest",),
    }.items():
        for key in keys:
            snapshot.get(section, {}).pop(key, None)
    snapshot["data"].pop("observed_phases")
    snapshot["data"]["phase_protocol"].pop("name")
    snapshot["dataset"].pop("subject_manifest")
    return snapshot


def preflight_sparsity_experiment(project_root: str | Path) -> dict[str, Any]:
    """Validate manifests, frozen configs, and array mapping without dataset/result access."""

    root = Path(project_root)
    development = root / "splits" / "acdc_dev20.json"
    manifests = {
        k: load_sparsity_manifest(root / MANIFEST_PATHS[k], development)
        for k in SPARSITY_COUNTS
    }
    env = {
        **os.environ,
        "SPARSITY_MANIFEST": str(root / MANIFEST_PATHS[3]),
        "SPARSITY_REGISTRATION_ARTIFACT": "/immutable/registration",
        "SPARSITY_FOURIER_INITIALIZATION": "/immutable/fourier",
        "SPARSITY_STAGE1_SOURCE_RUN": "/immutable/stage1",
    }
    configurations = {}
    for k in SPARSITY_COUNTS:
        condition_env = {**env, "SPARSITY_MANIFEST": str(root / MANIFEST_PATHS[k])}
        configurations[k] = load_config(root / CONFIG_PATHS[k]["training"], env=condition_env)
        config = configurations[k]
        if int(config["data"]["observed_phases"]) != k:
            raise ValueError(f"K={k} config does not declare exactly {k} phases")
        if config["data"]["phase_protocol"].get("unseen_es") is not True:
            raise ValueError(f"K={k} config does not hide ES")
        if config["governance"].get("automatic_hyperparameter_selection") is not False:
            raise PermissionError("Frozen configurations cannot auto-select hyperparameters")
    snapshots = {k: _scientific_snapshot(value) for k, value in configurations.items()}
    if snapshots[3] != snapshots[4] or snapshots[3] != snapshots[6]:
        raise ValueError("Scientific configurations differ across K beyond phase count/protocol")
    mapping = array_mapping(root)
    return {
        "status": "preflight_complete",
        "k_values": list(SPARSITY_COUNTS),
        "tasks": len(mapping),
        "mapping": mapping,
        "manifest_hashes": {str(k): manifests[k]["manifest_hash"] for k in SPARSITY_COUNTS},
        "all_subjects_equal_dev20": True,
        "locked80_accessed": False,
        "frozen_scientific_configuration_equal_except_k": True,
        "automatic_hyperparameter_selection": False,
    }


def _task_paths(run_root: Path, subject_id: str, k: int) -> dict[str, Path]:
    root = run_root / f"k{k}" / f"patient{subject_id}"
    return {
        "root": root,
        "state": root / "task_state.json",
        "contract": root / "task_contract.json",
        "stage1": root / "stage1",
        "registration": root / "registration",
        "fourier": root / "fourier_initialization",
        "training": root / "training",
        "evaluation": root / "training" / "evaluation",
        "baselines": root / "temporal_baselines",
        "initialization": root / "registration_initialization_image_evaluation",
    }


def _command_plan(
    project_root: Path, run_root: Path, mapping: dict[str, Any]
) -> list[dict[str, Any]]:
    subject = f"patient{mapping['subject_id']}"
    k = int(mapping["k"])
    paths = _task_paths(run_root, mapping["subject_id"], k)
    configs = {key: str(project_root / path) for key, path in CONFIG_PATHS[k].items()}
    environment = {
        "SPARSITY_MANIFEST": str(project_root / mapping["manifest"]),
        "SPARSITY_STAGE1_SOURCE_RUN": str(paths["stage1"]),
        "SPARSITY_REGISTRATION_ARTIFACT": str(paths["registration"]),
        "SPARSITY_FOURIER_INITIALIZATION": str(paths["fourier"]),
    }
    python = sys.executable

    def command(stage: str, script: str, *args: str) -> dict[str, Any]:
        return {
            "stage": stage,
            "command": [python, str(project_root / script), *args],
            "environment": environment,
        }

    return [
        command(
            "stage1_complete", "train_subject.py", "--config", configs["stage1"],
            "--subject", subject, "--backend", "cuda", "--run-dir", str(paths["stage1"]),
        ),
        command(
            "registration_complete", "generate_observed_registration_fields.py", "--config",
            configs["registration"], "--subject", subject, "--output-dir",
            str(paths["registration"]),
        ),
        command(
            "fourier_complete", "fit_subject_fourier_initialization.py", "--config",
            configs["fourier"], "--run-dir", str(paths["stage1"]),
            "--registration-artifact", str(paths["registration"]), "--subject", subject,
            "--output-dir", str(paths["fourier"]),
        ),
        command(
            "preflight_complete", "preflight_fourier_initialization.py", "--config",
            configs["training"], "--stage1-source-run-dir", str(paths["stage1"]),
            "--fourier-initialization", str(paths["fourier"]),
            "--registration-artifact", str(paths["registration"]), "--subject", subject,
            "--backend", "cuda",
        ),
        command(
            "training_complete", "train_subject.py", "--config", configs["training"],
            "--subject", subject, "--backend", "cuda", "--run-dir", str(paths["training"]),
        ),
        command(
            "evaluation_complete", "evaluate_subject.py", "--run-dir", str(paths["training"]),
            "--backend", "cuda", "--no-visualizations",
        ),
        command(
            "temporal_baselines_complete", "evaluate_temporal_baselines.py", "--config",
            configs["training"], "--subject", subject, "--output-dir", str(paths["baselines"]),
        ),
        command(
            "initialization_baseline_complete", "evaluate_registration_fourier_baseline.py",
            "--config", configs["training"], "--subject", subject, "--backend", "cuda",
            "--output-dir", str(paths["initialization"]),
        ),
    ]


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def run_sparsity_task(
    array_index: int,
    run_root: str | Path,
    *,
    project_root: str | Path,
    execute: bool,
    resume: bool = False,
    executor: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Preflight or execute exactly one immutable subject/K array task."""

    preflight = preflight_sparsity_experiment(project_root)
    if not 0 <= array_index < ARRAY_TASK_COUNT:
        raise IndexError("SLURM array index must be in 0..59")
    mapping = preflight["mapping"][array_index]
    root = Path(project_root).resolve()
    output_root = Path(run_root).resolve()
    if any("locked" in part.lower() for part in output_root.parts):
        raise PermissionError("Temporal-sparsity output cannot be under a locked directory")
    paths = _task_paths(output_root, mapping["subject_id"], int(mapping["k"]))
    plan = _command_plan(root, output_root, mapping)
    contract = {
        **mapping,
        "automatic_hyperparameter_selection": False,
        "alternate_seed_after_failure": False,
        "locked80_accessed": False,
        "commands": plan,
    }
    if not execute:
        return {"status": "task_preflight_complete", "contract": contract}
    if paths["root"].exists() and not resume:
        raise FileExistsError(f"Refusing to overwrite existing task: {paths['root']}")
    if paths["root"].exists():
        state = json.loads(paths["state"].read_text(encoding="utf-8"))
        recorded = json.loads(paths["contract"].read_text(encoding="utf-8"))
        if recorded != contract or state.get("contract_hash") != stable_hash(contract):
            raise ValueError("Resume task contract mismatch")
    else:
        paths["root"].mkdir(parents=True)
        paths["contract"].write_text(
            json.dumps(contract, indent=2, sort_keys=True), encoding="utf-8"
        )
        state = {"status": "pending", "completed": [], "contract_hash": stable_hash(contract)}
        _atomic_json(paths["state"], state)
    for operation in plan:
        if operation["stage"] in state["completed"]:
            continue
        command_values = list(operation["command"])
        if operation["stage"] in {"stage1_complete", "training_complete"}:
            run_directory = (
                paths["stage1"]
                if operation["stage"] == "stage1_complete"
                else paths["training"]
            )
            if run_directory.exists():
                if not resume:
                    raise FileExistsError(f"Refusing to overwrite training run: {run_directory}")
                command_values.append("--resume")
        environment = {**os.environ, **operation["environment"]}
        try:
            executor(command_values, check=True, env=environment)
        except Exception as error:
            state["status"] = "failed"
            state["failure"] = f"{type(error).__name__}: {error}"
            state["parameters_modified_after_failure"] = False
            _atomic_json(paths["state"], state)
            raise
        state["completed"].append(operation["stage"])
        state["status"] = operation["stage"]
        state.pop("failure", None)
        _atomic_json(paths["state"], state)
    state["status"] = "complete"
    _atomic_json(paths["state"], state)
    return {"status": "complete", "task_directory": str(paths["root"]), "contract": contract}
