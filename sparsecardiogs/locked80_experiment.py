"""Immutable one-subject orchestration for the frozen locked80 K=6 experiment."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sparsecardiogs.config import load_config
from sparsecardiogs.data.authorization import authorize_execution_role
from sparsecardiogs.optimization import configuration_hash

K = 6
SEED = 2026
ARRAY_TASK_COUNT = 80
LOCKED_MANIFEST = "splits/acdc_eval80.json"
LOCKED_MANIFEST_SHA256 = "564c8a722bcda716351c69a8b505f81fa06c24d5bfed2341f5aa31eb975165a9"
TRAINING_SCIENTIFIC_FINGERPRINT = (
    "99d237a3f3ae6ab3c82644476ee65fc06c611e03d55d52ce5a917cf2fab6d6f8"
)
LOCKED_OUTPUT_SUFFIX = Path("locked80") / "k6_frozen_seed2026_v1"
FAILED_AUTHORIZATION_JOB = "169708"
FAILED_AUTHORIZATION_EXECUTION_COMMIT = "7b6bf175c144365cfea9e0a570a1f60ad26952ef"
FAILED_AUTHORIZATION_TASKS = frozenset({0, 1, 2})

CONFIG_PAIRS = {
    "stage1": (
        "configs/hpc_h100_dev20_sparsity_k6_stage1.yaml",
        "configs/hpc_h100_locked80_k6_stage1.yaml",
    ),
    "registration": (
        "configs/hpc_h100_dev20_sparsity_k6_registration.yaml",
        "configs/hpc_h100_locked80_k6_registration.yaml",
    ),
    "fourier": (
        "configs/hpc_h100_dev20_sparsity_fourier.yaml",
        "configs/hpc_h100_locked80_k6_fourier.yaml",
    ),
    "training": (
        "configs/hpc_h100_dev20_sparsity_k6_training.yaml",
        "configs/hpc_h100_locked80_k6_frozen.yaml",
    ),
}
CONFIG_PATHS = {stage: pair[1] for stage, pair in CONFIG_PAIRS.items()}

ALLOWED_NONSCIENTIFIC_PATHS = frozenset(
    {
        "dataset.subject_manifest",
        "experiment.name",
        "experiment.profile",
        "governance.role",
        "governance.split_manifest",
        "paths.output_root",
        "runtime.result_classification",
    }
)

PIPELINE_STAGES = (
    "stage1_complete",
    "registration_complete",
    "fourier_complete",
    "preflight_complete",
    "training_complete",
    "evaluation_complete",
    "temporal_baselines_complete",
    "initialization_baseline_complete",
)


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _deep_diff(left: Any, right: Any, path: str = "") -> list[dict[str, Any]]:
    differences: list[dict[str, Any]] = []
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            child = f"{path}.{key}" if path else str(key)
            if key not in left:
                differences.append({"path": child, "development": None, "locked": right[key]})
            elif key not in right:
                differences.append({"path": child, "development": left[key], "locked": None})
            else:
                differences.extend(_deep_diff(left[key], right[key], child))
        return differences
    if left != right:
        differences.append({"path": path, "development": left, "locked": right})
    return differences


def scientific_view(config: dict[str, Any]) -> dict[str, Any]:
    """Return the precommitted scientific-only training configuration view."""

    data = deepcopy(config.get("data", {}))
    data.pop("subject_manifest", None)
    dataset = deepcopy(config.get("dataset", {}))
    for key in ("raw_root", "cache_root", "subject_manifest"):
        dataset.pop(key, None)
    return {
        "scientific_seed": config.get("experiment", {}).get("seed"),
        "preprocessing": config.get("preprocessing"),
        "dataset": dataset,
        "data": data,
        "model": config.get("model"),
        "render": config.get("render"),
        "semantic_render": config.get("semantic_render"),
        "loss": config.get("loss"),
        "optimization": config.get("optimization"),
        "runtime_dtype": config.get("runtime", {}).get("dtype"),
        "evaluation": config.get("evaluation"),
    }


def scientific_fingerprint(config: dict[str, Any]) -> str:
    return stable_hash(scientific_view(config))


def audit_stage_profiles(
    project_root: str | Path, env: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Deep-compare all four dev/locked stage pairs without dataset access."""

    root = Path(project_root).resolve()
    environment = dict(os.environ if env is None else env)
    stages: dict[str, Any] = {}
    for stage, (development_path, locked_path) in CONFIG_PAIRS.items():
        development = load_config(root / development_path, env=environment)
        locked = load_config(root / locked_path, env=environment)
        differences = _deep_diff(development, locked)
        for item in differences:
            item["classification"] = (
                "ALLOWED_NONSCIENTIFIC"
                if item["path"] in ALLOWED_NONSCIENTIFIC_PATHS
                else "FORBIDDEN_SCIENTIFIC"
            )
        forbidden = [
            item for item in differences if item["classification"] == "FORBIDDEN_SCIENTIFIC"
        ]
        dev_fingerprint = scientific_fingerprint(development)
        locked_fingerprint = scientific_fingerprint(locked)
        stages[stage] = {
            "development_config": development_path,
            "locked_config": locked_path,
            "development_file_sha256": sha256_file(root / development_path),
            "locked_file_sha256": sha256_file(root / locked_path),
            "development_resolved_config_hash": configuration_hash(development),
            "locked_resolved_config_hash": configuration_hash(locked),
            "resolved_differences": differences,
            "allowed_non_scientific_differences": [
                item for item in differences if item["classification"] == "ALLOWED_NONSCIENTIFIC"
            ],
            "forbidden_scientific_differences": forbidden,
            "development_scientific_fingerprint": dev_fingerprint,
            "locked_scientific_fingerprint": locked_fingerprint,
            "scientific_equivalence": not forbidden and dev_fingerprint == locked_fingerprint,
        }
    forbidden_stages = [
        stage for stage, result in stages.items() if not result["scientific_equivalence"]
    ]
    if forbidden_stages:
        raise ValueError(f"Forbidden locked scientific differences in stages: {forbidden_stages}")
    return {
        "schema_version": 2,
        "allowed_key_paths": sorted(ALLOWED_NONSCIENTIFIC_PATHS),
        "stages": stages,
        "all_stages_scientifically_equivalent": True,
    }


def load_locked_manifest(project_root: str | Path) -> dict[str, Any]:
    """Authenticate the fixed locked split using identifiers/metadata only."""

    path = Path(project_root).resolve() / LOCKED_MANIFEST
    if sha256_file(path) != LOCKED_MANIFEST_SHA256:
        raise ValueError("Locked80 manifest SHA256 mismatch")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    subjects = manifest.get("subjects", [])
    identifiers = [item.get("subject_id") for item in subjects]
    if manifest.get("role") != "locked_evaluation":
        raise PermissionError("Locked runner requires role=locked_evaluation")
    if manifest.get("seed") != SEED:
        raise ValueError("Locked manifest seed must be 2026")
    if len(subjects) != ARRAY_TASK_COUNT or len(set(identifiers)) != ARRAY_TASK_COUNT:
        raise ValueError("Locked manifest must contain exactly 80 unique subjects")
    return manifest


def array_mapping(project_root: str | Path) -> list[dict[str, Any]]:
    """Map 0..79 in the exact order persisted in the locked manifest."""

    manifest = load_locked_manifest(project_root)
    return [
        {
            "array_index": index,
            "subject_id": item["subject_id"],
            "diagnosis": item.get("group"),
            "k": K,
        }
        for index, item in enumerate(manifest["subjects"])
    ]


def _validate_protocol(config: dict[str, Any]) -> None:
    data = config.get("data", {})
    phase = data.get("phase_protocol", {})
    if data.get("observed_phases") != K:
        raise ValueError("Locked protocol is permanently fixed to K=6")
    if data.get("always_include_ed") is not True:
        raise ValueError("Locked protocol must observe ED")
    if phase.get("unseen_es") is not True:
        raise ValueError("Locked protocol must hide ES")
    if phase.get("seed") != SEED or config.get("experiment", {}).get("seed") != SEED:
        raise ValueError("Locked scientific seed must be 2026")


def _expected_output_root(config: dict[str, Any]) -> Path:
    return Path(config["paths"]["output_root"]).resolve()


def preflight_locked80(
    project_root: str | Path, run_root: str | Path, env: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Validate orchestration from configs/manifests only; never load image arrays."""

    root = Path(project_root).resolve()
    environment = dict(os.environ if env is None else env)
    manifest = load_locked_manifest(root)
    audit = audit_stage_profiles(root, environment)
    configs = {
        stage: load_config(root / path, env=environment) for stage, path in CONFIG_PATHS.items()
    }
    for stage, config in configs.items():
        if "data" in config:
            _validate_protocol(config)
        governance = config.get("governance", {})
        if governance.get("role") != "locked_evaluation":
            raise PermissionError(f"{stage} must use locked_evaluation governance")
        if governance.get("automatic_hyperparameter_selection") is not False:
            raise PermissionError("Automatic hyperparameter selection must remain disabled")
        if Path(governance.get("split_manifest", "")).as_posix() != LOCKED_MANIFEST:
            raise PermissionError(f"{stage} does not use the fixed locked manifest")
        if "dataset" in config and Path(
            config["dataset"].get("subject_manifest", "")
        ).as_posix() != LOCKED_MANIFEST:
            raise PermissionError(f"{stage} dataset does not use the fixed locked manifest")
        authorize_execution_role(
            config,
            operation=f"Locked {stage} preflight",
            require_dataset_manifest="dataset" in config,
        )
    training_fingerprint = scientific_fingerprint(configs["training"])
    if training_fingerprint != TRAINING_SCIENTIFIC_FINGERPRINT:
        raise ValueError("Locked training scientific fingerprint changed")
    requested_root = Path(run_root).resolve()
    expected_root = _expected_output_root(configs["training"])
    if requested_root != expected_root:
        raise PermissionError(
            f"Locked output root must be exactly {expected_root}; received {requested_root}"
        )
    return {
        "status": "orchestration_preflight_complete",
        "locked80_accessed": False,
        "tasks": len(manifest["subjects"]),
        "k": K,
        "manifest_sha256": LOCKED_MANIFEST_SHA256,
        "scientific_fingerprint": training_fingerprint,
        "stage_equivalence": audit,
        "output_root": str(expected_root),
    }


def dry_run_locked_command_plan(
    project_root: str | Path,
    run_root: str | Path,
    *,
    array_index: int = 0,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve and authorize every locked command without reading data or artifacts."""

    root = Path(project_root).resolve()
    output_root = Path(run_root).resolve()
    preflight_locked80(root, output_root, env=env)
    if not 0 <= array_index < ARRAY_TASK_COUNT:
        raise IndexError("Locked80 array index must be in 0..79")
    mapping = array_mapping(root)[array_index]
    plan = _command_plan(root, output_root, mapping["subject_id"])
    operation_environment = {**dict(os.environ if env is None else env), **plan[0]["environment"]}
    configs = {
        stage: load_config(root / relative, env=operation_environment)
        for stage, relative in CONFIG_PATHS.items()
    }
    authorize_execution_role(
        configs["stage1"], operation="Stage1", require_dataset_manifest=True
    )
    authorize_execution_role(
        configs["registration"],
        operation="Observed registration generation",
        require_dataset_manifest=True,
    )
    authorize_execution_role(
        configs["fourier"], operation="Fourier fit", require_dataset_manifest=False
    )
    for operation in (
        "Fourier preflight",
        "Final training",
        "Final evaluation",
        "Temporal baselines",
        "Initialization-only baseline",
    ):
        authorize_execution_role(
            configs["training"], operation=operation, require_dataset_manifest=True
        )
    statuses = {
        "stage1": "PASS",
        "registration": "PASS",
        "fourier_fit": "PASS",
        "fourier_preflight": "PASS",
        "final_training": "PASS",
        "final_evaluation": "PASS",
        "temporal_baselines": "PASS",
        "initialization_only_baseline": "PASS",
        "static_ed_baseline_reuse": "PASS",
    }
    return {
        "status": "locked_command_plan_dry_run_complete",
        "subject_id": mapping["subject_id"],
        "locked80_accessed": False,
        "image_arrays_read": False,
        "artifacts_read": False,
        "training_run": False,
        "outcomes_evaluated": False,
        "stages": statuses,
        "commands_resolved": len(plan),
        "static_ed_semantic_transport": "reused_from_temporal_baselines_output",
        "scientific_fingerprint": TRAINING_SCIENTIFIC_FINGERPRINT,
        "boundary": "configuration, authorization, command paths, and declared provenance only",
    }


def _task_paths(run_root: Path, subject_id: str) -> dict[str, Path]:
    root = run_root / f"patient{subject_id}"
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


def _command_plan(project_root: Path, run_root: Path, subject_id: str) -> list[dict[str, Any]]:
    paths = _task_paths(run_root, subject_id)
    configs = {stage: str(project_root / path) for stage, path in CONFIG_PATHS.items()}
    environment = {
        "SPARSITY_MANIFEST": str(project_root / LOCKED_MANIFEST),
        "SPARSITY_STAGE1_SOURCE_RUN": str(paths["stage1"]),
        "SPARSITY_REGISTRATION_ARTIFACT": str(paths["registration"]),
        "SPARSITY_FOURIER_INITIALIZATION": str(paths["fourier"]),
    }
    subject = f"patient{subject_id}"
    python = sys.executable

    def command(stage: str, script: str, *arguments: str) -> dict[str, Any]:
        return {
            "stage": stage,
            "command": [python, str(project_root / script), *arguments],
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
            "--fourier-initialization", str(paths["fourier"]), "--registration-artifact",
            str(paths["registration"]), "--subject", subject, "--backend", "cuda",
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


def _git_commit(project_root: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=project_root, check=True, capture_output=True, text=True
    ).stdout.strip()


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _contract(
    project_root: Path,
    run_root: Path,
    mapping: dict[str, Any],
    plan: list[dict[str, Any]],
    git_commit: str,
) -> dict[str, Any]:
    subject_environment = {**os.environ, **plan[0]["environment"]}
    configs = {}
    for stage, relative in CONFIG_PATHS.items():
        path = project_root / relative
        configs[stage] = {
            "path": relative,
            "file_sha256": sha256_file(path),
            "resolved_config_hash": configuration_hash(load_config(path, env=subject_environment)),
        }
    return {
        "schema_version": 1,
        "array_index": mapping["array_index"],
        "subject_id": mapping["subject_id"],
        "k": K,
        "seed": SEED,
        "locked_manifest_path": LOCKED_MANIFEST,
        "locked_manifest_sha256": LOCKED_MANIFEST_SHA256,
        "git_commit": git_commit,
        "configs": configs,
        "scientific_fingerprint": TRAINING_SCIENTIFIC_FINGERPRINT,
        "observed_phase_protocol": {
            "observed_phases": K,
            "always_include_ed": True,
            "unseen_es": True,
            "seed": SEED,
            "selection": "deterministic_approximately_uniform",
        },
        "command_plan": plan,
        "automatic_hyperparameter_selection": False,
        "alternate_seed_after_failure": False,
        "locked_evaluation": True,
        "hidden_es_used_for_training": False,
        "output_root": str(run_root),
        "static_ed_semantic_transport": "reused_from_temporal_baselines_output",
    }


def _resume_training_command(command: list[str], directory: Path) -> list[str]:
    if not directory.exists():
        return command
    required = (
        directory / "resolved_config.yaml",
        directory / "run_manifest.json",
        directory / "training.jsonl",
        directory / "checkpoints" / "latest.pt",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Training resume lacks authenticated artifacts: {missing}")
    return [*command, "--resume"] if "--resume" not in command else command


def _migrate_failed_authorization_contract(
    *,
    recorded: dict[str, Any],
    contract: dict[str, Any],
    state: dict[str, Any],
    paths: dict[str, Path],
    incident: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Narrowly reauthorize Slurm 169708's pre-data failures under the fix commit."""

    if incident != FAILED_AUTHORIZATION_JOB:
        raise ValueError("Resume task contract mismatch")
    scientific_match = deepcopy(recorded)
    scientific_match["git_commit"] = contract["git_commit"]
    allowed_files = {paths["state"].name, paths["contract"].name}
    present = {item.name for item in paths["root"].iterdir()}
    eligible = (
        recorded.get("git_commit") == FAILED_AUTHORIZATION_EXECUTION_COMMIT
        and recorded.get("array_index") in FAILED_AUTHORIZATION_TASKS
        and recorded.get("scientific_fingerprint") == TRAINING_SCIENTIFIC_FINGERPRINT
        and scientific_match == contract
        and state.get("status") == "failed"
        and state.get("completed", []) == []
        and present <= allowed_files
    )
    if not eligible:
        raise ValueError("Failed task is not eligible for the Slurm 169708 pre-data retry")
    archive = paths["root"] / "task_contract.pre_data_authorization_job169708.json"
    if archive.exists():
        raise FileExistsError(f"Incident contract archive already exists: {archive}")
    _atomic_json(archive, recorded)
    _atomic_json(paths["contract"], contract)
    state["contract_hash"] = stable_hash(contract)
    state["status"] = "not_started"
    state.pop("failure", None)
    state["pre_data_authorization_retry"] = {
        "incident": FAILED_AUTHORIZATION_JOB,
        "array_index": recorded["array_index"],
        "old_execution_commit": recorded["git_commit"],
        "new_execution_commit": contract["git_commit"],
        "old_contract_hash": stable_hash(recorded),
        "scientific_fingerprint_unchanged": True,
        "completed_stages_before_retry": [],
        "outcome_data_inspected": False,
        "training_completed": False,
        "reason": "pre-dataset locked manifest authorization bug",
        "authenticated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_json(paths["state"], state)
    return contract, state


def _run_operation(
    operation: dict[str, Any],
    *,
    paths: dict[str, Path],
    executor: Callable[..., Any],
    resume: bool,
) -> tuple[list[str], float, str]:
    command = list(operation["command"])
    if resume and operation["stage"] in {"stage1_complete", "training_complete"}:
        directory = (
            paths["stage1"]
            if operation["stage"] == "stage1_complete"
            else paths["training"]
        )
        command = _resume_training_command(command, directory)
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    executor(command, check=True, env={**os.environ, **operation["environment"]})
    return command, time.perf_counter() - started, started_at


def run_locked80_task(
    array_index: int,
    run_root: str | Path,
    *,
    project_root: str | Path,
    execute: bool,
    resume: bool = False,
    pre_data_retry_incident: str | None = None,
    executor: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Preflight or execute one immutable task, pausing once for human review."""

    root = Path(project_root).resolve()
    output_root = Path(run_root).resolve()
    preflight = preflight_locked80(root, output_root)
    if not 0 <= array_index < ARRAY_TASK_COUNT:
        raise IndexError("Locked80 array index must be in 0..79")
    mapping = array_mapping(root)[array_index]
    paths = _task_paths(output_root, mapping["subject_id"])
    plan = _command_plan(root, output_root, mapping["subject_id"])
    contract = _contract(root, output_root, mapping, plan, _git_commit(root))
    if not execute:
        return {
            "status": "task_preflight_complete",
            "locked80_accessed": False,
            "preflight": preflight,
            "contract": contract,
        }

    if paths["root"].exists() and not resume:
        raise FileExistsError(f"Refusing to overwrite existing locked subject: {paths['root']}")
    if paths["root"].exists():
        if not paths["state"].is_file() or not paths["contract"].is_file():
            raise FileNotFoundError(
                "Existing locked task lacks task_state.json or task_contract.json"
            )
        state = json.loads(paths["state"].read_text(encoding="utf-8"))
        recorded = json.loads(paths["contract"].read_text(encoding="utf-8"))
        if recorded != contract or state.get("contract_hash") != stable_hash(contract):
            recorded, state = _migrate_failed_authorization_contract(
                recorded=recorded,
                contract=contract,
                state=state,
                paths=paths,
                incident=pre_data_retry_incident,
            )
        if state.get("status") == "complete":
            return {"status": "complete", "task_directory": str(paths["root"])}
    else:
        paths["root"].mkdir(parents=True, exist_ok=False)
        _atomic_json(paths["contract"], contract)
        state = {
            "schema_version": 1,
            "status": "not_started",
            "completed": [],
            "contract_hash": stable_hash(contract),
            "requires_human_review_before_training": True,
            "parameters_modified_after_failure": False,
        }
        _atomic_json(paths["state"], state)

    completed = list(state.get("completed", []))
    human_review_checkpoint_existed_at_start = "preflight_complete" in completed
    if resume and human_review_checkpoint_existed_at_start and "training_complete" not in completed:
        preflight_operation = next(item for item in plan if item["stage"] == "preflight_complete")
        command, elapsed, started_at = _run_operation(
            preflight_operation, paths=paths, executor=executor, resume=False
        )
        state["resume_authentication"] = {
            "stage": "preflight_complete",
            "command_hash": stable_hash(command),
            "started_at_utc": started_at,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_wall_seconds": elapsed,
            "authenticated_existing_stage1_registration_fourier": True,
        }
        _atomic_json(paths["state"], state)

    for operation in plan:
        stage = operation["stage"]
        if stage in completed:
            continue
        try:
            command, elapsed, started_at = _run_operation(
                operation, paths=paths, executor=executor, resume=resume
            )
        except Exception as error:
            state["status"] = "failed"
            state["failure"] = f"{type(error).__name__}: {error}"
            state["parameters_modified_after_failure"] = False
            state["alternate_seed_after_failure"] = False
            _atomic_json(paths["state"], state)
            raise
        completed.append(stage)
        state["completed"] = completed
        state["status"] = stage
        state.setdefault("stage_records", {})[stage] = {
            "command_hash": stable_hash(command),
            "started_at_utc": started_at,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_wall_seconds": elapsed,
        }
        state.pop("failure", None)
        _atomic_json(paths["state"], state)
        if stage == "preflight_complete" and not human_review_checkpoint_existed_at_start:
            return {
                "status": "preflight_complete",
                "requires_human_review_before_training": True,
                "resume_with_identical_contract": True,
                "task_directory": str(paths["root"]),
            }
    state["status"] = "complete"
    state["requires_human_review_before_training"] = False
    _atomic_json(paths["state"], state)
    return {"status": "complete", "task_directory": str(paths["root"])}


def locked80_status(run_root: str | Path) -> dict[str, Any]:
    """Count task-state statuses without opening contracts, images, or results."""

    root = Path(run_root)
    counts = {
        "not_started": ARRAY_TASK_COUNT,
        "stage1_complete": 0,
        "registration_complete": 0,
        "fourier_complete": 0,
        "preflight_complete": 0,
        "training_complete": 0,
        "evaluation_complete": 0,
        "baselines_complete": 0,
        "complete": 0,
        "failed": 0,
    }
    subjects = []
    for state_path in sorted(root.glob("patient*/task_state.json")):
        state = json.loads(state_path.read_text(encoding="utf-8"))
        status = state.get("status", "not_started")
        completed = set(state.get("completed", []))
        display = status
        if status == "failed":
            display = "failed"
        elif status == "complete":
            display = "complete"
        elif {"temporal_baselines_complete", "initialization_baseline_complete"} <= completed:
            display = "baselines_complete"
        elif status == "temporal_baselines_complete":
            display = "evaluation_complete"
        elif status == "initialization_baseline_complete":
            display = "baselines_complete"
        if display not in counts:
            raise ValueError(f"Unknown locked task status: {display}")
        counts["not_started"] -= 1
        counts[display] += 1
        subjects.append({"subject": state_path.parent.name, "status": display})
    if counts["not_started"] < 0:
        raise ValueError("More than 80 locked task states found")
    return {
        "run_root": str(root.resolve()),
        "counts": counts,
        "subjects": subjects,
        "read_only": True,
    }
