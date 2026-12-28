"""Governance and orchestration for the frozen five-diagnosis development gate."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sparsecardiogs.config import load_config
from sparsecardiogs.data.splits import ACDC_DIAGNOSIS_GROUPS, load_manifest

GATE_SCHEMA_VERSION = 1
SELECTION_RULE = "lexicographically_smallest_subject_id_within_each_development_diagnosis"
SELECTION_RULE_VERSION = "acdc-five-diagnosis-gate-v1"
STAGES = (
    "pending",
    "preprocessed",
    "canonical_complete",
    "registration_complete",
    "fourier_initialization_complete",
    "preflight_passed",
    "training_complete",
    "motion_audit_complete",
    "evaluation_complete",
    "baseline_complete",
    "summary_complete",
)
PIPELINE_STAGES = STAGES[1:]


def _stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_five_subject_gate_manifest(
    development_path: str | Path, locked_path: str | Path
) -> dict[str, Any]:
    """Select one diagnosis-only development subject without opening any result artifact."""

    development_path = Path(development_path)
    locked_path = Path(locked_path)
    development = load_manifest(development_path)
    locked = load_manifest(locked_path)
    if development.get("role") != "development" or locked.get("role") != "locked_evaluation":
        raise ValueError("Gate selection requires development and locked-evaluation manifests")
    locked_ids = {item["subject_id"] for item in locked["subjects"]}
    selected = []
    for group in ACDC_DIAGNOSIS_GROUPS:
        candidates = sorted(
            item["subject_id"]
            for item in development["subjects"]
            if item["group"] == group
        )
        if not candidates:
            raise ValueError(f"Development split has no subject in diagnosis {group}")
        selected.append({"subject_id": candidates[0], "group": group})
    selected_ids = {item["subject_id"] for item in selected}
    overlap = sorted(selected_ids & locked_ids)
    if overlap:
        raise ValueError(f"Diagnosis gate overlaps locked evaluation: {overlap}")
    core = {
        "schema_version": GATE_SCHEMA_VERSION,
        "dataset": "ACDC",
        "role": "development_gate",
        "seed": int(development["seed"]),
        "subjects": selected,
        "source_development_manifest": f"splits/{development_path.name}",
        "source_development_manifest_sha256": sha256_file(development_path),
        "locked_evaluation_manifest": f"splits/{locked_path.name}",
        "locked_evaluation_manifest_sha256": sha256_file(locked_path),
        "selection_rule": SELECTION_RULE,
        "selection_rule_version": SELECTION_RULE_VERSION,
        "selection_rule_hash": _stable_hash(
            {"rule": SELECTION_RULE, "version": SELECTION_RULE_VERSION}
        ),
        "locked_subject_overlap": [],
        "all_subjects_confirmed_in_development": True,
        "automatic_hyperparameter_selection": False,
        "paper_eligible": False,
    }
    return {**core, "manifest_hash": _stable_hash(core)}


def validate_gate_manifest(
    gate_path: str | Path,
    development_path: str | Path,
    locked_path: str | Path,
) -> dict[str, Any]:
    gate_path = Path(gate_path)
    payload = json.loads(gate_path.read_text(encoding="utf-8"))
    manifest_hash = payload.pop("manifest_hash", None)
    if manifest_hash != _stable_hash(payload):
        raise ValueError("Five-subject gate manifest hash mismatch")
    expected = create_five_subject_gate_manifest(development_path, locked_path)
    if {**payload, "manifest_hash": manifest_hash} != expected:
        raise ValueError("Five-subject gate manifest is not the deterministic selection")
    if len(payload["subjects"]) != 5:
        raise ValueError("Five-subject gate must contain exactly five subjects")
    if Counter(item["group"] for item in payload["subjects"]) != Counter(
        ACDC_DIAGNOSIS_GROUPS
    ):
        raise ValueError("Five-subject gate must contain one subject per diagnosis")
    return {**payload, "manifest_hash": manifest_hash}


def _subject_paths(root: Path, subject_id: str) -> dict[str, Path]:
    subject = root / f"patient{subject_id}"
    return {
        "subject": subject,
        "audit": subject / "subject_audit.json",
        "stage1": subject / "stage1",
        "registration": subject / "registration",
        "fourier": subject / "fourier_initialization",
        "training": subject / "training",
        "motion": subject / "motion_audit",
        "baselines": subject / "baselines",
        "summary": subject / "summary",
    }


def command_plan(
    project_root: Path, gate_config: dict[str, Any], run_root: Path, subject_id: str
) -> list[dict[str, Any]]:
    """Create the exact deterministic command sequence for one isolated subject."""

    paths = _subject_paths(run_root, subject_id)
    configs = gate_config["diagnosis_gate"]["configs"]
    python = sys.executable
    env = {
        "GATE_STAGE1_SOURCE_RUN": str(paths["stage1"]),
        "GATE_REGISTRATION_ARTIFACT": str(paths["registration"]),
        "GATE_FOURIER_INITIALIZATION": str(paths["fourier"]),
    }
    def cmd(stage: str, script: str, *arguments: str) -> dict[str, Any]:
        return {
            "stage": stage,
            "command": [python, str(project_root / script), *arguments],
            "environment": env,
        }

    def config_argument(name: str) -> str:
        path = Path(configs[name])
        return str(path if path.is_absolute() else project_root / path)

    return [
        cmd(
            "preprocessed", "audit_gate_subject.py", "--config", config_argument("training"),
            "--subject", f"patient{subject_id}", "--output", str(paths["audit"]),
        ),
        cmd(
            "canonical_complete", "train_subject.py", "--config", config_argument("stage1"),
            "--subject", f"patient{subject_id}", "--backend", "cuda", "--run-dir",
            str(paths["stage1"]),
        ),
        cmd(
            "registration_complete", "generate_observed_registration_fields.py", "--config",
            config_argument("registration"), "--subject", f"patient{subject_id}", "--output-dir",
            str(paths["registration"]),
        ),
        cmd(
            "fourier_initialization_complete", "fit_subject_fourier_initialization.py",
            "--config", config_argument("fourier"), "--run-dir", str(paths["stage1"]),
            "--registration-artifact", str(paths["registration"]), "--subject",
            f"patient{subject_id}", "--output-dir", str(paths["fourier"]),
        ),
        cmd(
            "preflight_passed", "preflight_fourier_initialization.py", "--config",
            config_argument("training"), "--stage1-source-run-dir", str(paths["stage1"]),
            "--fourier-initialization", str(paths["fourier"]), "--registration-artifact",
            str(paths["registration"]), "--subject", f"patient{subject_id}", "--backend", "cuda",
        ),
        cmd(
            "training_complete", "train_subject.py", "--config", config_argument("training"),
            "--subject", f"patient{subject_id}", "--backend", "cuda", "--run-dir",
            str(paths["training"]),
        ),
        cmd(
            "motion_audit_complete", "audit_motion_field.py", "--run-dir",
            str(paths["training"]), "--backend", "cuda", "--output-dir", str(paths["motion"]),
        ),
        cmd(
            "evaluation_complete", "evaluate_subject.py", "--run-dir",
            str(paths["training"]), "--backend", "cuda", "--no-visualizations",
        ),
        cmd(
            "baseline_complete", "evaluate_temporal_baselines.py", "--config",
            config_argument("training"), "--subject", f"patient{subject_id}", "--output-dir",
            str(paths["baselines"]),
        ),
        cmd(
            "summary_complete", "summarize_full_development.py", "--run-dir",
            str(paths["training"]), "--motion-audit-dir", str(paths["motion"]),
            "--output-dir", str(paths["summary"]),
        ),
    ]


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def _artifact_hashes(directory: Path) -> dict[str, str]:
    if not directory.exists():
        return {}
    return {
        str(path.relative_to(directory)): sha256_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _resume_training_command(operation: dict[str, Any], run_directory: Path) -> list[str]:
    """Resume an interrupted subject trainer, never replace its existing directory."""

    command = list(operation["command"])
    if not run_directory.exists():
        return command
    required = (
        run_directory / "resolved_config.yaml",
        run_directory / "run_manifest.json",
        run_directory / "training.jsonl",
        run_directory / "checkpoints" / "latest.pt",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Interrupted training directory lacks authenticated resume artifacts: "
            f"{missing}. It was not deleted or restarted."
        )
    if "--resume" not in command:
        command.append("--resume")
    return command


def diagnosis_gate_status(run_directory: str | Path) -> dict[str, Any]:
    """Return the runner's existing state without probing scientific target artifacts."""

    run_root = Path(run_directory)
    state_path = run_root / "gate_state.json"
    manifest_path = run_root / "gate_manifest.json"
    if not state_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Gate run lacks gate_state.json or gate_manifest.json")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    subjects = []
    for selected in manifest["subjects"]:
        subject_id = selected["subject_id"]
        record = state["subjects"][subject_id]
        completed = record.get("completed", {})
        subjects.append(
            {
                "subject_id": subject_id,
                "diagnosis": selected["group"],
                "current_status": record.get("status", "pending"),
                "failure_reason": record.get("failure_reason"),
                "stages": {
                    stage: {
                        "complete": stage in completed,
                        "elapsed_wall_seconds": completed.get(stage, {}).get(
                            "elapsed_wall_seconds"
                        ),
                        "completed_at_utc": completed.get(stage, {}).get(
                            "completed_at_utc"
                        ),
                    }
                    for stage in PIPELINE_STAGES
                },
            }
        )
    return {
        "schema_version": GATE_SCHEMA_VERSION,
        "run_directory": str(run_root.resolve()),
        "manifest_hash": manifest.get("manifest_hash"),
        "gate_configuration_hash": state.get("gate_configuration_hash"),
        "automatic_hyperparameter_selection": state.get(
            "automatic_hyperparameter_selection"
        ),
        "subjects": subjects,
        "read_only": True,
    }


def run_gate(
    config_path: str | Path,
    run_directory: str | Path,
    *,
    project_root: str | Path,
    execute: bool,
    resume: bool = False,
    continue_on_failure: bool = False,
    executor: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Validate or execute the frozen plan without changing parameters after failures."""

    project_root = Path(project_root).resolve()
    config = load_config(config_path)
    settings = config["diagnosis_gate"]
    manifest_path = (project_root / settings["manifest"]).resolve()
    development_path = (project_root / settings["development_manifest"]).resolve()
    locked_path = (project_root / settings["locked_manifest"]).resolve()
    manifest = validate_gate_manifest(manifest_path, development_path, locked_path)
    if config["governance"] != {
        "role": "development_gate",
        "automatic_hyperparameter_selection": False,
    }:
        raise PermissionError("Diagnosis gate governance must remain frozen and non-selecting")
    run_root = Path(run_directory).resolve()
    locked_root = (project_root / "outputs" / "locked_evaluation").resolve()
    if (
        run_root == locked_root
        or locked_root in run_root.parents
        or "locked_evaluation" in {part.lower() for part in run_root.parts}
    ):
        raise PermissionError("Diagnosis-gate outputs cannot be written under locked evaluation")
    plans = {
        item["subject_id"]: command_plan(project_root, config, run_root, item["subject_id"])
        for item in manifest["subjects"]
    }
    if not execute:
        return {
            "status": "dry_run_complete",
            "manifest_hash": manifest["manifest_hash"],
            "subjects": manifest["subjects"],
            "commands": plans,
            "locked_outputs_accessed": False,
        }
    state_path = run_root / "gate_state.json"
    if run_root.exists() and not resume:
        raise FileExistsError(f"Refusing to overwrite cohort run: {run_root}")
    if resume:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["manifest_hash"] != manifest["manifest_hash"]:
            raise ValueError("Resume manifest hash mismatch")
        if state.get("gate_configuration_hash") != _stable_hash(config):
            raise ValueError("Resume gate configuration hash mismatch")
        if json.loads((run_root / "gate_manifest.json").read_text(encoding="utf-8")) != manifest:
            raise ValueError("Copied gate manifest was modified after run creation")
    else:
        run_root.mkdir(parents=True)
        state = {
            "schema_version": GATE_SCHEMA_VERSION,
            "manifest_hash": manifest["manifest_hash"],
            "gate_configuration_hash": _stable_hash(config),
            "automatic_hyperparameter_selection": False,
            "subjects": {
                item["subject_id"]: {"diagnosis": item["group"], "status": "pending"}
                for item in manifest["subjects"]
            },
        }
        _atomic_json(run_root / "gate_manifest.json", manifest)
        _atomic_json(state_path, state)
    for item in manifest["subjects"]:
        subject_id = item["subject_id"]
        record = state["subjects"][subject_id]
        if record["status"] == "summary_complete":
            continue
        for operation in plans[subject_id]:
            if operation["stage"] in record.get("completed", {}):
                continue
            environment = os.environ.copy()
            environment.update(operation["environment"])
            try:
                command = operation["command"]
                if operation["stage"] == "canonical_complete":
                    command = _resume_training_command(
                        operation, _subject_paths(run_root, subject_id)["stage1"]
                    )
                elif operation["stage"] == "training_complete":
                    command = _resume_training_command(
                        operation, _subject_paths(run_root, subject_id)["training"]
                    )
                started = time.perf_counter()
                started_at = datetime.now(timezone.utc).isoformat()
                executor(command, check=True, env=environment)
                elapsed = time.perf_counter() - started
                record["status"] = operation["stage"]
                record.setdefault("completed", {})[operation["stage"]] = {
                    "command_hash": _stable_hash(command),
                    "artifact_hashes": _artifact_hashes(
                        _subject_paths(run_root, subject_id)["subject"]
                    ),
                    "started_at_utc": started_at,
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_wall_seconds": elapsed,
                    "parameter_repair": False,
                    "alternate_seed": False,
                }
                record.pop("failure_reason", None)
                _atomic_json(state_path, state)
            except Exception as error:
                record["status"] = "failed"
                record["failure_reason"] = f"{type(error).__name__}: {error}"
                record["parameters_modified_after_failure"] = False
                _atomic_json(state_path, state)
                if not continue_on_failure:
                    raise
                break
    failed = [
        subject_id
        for subject_id, record in state["subjects"].items()
        if record["status"] == "failed"
    ]
    return {
        "status": "complete" if not failed else "partial_failure",
        "failed_subjects": failed,
        "run_directory": str(run_root),
        "state": state,
    }
