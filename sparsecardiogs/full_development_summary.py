"""Read-only collation of a completed full development run and its frozen evaluations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from sparsecardiogs.optimization import configuration_hash


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required completed artifact is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _select_motion_run(payload: dict[str, Any], run_directory: Path) -> tuple[str, dict[str, Any]]:
    matches = [
        (key, value)
        for key, value in payload.get("runs", {}).items()
        if Path(value.get("run_directory", "")).resolve() == run_directory.resolve()
    ]
    if len(matches) != 1:
        raise ValueError("Motion audit does not contain exactly one matching full run")
    return matches[0]


def _markdown(summary: dict[str, Any]) -> str:
    image = summary["image_metrics"]
    clinical = summary["clinical_metrics"]
    registration = summary["observed_registration_consistency"]
    provenance = summary["stage1_and_fourier_provenance"]
    training = summary["training"]
    iteration_summary = (
        f'{training["conceptual_iterations"]}/{training["new_optimization_iterations"]}'
    )
    return f"""# Full-Duration Patient001 Development Summary

**Status:** {summary["status"]}

**Paper eligible:** false

**Run:** `{summary["run_directory"]}`

**Checkpoint:** `{summary["training"]["final_checkpoint"]}`

This is frozen single-subject development characterization. Registration fields are observed-only
pseudo-correspondence, not ground-truth cardiac motion. Held-out images and hidden end systole
were accessed only by the post-training evaluator and did not select or modify this method.

## Provenance

- Configuration hash: `{summary["configuration_hash"]}`
- Git commit: `{summary["git_commit"]}`
- Stage-1 source: `{provenance["stage1_source_run"]}`
- Stage-1 checkpoint SHA256: `{provenance["stage1_checkpoint_sha256"]}`
- Fourier logical artifact hash: `{provenance["artifact_hash"]}`
- Fourier coefficient artifact hash: `{provenance["coefficient_artifact_hash"]}`
- Registration manifest hash: `{provenance["registration_manifest_hash"]}`
- Conceptual/new optimization iterations: {iteration_summary}
- Training wall clock: {training["wall_clock_seconds"]} seconds
- Peak training VRAM: {training["peak_gpu_memory_bytes"]} bytes

## Image reconstruction

- All phases: {image["all"]}
- Observed phases: {image["observed"]}
- Held-out phases: {image["held_out"]}
- ED: {image["ed"]}
- Hidden ES: {image["hidden_es"]}
- Observed-to-held-out gap: {summary["observed_to_held_out_gap"]}

## Observed registration consistency

{registration}

## Clinical and deformation characterization

- Clinical metrics: {clinical}
- Deformation metrics file: `{summary["artifact_paths"]["deformation_metrics"]}`
- Dynamic-scale diagnostics are retained in `dynamic_scale_metrics` in the JSON summary.

No automatic threshold, ranking, method selection, or subsequent patient001 tuning is performed.
"""


def summarize_full_development_run(
    run_directory: str | Path,
    motion_audit_directory: str | Path,
    output_directory: str | Path,
) -> dict[str, Any]:
    """Collate existing immutable artifacts without loading a model or recomputing metrics."""

    run = Path(run_directory)
    evaluation = run / "evaluation"
    config_path = run / "resolved_config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Run configuration is missing: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    manifest = _read_json(run / "run_manifest.json")
    training = _read_json(run / "training_summary.json")
    initialization = _read_json(run / "fourier_initialization_provenance.json")
    results = _read_json(evaluation / "results.json")
    clinical = _read_json(evaluation / "clinical_metrics.json")
    deformation = _read_json(evaluation / "deformation_metrics.json")
    efficiency = _read_json(evaluation / "efficiency.json")
    motion_path = Path(motion_audit_directory) / "motion_field_audit.json"
    motion = _read_json(motion_path)
    if manifest.get("configuration_hash") != configuration_hash(config):
        raise ValueError("Resolved configuration and manifest hash differ")
    if training.get("status") != "complete" or results.get("status") != "complete":
        raise ValueError("Training and evaluation must both be complete")
    if training.get("conceptual_iterations") != 14_000:
        raise ValueError("Full development run must report 14000 conceptual iterations")
    if training.get("new_optimization_iterations") != 12_000:
        raise ValueError("Full development run must report 12000 new optimization iterations")
    if config.get("governance", {}).get("role") != "development":
        raise PermissionError("Full summary is restricted to a development run")
    if config.get("governance", {}).get("automatic_hyperparameter_selection") is not False:
        raise PermissionError("Automatic hyperparameter selection must remain disabled")
    if config.get("runtime", {}).get("profile_is_paper_eligible") is not False:
        raise PermissionError("Full patient001 development output cannot be paper eligible")
    motion_key, motion_run = _select_motion_run(motion, run)
    registration = motion.get("registration_field_fit", {}).get(motion_key)
    if not registration or not registration.get("available"):
        raise ValueError("Completed motion audit lacks observed registration consistency")
    image = {
        key: results[key] for key in ("all", "observed", "held_out", "ed", "hidden_es")
    }
    metric_names = ("mae", "mse", "rmse", "psnr", "ssim", "nmse", "reconstruction")
    generalization_gap = {
        name: results["held_out"][name] - results["observed"][name]
        for name in metric_names
    }
    summary = {
        "status": "complete",
        "experiment_scope": "frozen_full_duration_patient001_development_characterization",
        "paper_eligible": False,
        "automatic_hyperparameter_selection": False,
        "run_directory": str(run),
        "configuration_hash": manifest["configuration_hash"],
        "git_commit": manifest.get("git_commit"),
        "training": training,
        "stage1_and_fourier_provenance": initialization,
        "registration_manifest_hash": initialization.get("registration_manifest_hash"),
        "motion_audit_identity": motion_key,
        "motion_retention": motion_run["stage_wise_motion_evolution"]["motion_retention"],
        "stage_milestones": motion_run["stage_wise_motion_evolution"],
        "observed_registration_consistency": registration,
        "image_metrics": image,
        "observed_to_held_out_gap": generalization_gap,
        "clinical_metrics": clinical,
        "deformation_metrics": deformation,
        "dynamic_scale_metrics": deformation.get("gaussian_motion_identifiability"),
        "efficiency": efficiency,
        "governance": {
            **config["governance"],
            "hidden_targets_used_for_training_or_selection": False,
            "post_training_evaluation_only": True,
            "registration_pseudo_correspondence_not_ground_truth": True,
            "further_patient001_tuning_authorized": False,
        },
        "artifact_paths": {
            "resolved_config": str(config_path),
            "training_summary": str(run / "training_summary.json"),
            "motion_audit": str(motion_path),
            "image_results": str(evaluation / "results.json"),
            "clinical_metrics": str(evaluation / "clinical_metrics.json"),
            "deformation_metrics": str(evaluation / "deformation_metrics.json"),
            "efficiency": str(evaluation / "efficiency.json"),
        },
    }
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    json_path = output / "full_development_summary.json"
    markdown_path = output / "full_development_summary.md"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    markdown_path.write_text(_markdown(summary), encoding="utf-8")
    return {
        "status": "complete",
        "json": str(json_path),
        "report": str(markdown_path),
    }
