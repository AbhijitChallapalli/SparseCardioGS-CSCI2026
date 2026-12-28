"""Read-only descriptive aggregation for the frozen five-subject gate."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import fmean, median
from typing import Any


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _get(value: Any, *keys: str, default: Any = None) -> Any:
    for key in keys:
        if not isinstance(value, dict):
            return default
        value = value.get(key, default)
    return value


def _registration(motion: dict[str, Any], run: Path) -> dict[str, Any]:
    for key, value in motion.get("runs", {}).items():
        if Path(value.get("run_directory", "")).resolve() == run.resolve():
            return motion.get("registration_field_fit", {}).get(key, {})
    return {}


def _subject_row(
    root: Path, subject_id: str, diagnosis: str, state: dict[str, Any]
) -> dict[str, Any]:
    subject = root / f"patient{subject_id}"
    row: dict[str, Any] = {
        "subject_id": subject_id,
        "diagnosis": diagnosis,
        "status": state.get("status"),
        "failure_reason": state.get("failure_reason"),
    }
    if state.get("status") != "summary_complete":
        return row
    audit = _read(subject / "subject_audit.json")
    run = subject / "training"
    results = _read(run / "evaluation" / "results.json")
    clinical = _read(run / "evaluation" / "clinical_metrics.json")
    deformation = _read(run / "evaluation" / "deformation_metrics.json")
    efficiency = _read(run / "evaluation" / "efficiency.json")
    training = _read(run / "training_summary.json")
    motion = _read(subject / "motion_audit" / "motion_field_audit.json")
    baseline = _read(subject / "baselines" / "baseline_results.json")
    registration = _registration(motion, run)
    compact = results.get("motion_identifiability_hidden_es", {})
    hidden_groups = _get(
        deformation, "gaussian_motion_identifiability", "hidden_es", "groups", default={}
    )
    hidden_all = hidden_groups.get("all", {})
    jacobian = deformation.get("jacobian_determinant", {})
    row.update(
        {
            "total_phase_count": audit["T"],
            "end_diastolic_index": 0,
            "hidden_end_systolic_index": audit["protocol"]["hidden_es_index"],
            "observed_indices": audit["protocol"]["observed_indices"],
            "sparsecardiogs_held_out": results["held_out"],
            "sparsecardiogs_hidden_es": results["hidden_es"],
            "hidden_es_segmentation": clinical["hidden_es_segmentation"],
            "lv_ef_error_percentage_points": _get(
                clinical, "lv", "absolute_ef_error_percentage_points"
            ),
            "rv_ef_error_percentage_points": _get(
                clinical, "rv", "absolute_ef_error_percentage_points"
            ),
            "static_semantic_baseline": baseline["static_semantic_baseline"],
            "interpolation_baselines": baseline["baselines"],
            "registration": {
                "mean_endpoint_error_mm": registration.get("mean_endpoint_error_mm"),
                "mean_vector_cosine": registration.get("mean_vector_cosine"),
                "mean_magnitude_ratio": registration.get("mean_magnitude_ratio"),
            },
            "motion": {
                "mean_dense_displacement_mm": _get(
                    deformation, "displacement_magnitude_mm", "mean"
                ),
                "p95_dense_displacement_mm": _get(
                    deformation, "displacement_magnitude_mm", "p95"
                ),
                "maximum_dense_displacement_mm": _get(
                    deformation, "displacement_magnitude_mm", "max"
                ),
                "hidden_es_gaussian_translation_mean_mm": compact.get(
                    "translation_mean_mm",
                    _get(hidden_all, "translation_magnitude_mm", "mean"),
                ),
                "hidden_es_gaussian_translation_p95_mm": compact.get(
                    "translation_p95_mm"
                ),
            },
            "jacobian": {
                "mean": jacobian.get("mean"),
                "minimum": jacobian.get("min"),
                "maximum": jacobian.get("max"),
                "fraction_nonpositive": (
                    deformation.get("percent_det_j_le_zero") / 100.0
                    if deformation.get("percent_det_j_le_zero") is not None
                    else None
                ),
            },
            "myocardial_mean_absolute_det_j_minus_one": deformation.get(
                "mean_abs_det_j_minus_one_myocardium"
            ),
            "periodic_temporal_smoothness": _get(
                deformation, "temporal_smoothness", "value"
            ),
            "dynamic_scale": {
                "mean_log_scale_magnitude": _get(
                    hidden_all, "dynamic_log_scale", "mean_absolute_xyz"
                ),
                "mean_scale_factors_xyz": _get(
                    hidden_all, "dynamic_scale_factor", "mean_xyz"
                ),
                "scale_volume_factor": _get(
                    hidden_all, "gaussian_scale_volume_factor", "mean"
                ),
            },
            "runtime": {
                "training_seconds": training.get("wall_clock_seconds"),
                "evaluation_seconds": efficiency.get("evaluation_wall_time_seconds"),
                "peak_training_gpu_memory_bytes": training.get("peak_gpu_memory_bytes"),
                "peak_evaluation_gpu_memory_bytes": efficiency.get("peak_evaluation_vram_bytes"),
            },
        }
    )
    return row


def _numeric_leaves(value: Any, prefix: str = "") -> dict[str, float]:
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            result.update(_numeric_leaves(item, f"{prefix}.{key}" if prefix else key))
        return result
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {prefix: float(value)}
    return {}


def summarize_diagnosis_gate(
    run_directory: str | Path, output_directory: str | Path
) -> dict[str, Any]:
    root = Path(run_directory)
    state = _read(root / "gate_state.json")
    manifest = _read(root / "gate_manifest.json")
    rows = [
        _subject_row(root, item["subject_id"], item["group"], state["subjects"][item["subject_id"]])
        for item in manifest["subjects"]
    ]
    values: dict[str, list[float]] = {}
    for row in rows:
        if row["status"] != "summary_complete":
            continue
        for key, value in _numeric_leaves(row).items():
            values.setdefault(key, []).append(value)
    descriptive = {
        key: {
            "mean": fmean(items),
            "median": median(items),
            "minimum": min(items),
            "maximum": max(items),
            "individual_values": items,
        }
        for key, items in values.items()
    }
    result = {
        "schema_version": 1,
        "status": (
            "complete"
            if all(row["status"] == "summary_complete" for row in rows)
            else "partial"
        ),
        "experiment_scope": "frozen_five_subject_development_gate",
        "paper_eligible": False,
        "automatic_hyperparameter_selection": False,
        "manifest_hash": manifest["manifest_hash"],
        "subjects": rows,
        "descriptive_statistics": descriptive,
        "automatic_gate_decision": None,
    }
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    (output / "five_subject_gate_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    flat = [
        {
            **{
                "subject_id": row["subject_id"],
                "diagnosis": row["diagnosis"],
                "status": row["status"],
            },
            **_numeric_leaves(row),
        }
        for row in rows
    ]
    fields = sorted({key for row in flat for key in row})
    with (output / "five_subject_gate_summary.csv").open(
        "x", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat)
    lines = [
        "# Frozen five-subject diagnosis gate",
        "",
        "This is development evidence only. No automatic gate decision or ranking is made.",
        "",
        "| Subject | Diagnosis | Status |",
        "|---|---|---|",
        *[f"| patient{row['subject_id']} | {row['diagnosis']} | {row['status']} |" for row in rows],
    ]
    (output / "five_subject_gate_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"output_directory": str(output), **result}
