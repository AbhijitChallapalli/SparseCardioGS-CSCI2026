"""Evaluation-only baseline using authenticated Stage-1 and observed-registration Fourier state."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import fmean, median
from typing import Any

import numpy as np
import torch

from sparsecardiogs.config import load_config
from sparsecardiogs.data import EvaluationPhaseDataset, ObservedPhaseDataset
from sparsecardiogs.data.audit import dataset_from_mapping
from sparsecardiogs.data.authorization import authorize_execution_role
from sparsecardiogs.environment import environment_report
from sparsecardiogs.evaluation import (
    _clinical_metrics,
    _group_metrics,
    _json_ready,
    _phase_target,
    _temporal_summary,
)
from sparsecardiogs.evaluation_deformation import (
    evaluate_deformation_quality,
    evaluate_gaussian_motion_identifiability,
)
from sparsecardiogs.evaluation_metrics import (
    image_reconstruction_metrics,
    temporal_gradient_error,
    temporal_interval_partition,
)
from sparsecardiogs.optimization import configuration_hash, configure_determinism
from sparsecardiogs.render import SemanticVolumeRenderer
from sparsecardiogs.smoke_validation import select_smoke_backend
from sparsecardiogs.workflows import (
    RestoredSubjectRun,
    _prepare_authenticated_fourier_initialization,
    apply_physical_coordinate_contract,
    build_subject_components,
    normalize_subject_id,
)

BASELINE_NAME = "registration_fourier_initialization_only"
COMPARISON_METHODS = (
    "static_ed_semantic_transport",
    BASELINE_NAME,
    "final_sparsecardiogs",
)
COMPARISON_METRICS = (
    "lv_dice",
    "myo_dice",
    "rv_dice",
    "lv_hd95_mm",
    "myo_hd95_mm",
    "rv_hd95_mm",
    "lv_ef_error_percentage_points",
    "rv_ef_error_percentage_points",
)
LOWER_IS_BETTER = {
    "lv_hd95_mm",
    "myo_hd95_mm",
    "rv_hd95_mm",
    "lv_ef_error_percentage_points",
    "rv_ef_error_percentage_points",
}


def _write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(_json_ready(value), stream, indent=2, sort_keys=True, allow_nan=False)


def construct_registration_fourier_baseline(
    config_path: str | Path,
    *,
    subject_value: str,
    backend_name: str,
    project_root: str | Path,
    device_override: str | None = None,
) -> tuple[RestoredSubjectRun, dict[str, Any]]:
    """Construct frozen initialization state without an optimizer or hidden-target access."""

    config = load_config(config_path)
    apply_physical_coordinate_contract(config)
    authorize_execution_role(
        config, operation="Registration/Fourier baseline", require_dataset_manifest=True
    )
    if config["governance"].get("automatic_hyperparameter_selection") is not False:
        raise PermissionError("Registration/Fourier baseline cannot select hyperparameters")
    seed = int(config["experiment"]["seed"])
    configure_determinism(seed, deterministic=True)
    selected = select_smoke_backend(backend_name, project_root)
    config["render"]["backend"] = selected.identifier
    subject_id = normalize_subject_id(subject_value)
    subject = dataset_from_mapping(config).load_subject(subject_id)
    components = build_subject_components(
        config,
        subject,
        backend_name,
        project_root,
        device_override=device_override,
        backend_selection=selected,
    )
    if components.protocol.es_normalized_index in components.protocol.observed_normalized_indices:
        raise RuntimeError("Registration/Fourier baseline requires held-out ES")
    prepared = _prepare_authenticated_fourier_initialization(
        config,
        components,
        subject_id,
        authenticate_subject_segmentation=False,
    )
    checkpoint_state = prepared["checkpoint_state"]
    if int(checkpoint_state["next_iteration"]) != components.schedule.stage1_iterations:
        raise ValueError("Baseline source is not the exact completed Stage-1 checkpoint")
    components.deformation.load_state_dict(checkpoint_state["deformation"])
    sine = components.deformation.fourier_sine_coefficients
    cosine = components.deformation.fourier_cosine_coefficients
    if sine is None or cosine is None:
        raise RuntimeError("Baseline requires node-specific Fourier coefficients")
    with torch.no_grad():
        sine.copy_(prepared["sine_coefficients"].to(device=sine.device, dtype=sine.dtype))
        cosine.copy_(prepared["cosine_coefficients"].to(device=cosine.device, dtype=cosine.dtype))
    restored = RestoredSubjectRun(
        Path(prepared["provenance"]["stage1_source_run"]),
        config,
        subject,
        components.protocol,
        components.deformation,
        components.renderer,
        selected,
        components.device,
        components.render_affine,
        prepared["checkpoint"],
        components.feature_correspondence,
        components.registration_fields,
    )
    provenance = {
        "git_commit": environment_report()["git_commit"],
        "resolved_config_hash": configuration_hash(config),
        "subject_id": subject_id,
        "diagnosis": subject.metadata.diagnosis,
        "stage1_artifact_sha256": prepared["provenance"]["stage1_checkpoint_sha256"],
        "registration_artifact_hash": components.registration_fields.manifest_hash,
        "fourier_artifact_hash": prepared["artifact_diagnostic"]["artifact_hash"],
        "evaluation_script_version": 2,
        "checkpoint_scope": "authenticated_stage1_only",
        "stage2_or_stage3_checkpoint_read": False,
        "optimizer_constructed": False,
        "optimizer_steps": 0,
        "hidden_target_accessed_during_construction": False,
        "observed_indices": list(components.protocol.observed_normalized_indices),
    }
    return restored, provenance


def render_initialized_semantics(
    restored: RestoredSubjectRun, phases: tuple[int, ...]
) -> dict[int, np.ndarray]:
    """Render requested phases from frozen state; this function accepts no target data."""

    if not phases or any(phase < 0 or phase >= restored.protocol.total_frames for phase in phases):
        raise ValueError("Requested semantic phase is outside the cardiac cycle")
    semantic_config = restored.config.get("semantic_render", {})
    renderer = SemanticVolumeRenderer(
        restored.backend.module,
        output_shape=tuple(int(value) for value in restored.config["render"]["output_shape"]),
        epsilon=float(semantic_config.get("epsilon", restored.config["render"]["epsilon"])),
        beta=float(semantic_config.get("beta", restored.config["render"]["beta"])),
        background_coverage_threshold=float(
            semantic_config.get("background_coverage_threshold", 0.5)
        ),
    ).to(restored.device)
    outputs: dict[int, np.ndarray] = {}
    with torch.no_grad():
        for phase in phases:
            time = torch.tensor(
                phase / restored.protocol.total_frames,
                device=restored.device,
                dtype=restored.deformation.control_nodes.dtype,
            )
            dynamic = restored.deformation(time)
            outputs[phase] = renderer(
                dynamic.mu,
                dynamic.scale,
                dynamic.quaternion,
                dynamic.semantic_label,
                affine=restored.render_affine,
            ).hard_labels.cpu().numpy().copy()
    return outputs


def render_initialized_intensities(restored: RestoredSubjectRun) -> np.ndarray:
    """Render the frozen initialization at all phases from authenticated state alone."""

    outputs = []
    with torch.no_grad():
        for phase in range(restored.protocol.total_frames):
            time = torch.tensor(
                phase / restored.protocol.total_frames,
                device=restored.device,
                dtype=restored.deformation.control_nodes.dtype,
            )
            dynamic = restored.deformation(time)
            rendered = restored.renderer(
                dynamic.mu,
                dynamic.scale,
                dynamic.quaternion,
                dynamic.intensity,
                affine=restored.render_affine,
            )
            outputs.append(rendered.volume.detach().cpu().numpy().copy())
    return np.stack(outputs, axis=0)


def _evaluate_initialized_images(
    restored: RestoredSubjectRun, prediction_cine: np.ndarray
) -> dict[str, Any]:
    """Access targets only after the complete prediction cine has been frozen."""

    observed = ObservedPhaseDataset(restored.subject.volume, restored.protocol)
    held_out = EvaluationPhaseDataset(restored.subject.volume, restored.protocol)
    observed_set = set(restored.protocol.observed_normalized_indices)
    roi = torch.from_numpy((restored.subject.ed_mask > 0).astype(np.float32))
    window = int(restored.config["loss"]["reconstruction"]["ssim_window_size"])
    records: list[dict[str, Any]] = []
    targets = []
    for phase in range(restored.protocol.total_frames):
        target, access_scope = _phase_target(phase, observed, held_out)
        metrics = image_reconstruction_metrics(
            torch.from_numpy(prediction_cine[phase]),
            target,
            roi_mask=roi,
            ssim_window_size=window,
        )
        full_metrics = image_reconstruction_metrics(
            torch.from_numpy(prediction_cine[phase]),
            target,
            roi_mask=None,
            ssim_window_size=window,
        )
        records.append(
            {
                "normalized_phase_index": phase,
                "partition": "observed" if phase in observed_set else "held_out",
                "evaluation_access_scope": access_scope,
                **metrics,
                **{f"full_{key}": value for key, value in full_metrics.items()},
            }
        )
        targets.append(target.numpy().copy())
    target_cine = np.stack(targets, axis=0)
    intervals = []
    for phase in range(restored.protocol.total_frames):
        following = (phase + 1) % restored.protocol.total_frames
        interval = {
                "current_phase": phase,
                "next_phase": following,
                "partition": temporal_interval_partition(
                    phase, following, observed_set, restored.protocol.total_frames
                ),
                "is_cycle_boundary": following == 0,
                "temporal_gradient_error": temporal_gradient_error(
                    torch.from_numpy(prediction_cine[phase]),
                    torch.from_numpy(prediction_cine[following]),
                    torch.from_numpy(target_cine[phase]),
                    torch.from_numpy(target_cine[following]),
                    roi_mask=roi,
                ),
                "full_temporal_gradient_error": temporal_gradient_error(
                    torch.from_numpy(prediction_cine[phase]),
                    torch.from_numpy(prediction_cine[following]),
                    torch.from_numpy(target_cine[phase]),
                    torch.from_numpy(target_cine[following]),
                    roi_mask=None,
                ),
            }
        intervals.append(interval)
        records[phase]["temporal_gradient_error"] = interval["temporal_gradient_error"]
    observed_records = [row for row in records if row["partition"] == "observed"]
    held_out_records = [row for row in records if row["partition"] == "held_out"]
    es = restored.protocol.es_normalized_index
    def group(rows: list[dict[str, Any]]) -> dict[str, Any]:
        result = _group_metrics(rows)
        result["temporal_gradient_error"] = fmean(
            float(row["temporal_gradient_error"]) for row in rows
        )
        return result

    return {
        "metrics_available": [
            "mae", "mse", "rmse", "psnr", "ssim", "nmse", "reconstruction"
        ],
        "all": group(records),
        "observed": group(observed_records),
        "held_out": group(held_out_records),
        "hidden_es": group([records[es]]),
        "temporal": _temporal_summary(intervals),
        "phase_metrics": records,
        "prediction_frozen_before_target_access": True,
    }


def evaluate_registration_fourier_baseline(
    config_path: str | Path,
    *,
    subject_value: str,
    backend_name: str,
    project_root: str | Path,
    output_directory: str | Path,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Evaluate the frozen initialization at ED/hidden ES, with no optimization."""

    restored, provenance = construct_registration_fourier_baseline(
        config_path,
        subject_value=subject_value,
        backend_name=backend_name,
        project_root=project_root,
        device_override=device_override,
    )
    es_index = restored.protocol.es_normalized_index
    prediction_cine = render_initialized_intensities(restored)
    labels = render_initialized_semantics(restored, (0, es_index))
    # Hidden targets enter for the first time here, after construction and prediction are frozen.
    clinical = _clinical_metrics(restored, labels)
    image_metrics = _evaluate_initialized_images(restored, prediction_cine)
    motion = evaluate_gaussian_motion_identifiability(
        restored.deformation,
        total_frames=restored.protocol.total_frames,
        es_index=es_index,
    )
    deformation = evaluate_deformation_quality(
        restored.deformation,
        total_frames=restored.protocol.total_frames,
        output_shape=tuple(int(value) for value in restored.config["render"]["output_shape"]),
        processed_affine=restored.subject.processed_affine,
        cardiac_roi=restored.subject.ed_mask > 0,
        myocardium_mask=restored.subject.ed_mask == 2,
    )
    result = {
        "schema_version": 2,
        "status": "complete",
        "method": BASELINE_NAME,
        "subject_id": provenance["subject_id"],
        "diagnosis": provenance["diagnosis"],
        "construction": {
            "canonical_source": "authenticated_subject_specific_stage1",
            "motion_source": "authenticated_observed_registration_minimum_norm_fourier",
            "appearance_and_scale_source": "frozen_stage1",
            "stage2_or_stage3_optimization": False,
            "optimizer_steps": 0,
        },
        "hidden_es_index": es_index,
        "clinical_metrics": clinical,
        "image_metrics": image_metrics,
        "hidden_es_gaussian_motion": motion["hidden_es"],
        "deformation_diagnostics": deformation,
        "provenance": provenance,
        "no_hidden_target_access": {
            "during_construction": True,
            "during_prediction": True,
            "during_final_evaluation": False,
            "hidden_es_used_for_optimization": False,
        },
        "paper_eligible": bool(restored.config.get("runtime", {}).get("profile_is_paper_eligible")),
    }
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "registration_fourier_initialization_only.json", result)
    _write_json(output / "clinical_metrics.json", clinical)
    _write_json(output / "image_metrics.json", image_metrics)
    _write_json(output / "deformation_metrics.json", deformation)
    (output / "report.md").write_text(
        "# Registration/Fourier initialization-only baseline\n\n"
        "Evaluation-only development baseline. It uses authenticated Stage-1 Gaussians and "
        "observed-registration minimum-norm Fourier coefficients, performs zero optimizer "
        "steps, and accesses hidden ES only after predictions are frozen.\n",
        encoding="utf-8",
    )
    return {"output_directory": str(output), **_json_ready(result)}


def _method_metrics(clinical: dict[str, Any], *, static: bool = False) -> dict[str, float]:
    segmentation = clinical["hidden_es_segmentation"]
    function = clinical["ventricular_function"] if static else clinical
    return {
        **{
            f"{name}_{metric}": float(segmentation[name][metric])
            for name in ("lv", "myo", "rv")
            for metric in ("dice", "hd95_mm")
        },
        "lv_ef_error_percentage_points": float(
            function["lv"]["absolute_ef_error_percentage_points"]
        ),
        "rv_ef_error_percentage_points": float(
            function["rv"]["absolute_ef_error_percentage_points"]
        ),
    }


def _directional_delta(after: dict[str, float], before: dict[str, float]) -> dict[str, float]:
    return {
        metric: (
            before[metric] - after[metric]
            if metric in LOWER_IS_BETTER
            else after[metric] - before[metric]
        )
        for metric in COMPARISON_METRICS
    }


def _comparison_markdown(result: dict[str, Any]) -> str:
    metric_header = " | ".join(COMPARISON_METRICS)
    separator = " | ".join("---:" for _ in COMPARISON_METRICS)
    method_rows = []
    delta_rows = []
    for row in result["subjects"]:
        for method in COMPARISON_METHODS:
            values = " | ".join(f"{row['methods'][method][key]:.8g}" for key in COMPARISON_METRICS)
            method_rows.append(
                f"| patient{row['subject_id']} | {row['diagnosis']} | {method} | {values} |"
            )
        for label, key in (
            ("initialization - static", "directional_delta_initialization_minus_static"),
            ("final - initialization", "directional_delta_final_minus_initialization"),
        ):
            values = " | ".join(f"{row[key][metric]:.8g}" for metric in COMPARISON_METRICS)
            delta_rows.append(f"| patient{row['subject_id']} | {label} | {values} |")
    descriptive_rows = [
        f"| {key} | {values['mean']:.8g} | {values['median']:.8g} | "
        f"{values['minimum']:.8g} | {values['maximum']:.8g} |"
        for key, values in sorted(result["descriptive_statistics"].items())
    ]
    excluded = (
        "\n".join(
            f"- patient{item['subject_id']}: {item['status']}"
            for item in result["subjects_excluded"]
        )
        or "- None"
    )
    return f"""# Registration/Fourier baseline comparison

Evaluated {result["subjects_evaluated"]} legitimately completed frozen-gate subjects. Positive
directional deltas mean improvement. No automatic winner is declared.

## Individual method values

| Subject | Diagnosis | Method | {metric_header} |
|---|---|---|{separator}|
{chr(10).join(method_rows)}

## Directional deltas

| Subject | Contrast | {metric_header} |
|---|---|{separator}|
{chr(10).join(delta_rows)}

## Descriptive statistics

| Series | Mean | Median | Minimum | Maximum |
|---|---:|---:|---:|---:|
{chr(10).join(descriptive_rows)}

## Excluded subjects

{excluded}
"""


def compare_registration_baselines(
    gate_directory: str | Path, output_directory: str | Path
) -> dict[str, Any]:
    """Compare static, initialization-only, and final results without declaring a winner."""

    gate = Path(gate_directory)
    state = json.loads((gate / "gate_state.json").read_text(encoding="utf-8"))
    manifest = json.loads((gate / "gate_manifest.json").read_text(encoding="utf-8"))
    rows = []
    excluded = []
    for item in manifest["subjects"]:
        subject_id = item["subject_id"]
        subject_state = state["subjects"][subject_id]
        if subject_state.get("status") != "summary_complete":
            excluded.append({"subject_id": subject_id, "status": subject_state.get("status")})
            continue
        root = gate / f"patient{subject_id}"
        static_payload = json.loads(
            (root / "baselines" / "baseline_results.json").read_text(encoding="utf-8")
        )["static_semantic_baseline"]
        initialization_payload = json.loads(
            (
                root
                / BASELINE_NAME
                / "registration_fourier_initialization_only.json"
            ).read_text(encoding="utf-8")
        )
        final_payload = json.loads(
            (root / "training" / "evaluation" / "clinical_metrics.json").read_text(
                encoding="utf-8"
            )
        )
        if initialization_payload.get("subject_id") != subject_id:
            raise ValueError(
                "Registration/Fourier baseline subject does not match the gate subject"
            )
        initialization_provenance = initialization_payload.get("provenance", {})
        if initialization_provenance.get("subject_id") != subject_id:
            raise ValueError("Registration/Fourier provenance subject mismatch")
        methods = {
            "static_ed_semantic_transport": _method_metrics(static_payload, static=True),
            BASELINE_NAME: _method_metrics(initialization_payload["clinical_metrics"]),
            "final_sparsecardiogs": _method_metrics(final_payload),
        }
        rows.append(
            {
                "subject_id": subject_id,
                "diagnosis": item["group"],
                "methods": methods,
                "directional_delta_initialization_minus_static": _directional_delta(
                    methods[BASELINE_NAME], methods["static_ed_semantic_transport"]
                ),
                "directional_delta_final_minus_initialization": _directional_delta(
                    methods["final_sparsecardiogs"], methods[BASELINE_NAME]
                ),
                "initialization_provenance": initialization_provenance,
            }
        )
    if not rows:
        raise ValueError("No legitimately completed gate subjects are available")
    series: dict[str, list[float]] = {}
    for row in rows:
        for method, metrics in row["methods"].items():
            for metric, value in metrics.items():
                series.setdefault(f"methods.{method}.{metric}", []).append(value)
        for delta_name in (
            "directional_delta_initialization_minus_static",
            "directional_delta_final_minus_initialization",
        ):
            for metric, value in row[delta_name].items():
                series.setdefault(f"{delta_name}.{metric}", []).append(value)
    descriptive = {
        key: {
            "mean": fmean(values),
            "median": median(values),
            "minimum": min(values),
            "maximum": max(values),
            "individual_values": values,
        }
        for key, values in series.items()
    }
    result = {
        "schema_version": 1,
        "status": "complete" if not excluded else "partial",
        "manifest_hash": manifest["manifest_hash"],
        "methods": list(COMPARISON_METHODS),
        "directional_delta_definition": (
            "Positive means improvement: after-before for Dice; before-after for HD95 and EF error."
        ),
        "subjects_evaluated": len(rows),
        "subjects_excluded": excluded,
        "subjects": rows,
        "descriptive_statistics": descriptive,
        "automatic_winner_declared": False,
        "paper_eligible": False,
    }
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "registration_baseline_comparison.json", result)
    flat_rows = []
    for row in rows:
        flat = {"subject_id": row["subject_id"], "diagnosis": row["diagnosis"]}
        for method, metrics in row["methods"].items():
            flat.update({f"{method}.{key}": value for key, value in metrics.items()})
        for name in (
            "directional_delta_initialization_minus_static",
            "directional_delta_final_minus_initialization",
        ):
            flat.update({f"{name}.{key}": value for key, value in row[name].items()})
        flat_rows.append(flat)
    with (output / "registration_baseline_comparison.csv").open(
        "x", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)
    (output / "registration_baseline_comparison.md").write_text(
        _comparison_markdown(result), encoding="utf-8"
    )
    return {"output_directory": str(output), **result}
