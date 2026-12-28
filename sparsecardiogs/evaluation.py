"""Checkpoint-only scientific evaluation and completed-result aggregation."""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
import torch

from sparsecardiogs.data import EvaluationPhaseDataset, ObservedPhaseDataset
from sparsecardiogs.evaluation_deformation import (
    evaluate_deformation_quality,
    evaluate_gaussian_motion_identifiability,
)
from sparsecardiogs.evaluation_metrics import (
    ACDC_STRUCTURES,
    dice_score,
    ejection_fraction,
    hd95_mm,
    image_reconstruction_metrics,
    json_metric,
    structure_volume_ml,
    temporal_gradient_error,
    temporal_interval_partition,
)
from sparsecardiogs.evaluation_visualization import (
    export_cycle_boundary_visualization,
    export_ed_diagnostics,
    export_phase_visualizations,
    selected_phase_indices,
)
from sparsecardiogs.render import SemanticVolumeRenderer
from sparsecardiogs.workflows import RestoredSubjectRun, restore_subject_run

ROI_METRIC_NAMES = ("reconstruction", "l1", "mae", "mse", "rmse", "psnr", "ssim", "nmse")
FULL_METRIC_NAMES = tuple(f"full_{name}" for name in ROI_METRIC_NAMES)
METRIC_NAMES = ROI_METRIC_NAMES


def _json_ready(value: Any) -> Any:
    if isinstance(value, float):
        return json_metric(value)
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _write_json_exclusive(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(_json_ready(value), stream, indent=2, sort_keys=True, allow_nan=False)


def _mean_metrics(
    records: list[dict[str, Any]], names: tuple[str, ...] = ROI_METRIC_NAMES
) -> dict[str, float | int]:
    keys = tuple(name.removeprefix("full_") for name in names)
    if not records:
        return {"count": 0, **{key: float("nan") for key in keys}}
    return {
        "count": len(records),
        **{
            key: fmean(float(record[name]) for record in records)
            for key, name in zip(keys, names, strict=True)
        },
    }


def _group_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {**_mean_metrics(records), "full_volume": _mean_metrics(records, FULL_METRIC_NAMES)}


def _phase_target(
    normalized_index: int,
    observed: ObservedPhaseDataset,
    held_out: EvaluationPhaseDataset,
) -> tuple[torch.Tensor, str]:
    source = observed if normalized_index in observed.normalized_indices else held_out
    sample = source[normalized_index]
    return torch.from_numpy(
        np.array(sample.frame, dtype=np.float32, copy=True)
    ), sample.access_scope


def _temporal_summary(intervals: list[dict[str, Any]]) -> dict[str, Any]:
    def summary(selected: list[dict[str, Any]]) -> dict[str, Any]:
        if not selected:
            return {"count": 0, "mean_temporal_gradient_error": float("nan")}
        return {
            "count": len(selected),
            "mean_temporal_gradient_error": fmean(
                float(record["temporal_gradient_error"]) for record in selected
            ),
            "mean_full_volume_temporal_gradient_error": fmean(
                float(record["full_temporal_gradient_error"]) for record in selected
            ),
        }

    return {
        "definition": (
            "ROI mean absolute error between predicted and ground-truth forward temporal "
            "differences; all T intervals are periodic and include last phase to ED"
        ),
        "all": summary(intervals),
        "observed_adjacent": summary(
            [record for record in intervals if record["partition"] == "observed_adjacent"]
        ),
        "fully_held_out": summary(
            [record for record in intervals if record["partition"] == "fully_held_out"]
        ),
        "mixed": summary([record for record in intervals if record["partition"] == "mixed"]),
        "cycle_boundary": summary([record for record in intervals if record["is_cycle_boundary"]]),
    }


def _clinical_function(
    predicted_ed: np.ndarray,
    predicted_es: np.ndarray,
    target_ed: np.ndarray,
    target_es: np.ndarray,
    *,
    label: int,
    voxel_volume_mm3: float,
) -> dict[str, Any]:
    pred_edv = structure_volume_ml(predicted_ed, label, voxel_volume_mm3)
    pred_esv = structure_volume_ml(predicted_es, label, voxel_volume_mm3)
    gt_edv = structure_volume_ml(target_ed, label, voxel_volume_mm3)
    gt_esv = structure_volume_ml(target_es, label, voxel_volume_mm3)
    pred_ef = ejection_fraction(pred_edv, pred_esv) if pred_edv > 0 else None
    gt_ef = ejection_fraction(gt_edv, gt_esv) if gt_edv > 0 else None
    return {
        "status": "complete" if pred_ef is not None and gt_ef is not None else "undefined_zero_edv",
        "edv_pred_ml": pred_edv,
        "esv_pred_ml": pred_esv,
        "ef_pred_percent": pred_ef,
        "edv_gt_ml": gt_edv,
        "esv_gt_ml": gt_esv,
        "ef_gt_percent": gt_ef,
        "absolute_edv_error_ml": abs(pred_edv - gt_edv),
        "absolute_esv_error_ml": abs(pred_esv - gt_esv),
        "absolute_ef_error_percentage_points": (
            abs(pred_ef - gt_ef) if pred_ef is not None and gt_ef is not None else None
        ),
    }


def _clinical_metrics(
    restored: RestoredSubjectRun, semantic_labels: dict[int, np.ndarray]
) -> dict[str, Any]:
    es_index = restored.protocol.es_normalized_index
    predicted_ed = semantic_labels[0]
    predicted_es = semantic_labels[es_index]
    spacing = tuple(float(value) for value in restored.subject.metadata.processed_spacing)
    voxel_volume_mm3 = float(abs(np.linalg.det(restored.subject.processed_affine[:3, :3])))
    hidden_es_structures = {
        name: {
            "label": label,
            "dice": dice_score(predicted_es, restored.subject.es_mask, label),
            "hd95_mm": hd95_mm(predicted_es, restored.subject.es_mask, label, spacing),
        }
        for label, name in ACDC_STRUCTURES.items()
    }
    ed_structures = {
        name: {
            "label": label,
            "dice": dice_score(predicted_ed, restored.subject.ed_mask, label),
            "hd95_mm": hd95_mm(predicted_ed, restored.subject.ed_mask, label, spacing),
        }
        for label, name in ACDC_STRUCTURES.items()
    }
    common = {
        "predicted_ed": predicted_ed,
        "predicted_es": predicted_es,
        "target_ed": restored.subject.ed_mask,
        "target_es": restored.subject.es_mask,
        "voxel_volume_mm3": voxel_volume_mm3,
    }
    return {
        "status": "complete",
        "subject_id": restored.subject.metadata.subject_id,
        "evaluation_phase": "hidden_es",
        "es_normalized_index": es_index,
        "es_original_index": restored.subject.temporal_map.to_original(es_index),
        "es_was_observed": es_index in restored.protocol.observed_normalized_indices,
        "semantic_method": (
            "fixed ED Gaussian labels transported only by learned deformation; no segmentation "
            "network and no ES-mask optimization"
        ),
        "spacing_mm": list(spacing),
        "voxel_volume_mm3": voxel_volume_mm3,
        "voxel_volume_ml": voxel_volume_mm3 / 1000.0,
        "ed_segmentation": ed_structures,
        "hidden_es_segmentation": hidden_es_structures,
        "lv": _clinical_function(label=3, **common),
        "rv": _clinical_function(label=1, **common),
        "units": {"volume": "mL", "ef": "percent", "ef_error": "percentage_points"},
    }


def _ed_diagnostic_metrics(
    restored: RestoredSubjectRun,
    prediction: np.ndarray,
    density: np.ndarray,
    coverage: np.ndarray,
) -> dict[str, Any]:
    roi = restored.subject.ed_mask > 0
    threshold = float(
        restored.config.get("semantic_render", {}).get("background_coverage_threshold", 0.5)
    )
    density_roi = density[roi]
    absolute_error = np.abs(prediction - restored.subject.volume[..., 0])
    return {
        "low_coverage_threshold": threshold,
        "percent_cardiac_roi_low_coverage": float(100 * np.mean(coverage[roi] < threshold)),
        "density_within_cardiac_roi": {
            "minimum": float(np.min(density_roi)),
            "p05": float(np.percentile(density_roi, 5)),
            "p25": float(np.percentile(density_roi, 25)),
            "median": float(np.median(density_roi)),
            "mean": float(np.mean(density_roi)),
            "p75": float(np.percentile(density_roi, 75)),
            "p95": float(np.percentile(density_roi, 95)),
            "maximum": float(np.max(density_roi)),
        },
        "mae_by_ed_structure": {
            name: float(np.mean(absolute_error[restored.subject.ed_mask == label]))
            for label, name in ACDC_STRUCTURES.items()
        },
    }


def _efficiency_metrics(
    restored: RestoredSubjectRun, evaluation_wall_seconds: float
) -> dict[str, Any]:
    training_path = restored.run_directory / "training_summary.json"
    training = (
        json.loads(training_path.read_text(encoding="utf-8")) if training_path.is_file() else {}
    )
    parameter_count = sum(
        parameter.numel()
        for parameter in restored.deformation.parameters()
        if parameter.requires_grad
    )
    return {
        "status": "complete",
        "training_wall_time_seconds": training.get("wall_clock_seconds"),
        "evaluation_wall_time_seconds": evaluation_wall_seconds,
        "peak_training_vram_bytes": training.get("peak_gpu_memory_bytes"),
        "peak_evaluation_vram_bytes": (
            int(torch.cuda.max_memory_allocated(restored.device))
            if restored.device.type == "cuda"
            else None
        ),
        "gaussian_count": int(restored.deformation.canonical.mu.shape[0]),
        "control_node_count": int(restored.deformation.control_nodes.shape[0]),
        "trainable_parameter_count": int(parameter_count),
        "rasterizer_backend": restored.backend.identifier,
        "scale_mode": restored.deformation.scale_mode,
        "translation_mode": restored.deformation.translation_mode,
        "training_values_source": (
            str(training_path) if training else "unavailable_in_existing_run_metadata"
        ),
    }


def _report_markdown(
    results: dict[str, Any],
    clinical: dict[str, Any],
    deformation: dict[str, Any],
    efficiency: dict[str, Any],
    visualization_paths: list[str],
) -> str:
    rows = []
    for label, key in (
        ("All", "all"),
        ("Observed", "observed"),
        ("Held out", "held_out"),
        ("ED", "ed"),
        ("Hidden ES", "hidden_es"),
    ):
        values = results[key]
        rows.append(
            f"| {label} | {values['count']} | {values['mae']:.6g} | {values['rmse']:.6g} | "
            f"{values['psnr']:.6g} | {values['ssim']:.6g} | {values['nmse']:.6g} | "
            f"{values['reconstruction']:.6g} |"
        )
    visual_lines = "\n".join(f"- `{path}`" for path in visualization_paths) or "- Not requested"
    temporal_error = results["temporal"]["all"]["mean_temporal_gradient_error"]
    hidden_es = clinical["hidden_es_segmentation"]
    hidden_es_dice = (
        f"{hidden_es['rv']['dice']:.6g} / {hidden_es['myo']['dice']:.6g} / "
        f"{hidden_es['lv']['dice']:.6g}"
    )
    motion_summary = results["motion_identifiability_hidden_es"]
    motion_volume_factor = motion_summary["mean_gaussian_scale_volume_factor"]
    return f"""# SparseCardioGS Subject Evaluation

**Subject:** patient{results["subject_id"]} ({results.get("diagnosis")})

**Scope:** single-subject development experiment

**Paper eligible:** false

**Backend:** `{results["rasterizer_backend"]}`

**Dynamic scale mode:** `{results["scale_mode"]}`

**Translation mode:** `{results["translation_mode"]}`

This report evaluates an existing checkpoint without optimization. Held-out targets and the
official ES mask were accessed only after checkpoint restoration. It makes no cohort-level or
clinical-superiority claim, and phase 0 is retained in every applicable aggregate.

## Reconstruction

| Partition | Count | MAE | RMSE | PSNR | SSIM | NMSE | Legacy reconstruction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

Named metrics above use the configured cardiac ROI. `results.json` also contains separate
`full_volume` blocks. PSNR uses the fixed normalized MRI range `[0,1]`.

## Temporal, anatomy, and function

- Mean periodic temporal-gradient error: {temporal_error:.6g}
- Hidden-ES RV/MYO/LV Dice: {hidden_es_dice}
- Hidden-ES Gaussian translation p95: {motion_summary["translation_p95_mm"]:.6g} mm
- Hidden-ES mean Gaussian scale-volume factor: {motion_volume_factor:.6g}
- LV absolute EF error: {clinical["lv"]["absolute_ef_error_percentage_points"]} percentage points
- RV absolute EF error: {clinical["rv"]["absolute_ef_error_percentage_points"]} percentage points
- Non-positive Jacobians: {deformation["percent_det_j_le_zero"]:.6g}% of sampled cardiac ROI
- Evaluation wall time: {efficiency["evaluation_wall_time_seconds"]:.6g} seconds

## Diagnostic exports

{visual_lines}

ED and cycle-boundary outputs are diagnostic only. Poor phases are never excluded.
"""


def evaluate_subject_run(
    run_directory: str | Path,
    *,
    backend_name: str,
    project_root: str | Path,
    checkpoint: str | Path | None = None,
    device_override: str | None = None,
    output_directory: str | Path | None = None,
    export_visualizations: bool = True,
) -> dict[str, Any]:
    """Restore an existing checkpoint and evaluate every phase without optimization."""

    started = time.perf_counter()
    restored = restore_subject_run(
        run_directory,
        backend_name=backend_name,
        project_root=project_root,
        checkpoint=checkpoint,
        device_override=device_override,
    )
    if restored.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(restored.device)
    output = Path(output_directory) if output_directory else restored.run_directory / "evaluation"
    output.mkdir(parents=True, exist_ok=False)
    visualization_directory = output / "visualizations"
    observed_dataset = ObservedPhaseDataset(restored.subject.volume, restored.protocol)
    evaluation_dataset = EvaluationPhaseDataset(restored.subject.volume, restored.protocol)
    observed_indices = set(restored.protocol.observed_normalized_indices)
    es_index = restored.protocol.es_normalized_index
    if es_index in observed_indices:
        raise RuntimeError("Scientific hidden-ES evaluation requires ES to remain held out")
    reconstruction_config = restored.config["loss"]["reconstruction"]
    roi_mask = torch.from_numpy((restored.subject.ed_mask > 0).astype("float32")).to(
        restored.device
    )
    selected_indices = selected_phase_indices(
        restored.subject.metadata.frame_count,
        es_index,
        restored.protocol.observed_normalized_indices,
        restored.protocol.held_out_normalized_indices,
    )
    semantic_indices = set(selected_indices) | {0, es_index}
    semantic_config = restored.config.get("semantic_render", {})
    semantic_renderer = SemanticVolumeRenderer(
        restored.backend.module,
        output_shape=tuple(int(value) for value in restored.config["render"]["output_shape"]),
        epsilon=float(semantic_config.get("epsilon", restored.config["render"]["epsilon"])),
        beta=float(semantic_config.get("beta", restored.config["render"]["beta"])),
        background_coverage_threshold=float(
            semantic_config.get("background_coverage_threshold", 0.5)
        ),
    ).to(restored.device)
    phase_records: list[dict[str, Any]] = []
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    semantic_labels: dict[int, np.ndarray] = {}
    ed_intermediates: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for normalized_index in range(restored.subject.metadata.frame_count):
            time_value = torch.tensor(
                normalized_index / restored.subject.metadata.frame_count,
                device=restored.device,
                dtype=restored.deformation.control_nodes.dtype,
            )
            dynamic = restored.deformation(time_value)
            rendered = restored.renderer(
                dynamic.mu,
                dynamic.scale,
                dynamic.quaternion,
                dynamic.intensity,
                affine=restored.render_affine,
            )
            target_cpu, access_scope = _phase_target(
                normalized_index, observed_dataset, evaluation_dataset
            )
            target = target_cpu.to(restored.device)
            roi_metrics = image_reconstruction_metrics(
                rendered.volume,
                target,
                roi_mask=roi_mask,
                ssim_window_size=int(reconstruction_config["ssim_window_size"]),
            )
            full_metrics = image_reconstruction_metrics(
                rendered.volume,
                target,
                roi_mask=None,
                ssim_window_size=int(reconstruction_config["ssim_window_size"]),
            )
            phase_records.append(
                {
                    "normalized_phase_index": normalized_index,
                    "original_phase_index": restored.subject.temporal_map.to_original(
                        normalized_index
                    ),
                    "partition": "observed" if normalized_index in observed_indices else "held_out",
                    "evaluation_access_scope": access_scope,
                    "is_ed": normalized_index == 0,
                    "is_es": normalized_index == es_index,
                    **roi_metrics,
                    **{f"full_{key}": value for key, value in full_metrics.items()},
                }
            )
            predictions.append(rendered.volume.detach().cpu().numpy().copy())
            targets.append(target_cpu.numpy().copy())
            if normalized_index in semantic_indices:
                semantics = semantic_renderer(
                    dynamic.mu,
                    dynamic.scale,
                    dynamic.quaternion,
                    dynamic.semantic_label,
                    affine=restored.render_affine,
                )
                semantic_labels[normalized_index] = semantics.hard_labels.cpu().numpy().copy()
            if normalized_index == 0:
                ed_intermediates = {
                    "density": rendered.density.cpu().numpy().copy(),
                    "coverage": rendered.coverage.cpu().numpy().copy(),
                    "mean": rendered.mean.cpu().numpy().copy(),
                }
    prediction_cine = np.stack(predictions, axis=0)
    target_cine = np.stack(targets, axis=0)
    intervals: list[dict[str, Any]] = []
    for phase, record in enumerate(phase_records):
        following = (phase + 1) % len(phase_records)
        interval_partition = temporal_interval_partition(
            phase, following, observed_indices, len(phase_records)
        )
        roi_temporal = temporal_gradient_error(
            torch.from_numpy(prediction_cine[phase]),
            torch.from_numpy(prediction_cine[following]),
            torch.from_numpy(target_cine[phase]),
            torch.from_numpy(target_cine[following]),
            roi_mask=roi_mask.cpu(),
        )
        full_temporal = temporal_gradient_error(
            torch.from_numpy(prediction_cine[phase]),
            torch.from_numpy(prediction_cine[following]),
            torch.from_numpy(target_cine[phase]),
            torch.from_numpy(target_cine[following]),
            roi_mask=None,
        )
        is_boundary = phase == len(phase_records) - 1
        record.update(
            {
                "temporal_next_phase_index": following,
                "temporal_interval_partition": interval_partition,
                "is_cycle_boundary_interval": is_boundary,
                "temporal_gradient_error_to_next": roi_temporal,
                "full_temporal_gradient_error_to_next": full_temporal,
            }
        )
        intervals.append(
            {
                "current_phase": phase,
                "next_phase": following,
                "partition": interval_partition,
                "is_cycle_boundary": is_boundary,
                "temporal_gradient_error": roi_temporal,
                "full_temporal_gradient_error": full_temporal,
            }
        )
    phase_path = output / "phase_metrics.csv"
    with phase_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(phase_records[0]))
        writer.writeheader()
        writer.writerows(phase_records)
    observed_records = [record for record in phase_records if record["partition"] == "observed"]
    held_out_records = [record for record in phase_records if record["partition"] == "held_out"]
    results = {
        "status": "complete",
        "subject_id": restored.subject.metadata.subject_id,
        "diagnosis": restored.subject.metadata.diagnosis,
        "experiment_scope": "single_subject_development_experiment",
        "paper_eligible": False,
        "rasterizer_backend": restored.backend.identifier,
        "scale_mode": restored.deformation.scale_mode,
        "translation_mode": restored.deformation.translation_mode,
        "result_classification": restored.config["runtime"].get("result_classification"),
        "checkpoint": str(restored.checkpoint),
        "total_phases": restored.subject.metadata.frame_count,
        "observed_phases": len(observed_records),
        "held_out_phases": len(held_out_records),
        "observed_indices": list(restored.protocol.observed_normalized_indices),
        "held_out_indices": list(restored.protocol.held_out_normalized_indices),
        "es_observed": False,
        "metrics_available": list(ROI_METRIC_NAMES),
        "metric_scope": {
            "primary_columns": "configured cardiac ROI defined by processed ED foreground mask",
            "full_volume": "reported with full_ prefixes and nested full_volume summaries",
            "psnr_data_range": 1.0,
            "nmse_definition": "sum squared error divided by target squared energy",
            "compatibility": "reconstruction, l1, and ssim preserve previous definitions",
        },
        "observed": _group_metrics(observed_records),
        "held_out": _group_metrics(held_out_records),
        "all": _group_metrics(phase_records),
        "ed": _group_metrics([phase_records[0]]),
        "hidden_es": _group_metrics([phase_records[es_index]]),
        "temporal": _temporal_summary(intervals),
        "phase_metrics": str(phase_path),
    }
    clinical = _clinical_metrics(restored, semantic_labels)
    deformation = evaluate_deformation_quality(
        restored.deformation,
        total_frames=restored.subject.metadata.frame_count,
        output_shape=tuple(int(value) for value in restored.config["render"]["output_shape"]),
        processed_affine=restored.subject.processed_affine,
        cardiac_roi=restored.subject.ed_mask > 0,
        myocardium_mask=restored.subject.ed_mask == 2,
    )
    motion_identifiability = evaluate_gaussian_motion_identifiability(
        restored.deformation,
        total_frames=restored.subject.metadata.frame_count,
        es_index=es_index,
    )
    deformation["gaussian_motion_identifiability"] = motion_identifiability
    results["motion_identifiability_hidden_es"] = motion_identifiability["hidden_es"][
        "compact_summary"
    ]
    results["ed_diagnostics"] = _ed_diagnostic_metrics(
        restored, prediction_cine[0], ed_intermediates["density"], ed_intermediates["coverage"]
    )
    visualization_paths: list[str] = []
    if export_visualizations:
        visualization_paths.extend(
            export_phase_visualizations(
                visualization_directory,
                prediction_cine,
                target_cine,
                semantic_labels,
                selected_indices,
                {index: phase_records[index]["partition"] for index in range(len(phase_records))},
                es_index=es_index,
            )
        )
        visualization_paths.append(
            export_cycle_boundary_visualization(
                visualization_directory, prediction_cine, target_cine
            )
        )
        visualization_paths.append(
            export_ed_diagnostics(
                visualization_directory,
                target=target_cine[0],
                prediction=prediction_cine[0],
                density=ed_intermediates["density"],
                rendered_mean=ed_intermediates["mean"],
            )
        )
    evaluation_wall_seconds = time.perf_counter() - started
    results["wall_clock_seconds"] = evaluation_wall_seconds
    results["visualizations"] = visualization_paths
    efficiency = _efficiency_metrics(restored, evaluation_wall_seconds)
    _write_json_exclusive(output / "results.json", results)
    _write_json_exclusive(output / "clinical_metrics.json", clinical)
    _write_json_exclusive(output / "deformation_metrics.json", deformation)
    _write_json_exclusive(output / "efficiency.json", efficiency)
    report = _report_markdown(results, clinical, deformation, efficiency, visualization_paths)
    (output / "report.md").write_text(report, encoding="utf-8")
    return {
        "evaluation_directory": str(output),
        **_json_ready(results),
        "clinical_metrics": str(output / "clinical_metrics.json"),
        "deformation_metrics": str(output / "deformation_metrics.json"),
        "efficiency_metrics": str(output / "efficiency.json"),
        "report": str(output / "report.md"),
    }


def _completed_result(path: str | Path) -> tuple[Path, dict[str, Any]] | None:
    candidate = Path(path)
    result_path = (
        candidate if candidate.name == "results.json" else candidate / "evaluation" / "results.json"
    )
    if not result_path.is_file():
        return None
    result = json.loads(result_path.read_text(encoding="utf-8"))
    phase_path = result_path.parent / "phase_metrics.csv"
    if result.get("status") != "complete" or not phase_path.is_file():
        return None
    return result_path, result


def aggregate_completed_evaluations(
    run_directories: list[str | Path], output_directory: str | Path
) -> dict[str, Any]:
    """Aggregate completed evaluation artifacts without touching models or checkpoints."""

    completed: list[tuple[Path, dict[str, Any]]] = []
    ignored: list[str] = []
    for path in run_directories:
        item = _completed_result(path)
        if item is None:
            ignored.append(str(path))
        else:
            completed.append(item)
    if not completed:
        raise ValueError("No completed subject evaluations were provided")
    subject_ids = [result["subject_id"] for _, result in completed]
    if len(subject_ids) != len(set(subject_ids)):
        raise ValueError("Duplicate subject evaluations are not allowed")
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    subject_rows = []
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result_path, result in completed:
        for partition in ("observed", "held_out"):
            metrics = result[partition]
            available = [name for name in ROI_METRIC_NAMES if name in metrics]
            row = {
                "subject_id": result["subject_id"],
                "diagnosis": result.get("diagnosis"),
                "partition": partition,
                "count": metrics["count"],
                **{name: metrics[name] for name in available},
                "results_file": str(result_path),
            }
            subject_rows.append(row)
            grouped[partition].append(row)
    fieldnames = list(dict.fromkeys(key for row in subject_rows for key in row))
    csv_path = output / "cohort_metrics.csv"
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(subject_rows)
    aggregates = {}
    for partition, rows in grouped.items():
        common = [name for name in ROI_METRIC_NAMES if all(name in row for row in rows)]
        aggregates[partition] = {
            "subjects": len(rows),
            **{name: fmean(float(row[name]) for row in rows) for name in common},
        }
    summary = {
        "status": "complete",
        "completed_subjects": len(completed),
        "subject_ids": sorted(subject_ids),
        "ignored_incomplete_inputs": ignored,
        "aggregation": "unweighted mean of completed subject-level metrics",
        "observed": aggregates["observed"],
        "held_out": aggregates["held_out"],
        "cohort_metrics_csv": str(csv_path),
    }
    _write_json_exclusive(output / "cohort_summary.json", summary)
    return {"output_directory": str(output), **_json_ready(summary)}
