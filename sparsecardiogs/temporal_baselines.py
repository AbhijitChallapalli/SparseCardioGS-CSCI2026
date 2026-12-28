"""Leakage-proof classical temporal baselines for the frozen diagnosis gate."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from sparsecardiogs.config import load_config
from sparsecardiogs.data.audit import dataset_from_mapping
from sparsecardiogs.evaluation_metrics import (
    ACDC_STRUCTURES,
    dice_score,
    ejection_fraction,
    hd95_mm,
    image_reconstruction_metrics,
    structure_volume_ml,
    temporal_gradient_error,
)
from sparsecardiogs.workflows import normalize_subject_id, protocol_from_config

BASELINE_NAMES = ("nearest_static_observed", "linear_periodic", "periodic_cubic")


def interpolate_observed_cine(
    observed_frames: Mapping[int, np.ndarray], total_frames: int, method: str
) -> np.ndarray:
    """Construct a complete cine using observed frames only; targets are not accepted."""

    indices = tuple(sorted(observed_frames))
    if not indices or indices[0] != 0 or len(indices) not in {3, 4, 6}:
        raise ValueError("Publication baselines require K in {3,4,6} with observed ED")
    values = np.stack([np.asarray(observed_frames[index], dtype=np.float32) for index in indices])
    if len({value.shape for value in values}) != 1:
        raise ValueError("Observed frames must share one shape")
    query = np.arange(total_frames, dtype=np.float64)
    extended_x = np.asarray((*indices, total_frames), dtype=np.float64)
    extended_y = np.concatenate((values, values[:1]), axis=0)
    if method == "nearest_static_observed":
        cyclic_distance = np.stack(
            [np.minimum(abs(query - index), total_frames - abs(query - index)) for index in indices]
        )
        return values[np.argmin(cyclic_distance, axis=0)]
    if method == "linear_periodic":
        output = np.empty((total_frames, *values.shape[1:]), dtype=np.float32)
        for phase in range(total_frames):
            right_position = int(np.searchsorted(extended_x, phase, side="right"))
            left = right_position - 1
            right = right_position
            fraction = (phase - extended_x[left]) / (extended_x[right] - extended_x[left])
            output[phase] = (1 - fraction) * extended_y[left] + fraction * extended_y[right]
        return output
    if method == "periodic_cubic":
        return CubicSpline(extended_x, extended_y, axis=0, bc_type="periodic")(query).astype(
            np.float32
        )
    raise ValueError(f"Unsupported temporal baseline: {method}")


def static_ed_semantic_metrics(subject: Any) -> dict[str, Any]:
    """Evaluate the only authorized semantic baseline: unchanged ED labels at ES."""

    prediction = np.asarray(subject.ed_mask)
    target = np.asarray(subject.es_mask)
    spacing = tuple(float(value) for value in subject.metadata.processed_spacing)
    voxel_volume = float(abs(np.linalg.det(subject.processed_affine[:3, :3])))
    structures = {
        name: {
            "dice": dice_score(prediction, target, label),
            "hd95_mm": hd95_mm(prediction, target, label, spacing),
        }
        for label, name in ACDC_STRUCTURES.items()
    }
    function = {}
    for label, name in ((3, "lv"), (1, "rv")):
        edv = structure_volume_ml(subject.ed_mask, label, voxel_volume)
        gt_esv = structure_volume_ml(subject.es_mask, label, voxel_volume)
        predicted_ef = ejection_fraction(edv, edv)
        ground_truth_ef = ejection_fraction(edv, gt_esv)
        function[name] = {
            "predicted_ef_percent": predicted_ef,
            "ground_truth_ef_percent": ground_truth_ef,
            "absolute_ef_error_percentage_points": abs(predicted_ef - ground_truth_ef),
        }
    return {
        "method": "static_ed_semantic_transport",
        "source_semantics": "ed_mask_only",
        "hidden_es_segmentation": structures,
        "ventricular_function": function,
    }


def _aggregate(rows: list[dict[str, Any]], temporal_errors: Mapping[int, float]) -> dict[str, Any]:
    names = ("mae", "mse", "rmse", "psnr", "ssim", "nmse")
    return {
        "count": len(rows),
        **{name: fmean(float(row[name]) for row in rows) for name in names},
        "temporal_gradient_error": fmean(temporal_errors[int(row["phase"])] for row in rows),
    }


def evaluate_temporal_baselines(
    config_path: str | Path, *, subject_id: str, output_directory: str | Path
) -> dict[str, Any]:
    config = load_config(config_path)
    if config.get("governance", {}).get("automatic_hyperparameter_selection") is not False:
        raise PermissionError("Gate baselines cannot select hyperparameters")
    subject_id = normalize_subject_id(subject_id)
    dataset = dataset_from_mapping(config)
    subject = dataset.load_subject(subject_id)
    protocol = protocol_from_config(config, subject)
    if protocol.es_normalized_index in protocol.observed_normalized_indices:
        raise RuntimeError("Hidden ES is exposed to baseline fitting")
    observed = {
        index: np.array(subject.volume[..., index], dtype=np.float32, copy=True)
        for index in protocol.observed_normalized_indices
    }
    roi = torch.from_numpy(np.asarray(subject.ed_mask > 0))
    all_rows: list[dict[str, Any]] = []
    summaries = {}
    predictions = {
        name: interpolate_observed_cine(observed, protocol.total_frames, name)
        for name in BASELINE_NAMES
    }
    observed_set = set(protocol.observed_normalized_indices)
    for name, prediction in predictions.items():
        rows = []
        for phase in range(protocol.total_frames):
            metrics = image_reconstruction_metrics(
                torch.from_numpy(prediction[phase]),
                torch.from_numpy(np.asarray(subject.volume[..., phase], dtype=np.float32)),
                roi_mask=roi,
                ssim_window_size=int(config["loss"]["reconstruction"]["ssim_window_size"]),
            )
            row = {
                "baseline": name,
                "phase": phase,
                "partition": "observed" if phase in observed_set else "held_out",
                **metrics,
            }
            rows.append(row)
            all_rows.append(row)
        temporal = {
            phase: temporal_gradient_error(
                torch.from_numpy(prediction[phase]),
                torch.from_numpy(prediction[(phase + 1) % protocol.total_frames]),
                torch.from_numpy(np.asarray(subject.volume[..., phase], dtype=np.float32)),
                torch.from_numpy(
                    np.asarray(
                        subject.volume[..., (phase + 1) % protocol.total_frames],
                        dtype=np.float32,
                    )
                ),
                roi_mask=roi,
            )
            for phase in range(protocol.total_frames)
        }
        partitioned = {
            "all": rows,
            "observed": [row for row in rows if row["partition"] == "observed"],
            "held_out": [row for row in rows if row["partition"] == "held_out"],
            "hidden_es": [row for row in rows if row["phase"] == protocol.es_normalized_index],
        }
        summaries[name] = {
            key: _aggregate(value, temporal)
            for key, value in partitioned.items()
        }
        summaries[name]["semantic_metrics"] = None
        summaries[name]["semantic_status"] = "not_defined_for_image_interpolation"
    result = {
        "schema_version": 1,
        "status": "complete",
        "subject_id": subject_id,
        "total_frames": protocol.total_frames,
        "observed_indices": list(protocol.observed_normalized_indices),
        "held_out_indices": list(protocol.held_out_normalized_indices),
        "hidden_es_index": protocol.es_normalized_index,
        "fitting_access_scope": "observed_frames_only",
        "held_out_targets_used_for_fitting": False,
        "baselines": summaries,
        "static_semantic_baseline": static_ed_semantic_metrics(subject),
    }
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    (output / "baseline_results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    with (output / "phase_metrics.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    (output / "report.md").write_text(
        "# Classical temporal baselines\n\n"
        "All interpolation fits used only the configured observed phases. Linear and cubic image "
        "baselines have no semantic output. Clinical comparison uses unchanged ED labels only.\n",
        encoding="utf-8",
    )
    return {"output_directory": str(output), **result}
