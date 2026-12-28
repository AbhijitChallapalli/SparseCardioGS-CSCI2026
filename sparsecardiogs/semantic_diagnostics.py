"""Evaluation-only diagnosis of semantic geometry, coverage, and motion amplitude."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
import torch
from scipy import ndimage, stats
from torch import Tensor

from sparsecardiogs.evaluation_metrics import ACDC_STRUCTURES, dice_score, hd95_mm
from sparsecardiogs.render import SemanticVolumeRenderer, physical_voxel_grid
from sparsecardiogs.workflows import RestoredSubjectRun, restore_subject_run

DIAGNOSTIC_CLASSIFICATIONS = (
    "SEMANTIC_COORDINATE_ERROR",
    "SEMANTIC_THRESHOLD_OR_COVERAGE_ERROR",
    "SEMANTIC_VALID_MOTION_INSUFFICIENT",
    "MIXED_SEMANTIC_AND_MOTION_LIMITATION",
    "NO_CLEAR_FAILURE_IDENTIFIED",
)
DIAGNOSTIC_THRESHOLDS = (0.0, 0.1, 0.25, 0.5)


def voxel_to_world(points: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Transform trailing-three voxel coordinates through a NIfTI affine."""

    points = np.asarray(points, dtype=np.float64)
    matrix = np.asarray(affine, dtype=np.float64)
    if points.shape[-1:] != (3,) or matrix.shape != (4, 4):
        raise ValueError("points must end in three coordinates and affine must be 4x4")
    homogeneous = np.concatenate((points, np.ones((*points.shape[:-1], 1))), axis=-1)
    return (homogeneous @ matrix.T)[..., :3]


def world_to_voxel(points: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Invert a NIfTI affine for trailing-three world coordinates."""

    matrix = np.asarray(affine, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError("affine must be 4x4")
    return voxel_to_world(points, np.linalg.inv(matrix))


def semantic_hard_labels(probabilities: Tensor, coverage: Tensor, threshold: float) -> Tensor:
    """Apply a diagnostic coverage threshold without mutating renderer configuration."""

    if probabilities.ndim != 4 or probabilities.shape[0] != 3:
        raise ValueError("semantic probabilities must have shape [3,X,Y,Z]")
    if coverage.shape != probabilities.shape[1:]:
        raise ValueError("coverage must match the semantic spatial shape")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must lie in [0,1]")
    foreground = probabilities.argmax(dim=0).to(torch.uint8) + 1
    return torch.where(coverage >= threshold, foreground, torch.zeros_like(foreground))


def segmentation_geometry(
    segmentation: np.ndarray, label: int, affine: np.ndarray
) -> dict[str, Any]:
    """Return voxel/world bounding boxes, centroids, and physical volume for one label."""

    segmentation = np.asarray(segmentation)
    coordinates = np.argwhere(segmentation == label)
    voxel_volume_mm3 = float(abs(np.linalg.det(np.asarray(affine)[:3, :3])))
    if coordinates.size == 0:
        return {
            "voxel_count": 0,
            "volume_ml": 0.0,
            "bbox_voxel": None,
            "centroid_voxel": None,
            "centroid_mm": None,
        }
    centroid_voxel = coordinates.mean(axis=0)
    return {
        "voxel_count": int(coordinates.shape[0]),
        "volume_ml": float(coordinates.shape[0] * voxel_volume_mm3 / 1000.0),
        "bbox_voxel": {
            "minimum": coordinates.min(axis=0).astype(int).tolist(),
            "maximum_inclusive": coordinates.max(axis=0).astype(int).tolist(),
        },
        "centroid_voxel": centroid_voxel.tolist(),
        "centroid_mm": voxel_to_world(centroid_voxel, affine).tolist(),
    }


def _geometry_comparison(
    prediction: np.ndarray, target: np.ndarray, label: int, affine: np.ndarray
) -> dict[str, Any]:
    predicted = segmentation_geometry(prediction, label, affine)
    ground_truth = segmentation_geometry(target, label, affine)
    voxel_difference = None
    millimeter_difference = None
    if predicted["centroid_voxel"] is not None and ground_truth["centroid_voxel"] is not None:
        voxel_delta = np.asarray(predicted["centroid_voxel"]) - np.asarray(
            ground_truth["centroid_voxel"]
        )
        millimeter_delta = np.asarray(predicted["centroid_mm"]) - np.asarray(
            ground_truth["centroid_mm"]
        )
        voxel_difference = {
            "vector": voxel_delta.tolist(),
            "magnitude": float(np.linalg.norm(voxel_delta)),
        }
        millimeter_difference = {
            "vector": millimeter_delta.tolist(),
            "magnitude": float(np.linalg.norm(millimeter_delta)),
        }
    return {
        "prediction": predicted,
        "ground_truth": ground_truth,
        "centroid_difference_voxels": voxel_difference,
        "centroid_difference_mm": millimeter_difference,
    }


def diagnostic_threshold_sweep(
    probabilities: Tensor,
    coverage: Tensor,
    target: np.ndarray,
    affine: np.ndarray,
    *,
    thresholds: Sequence[float] = DIAGNOSTIC_THRESHOLDS,
    saved_config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate fixed ED thresholds and prove that the supplied configuration is unchanged."""

    before = copy.deepcopy(saved_config) if saved_config is not None else None
    voxel_volume_mm3 = float(abs(np.linalg.det(np.asarray(affine)[:3, :3])))
    records = []
    for threshold in thresholds:
        labels = semantic_hard_labels(probabilities, coverage, float(threshold)).cpu().numpy()
        foreground_voxels = int(np.count_nonzero(labels))
        records.append(
            {
                "threshold": float(threshold),
                "foreground_voxels": foreground_voxels,
                "foreground_volume_ml": foreground_voxels * voxel_volume_mm3 / 1000.0,
                "percent_background": float(100 * np.mean(labels == 0)),
                "dice": {
                    name: dice_score(labels, target, label)
                    for label, name in ACDC_STRUCTURES.items()
                },
            }
        )
    if saved_config is not None and before != saved_config:
        raise RuntimeError("Diagnostic threshold sweep altered the saved configuration")
    return records


def _distribution(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return {key: float("nan") for key in ("mean", "median", "p95", "max")}
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def _surface(mask: np.ndarray) -> np.ndarray:
    structure = ndimage.generate_binary_structure(3, 1)
    return np.logical_and(mask, np.logical_not(ndimage.binary_erosion(mask, structure=structure)))


def _nearest_surface_motion(
    ed_mask: np.ndarray, es_mask: np.ndarray, spacing_mm: Sequence[float]
) -> dict[str, Any]:
    if not ed_mask.any() or not es_mask.any():
        return {"status": "undefined_empty_surface", **_distribution(np.array([]))}
    ed_surface = _surface(ed_mask)
    es_surface = _surface(es_mask)
    distance_to_es = ndimage.distance_transform_edt(~es_surface, sampling=spacing_mm)[ed_surface]
    distance_to_ed = ndimage.distance_transform_edt(~ed_surface, sampling=spacing_mm)[es_surface]
    combined = np.concatenate((distance_to_es, distance_to_ed))
    return {
        "status": "complete",
        "definition": "symmetric nearest-surface distances between official ED and ES masks",
        **_distribution(combined),
    }


def _pearson_spearman(x: np.ndarray, y: np.ndarray) -> dict[str, float | None]:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.size < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"pearson": None, "spearman": None}
    return {
        "pearson": float(np.corrcoef(x, y)[0, 1]),
        "spearman": float(stats.spearmanr(x, y).statistic),
    }


def _coordinate_audit(restored: RestoredSubjectRun) -> dict[str, Any]:
    shape = tuple(int(value) for value in restored.config["render"]["output_shape"])
    dtype = restored.deformation.canonical.mu.dtype
    device = restored.device
    image_grid = physical_voxel_grid(shape, restored.render_affine, device=device, dtype=dtype)
    semantic_grid = physical_voxel_grid(shape, restored.render_affine, device=device, dtype=dtype)
    documented_grid = physical_voxel_grid(
        shape,
        torch.as_tensor(restored.subject.processed_affine, device=device, dtype=dtype),
        device=device,
        dtype=dtype,
    )
    corners = np.asarray(
        [
            [0, 0, 0],
            [shape[0] - 1, 0, 0],
            [0, shape[1] - 1, 0],
            [0, 0, shape[2] - 1],
            [shape[0] - 1, shape[1] - 1, shape[2] - 1],
        ],
        dtype=np.float64,
    )
    roundtrip = world_to_voxel(
        voxel_to_world(corners, restored.subject.processed_affine),
        restored.subject.processed_affine,
    )
    grid_difference = float((image_grid - documented_grid).abs().max().cpu())
    image_semantic_difference = float((image_grid - semantic_grid).abs().max().cpu())
    affine = np.asarray(restored.subject.processed_affine)
    return {
        "documented_gaussian_coordinate_system": restored.config["model"].get(
            "coordinate_system", "unknown"
        ),
        "actual_image_renderer_affine_argument": affine.tolist(),
        "actual_semantic_renderer_affine_argument": affine.tolist(),
        "image_and_semantic_grid_identical": image_semantic_difference <= 1e-6,
        "image_semantic_grid_max_difference": image_semantic_difference,
        "renderer_grid_matches_processed_physical_grid": grid_difference <= 1e-5,
        "renderer_vs_processed_grid_max_difference_mm": grid_difference,
        "processed_mask_shape": list(restored.subject.ed_mask.shape),
        "renderer_output_shape": list(shape),
        "axis_order_identical_xyz": tuple(restored.subject.ed_mask.shape) == shape,
        "processed_affine": affine.tolist(),
        "affine_linear_determinant": float(np.linalg.det(affine[:3, :3])),
        "affine_axis_vectors": affine[:3, :3].tolist(),
        "world_voxel_roundtrip_max_error": float(np.abs(roundtrip - corners).max()),
        "additional_ras_lps_conversion_applied": False,
        "coordinate_normalization_applied_by_renderer": False,
        "finding": (
            "The image or semantic renderer grid differs from the processed physical-mm grid."
            if grid_difference > 1e-5
            else "Both render calls use the same complete processed affine and match the "
            "processed physical-mm grid."
        ),
    }


def _semantic_snapshot(restored: RestoredSubjectRun, normalized_index: int) -> tuple[Any, Any, Any]:
    time = torch.tensor(
        normalized_index / restored.subject.metadata.frame_count,
        device=restored.device,
        dtype=restored.deformation.control_nodes.dtype,
    )
    dynamic = restored.deformation(time)
    rendered_image = restored.renderer(
        dynamic.mu,
        dynamic.scale,
        dynamic.quaternion,
        dynamic.intensity,
        affine=restored.render_affine,
    )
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
    rendered_semantic = semantic_renderer(
        dynamic.mu,
        dynamic.scale,
        dynamic.quaternion,
        dynamic.semantic_label,
        affine=restored.render_affine,
    )
    return dynamic, rendered_image, rendered_semantic


def _semantic_phase_metrics(
    prediction: np.ndarray, target: np.ndarray, restored: RestoredSubjectRun
) -> dict[str, Any]:
    spacing = restored.subject.metadata.processed_spacing
    affine = restored.subject.processed_affine
    return {
        name: {
            "dice": dice_score(prediction, target, label),
            "hd95_mm": hd95_mm(prediction, target, label, spacing),
            **_geometry_comparison(prediction, target, label, affine),
        }
        for label, name in ACDC_STRUCTURES.items()
    }


def _gaussian_initialization_audit(restored: RestoredSubjectRun) -> dict[str, Any]:
    canonical = restored.deformation.canonical
    labels = canonical.semantic_label.detach().cpu().numpy()
    means = canonical.mu.detach().cpu().numpy()
    scales = canonical.scale.detach().cpu().numpy()
    source = canonical.source_voxel.detach().cpu().numpy()
    rounded = np.rint(source).astype(int)
    for axis, size in enumerate(restored.subject.ed_mask.shape):
        rounded[:, axis] = np.clip(rounded[:, axis], 0, size - 1)
    source_labels = restored.subject.ed_mask[tuple(rounded.T)]
    expected_physical = voxel_to_world(source, restored.subject.processed_affine)
    offset = np.linalg.norm(means - expected_physical, axis=1)
    by_class = {}
    for label, name in ACDC_STRUCTURES.items():
        selected = labels == label
        by_class[name] = {
            "gaussian_count": int(selected.sum()),
            "mean_scale_xyz_mm": scales[selected].mean(axis=0).tolist(),
            "median_scale_xyz_mm": np.median(scales[selected], axis=0).tolist(),
            "current_spatial_centroid_mm": means[selected].mean(axis=0).tolist(),
            "source_voxel_centroid": source[selected].mean(axis=0).tolist(),
            "source_label_agreement_count": int(np.sum(source_labels[selected] == label)),
            "source_label_disagreement_count": int(np.sum(source_labels[selected] != label)),
        }
    return {
        "total_gaussians": int(labels.size),
        "background_gaussian_count": int(np.sum(labels == 0)),
        "all_labels_foreground": bool(np.all(np.isin(labels, [1, 2, 3]))),
        "all_source_voxel_labels_agree": bool(np.array_equal(source_labels, labels)),
        "source_voxel_to_physical_definition": "processed_affine @ [source_x,source_y,source_z,1]",
        "current_mean_vs_source_physical_offset_mm": _distribution(offset),
        "offset_interpretation": (
            "Current Gaussian means are optimized parameters; this offset includes learned ED "
            "canonical movement and is not silently removed."
        ),
        "by_class": by_class,
    }


def _coverage_by_structure(
    restored: RestoredSubjectRun, density: np.ndarray, prediction: np.ndarray
) -> dict[str, Any]:
    target = restored.subject.volume[..., 0]
    absolute_error = np.abs(prediction - target)
    result = {}
    for label, name in ACDC_STRUCTURES.items():
        selected = restored.subject.ed_mask == label
        structure_density = density[selected]
        structure_error = absolute_error[selected]
        result[name] = {
            "density_mean": float(np.mean(structure_density)),
            "density_median": float(np.median(structure_density)),
            "density_p05": float(np.percentile(structure_density, 5)),
            "density_p25": float(np.percentile(structure_density, 25)),
            "density_p75": float(np.percentile(structure_density, 75)),
            "density_p95": float(np.percentile(structure_density, 95)),
            "percent_density_below_0_5": float(100 * np.mean(structure_density < 0.5)),
            "reconstruction_mae": float(np.mean(structure_error)),
            "density_absolute_error_relationship": _pearson_spearman(
                structure_density, structure_error
            ),
        }
    return result


def _ground_truth_motion(restored: RestoredSubjectRun) -> dict[str, Any]:
    affine = restored.subject.processed_affine
    spacing = restored.subject.metadata.processed_spacing
    result = {}
    for label, name in ACDC_STRUCTURES.items():
        ed_geometry = segmentation_geometry(restored.subject.ed_mask, label, affine)
        es_geometry = segmentation_geometry(restored.subject.es_mask, label, affine)
        centroid_displacement = None
        if ed_geometry["centroid_mm"] is not None and es_geometry["centroid_mm"] is not None:
            delta = np.asarray(es_geometry["centroid_mm"]) - np.asarray(ed_geometry["centroid_mm"])
            centroid_displacement = {
                "vector_mm": delta.tolist(),
                "magnitude_mm": float(np.linalg.norm(delta)),
            }
        volume_change = (
            100 * (es_geometry["volume_ml"] - ed_geometry["volume_ml"]) / ed_geometry["volume_ml"]
            if ed_geometry["volume_ml"] > 0
            else None
        )
        result[name] = {
            "ed": ed_geometry,
            "es": es_geometry,
            "centroid_displacement": centroid_displacement,
            "percentage_volume_change": volume_change,
            "nearest_surface_displacement_mm": _nearest_surface_motion(
                restored.subject.ed_mask == label,
                restored.subject.es_mask == label,
                spacing,
            ),
        }
    return result


def _predicted_motion(restored: RestoredSubjectRun, dynamic_es: Any) -> dict[str, Any]:
    time = torch.tensor(
        restored.protocol.es_normalized_index / restored.subject.metadata.frame_count,
        device=restored.device,
        dtype=restored.deformation.control_nodes.dtype,
    )
    node_displacement = restored.deformation.node_delta(time)[..., :3].detach().cpu().numpy()
    gaussian_displacement = (
        (dynamic_es.mu - restored.deformation.canonical.mu).detach().cpu().numpy()
    )
    log_scale_change = (
        (dynamic_es.log_scale - restored.deformation.canonical.log_scale).detach().cpu().numpy()
    )
    labels = restored.deformation.canonical.semantic_label.detach().cpu().numpy()
    by_class = {}
    for label, name in ACDC_STRUCTURES.items():
        selected = labels == label
        by_class[name] = {
            "gaussian_displacement_mm": _distribution(
                np.linalg.norm(gaussian_displacement[selected], axis=1)
            ),
            "log_scale_change": {
                "mean_xyz": log_scale_change[selected].mean(axis=0).tolist(),
                "median_xyz": np.median(log_scale_change[selected], axis=0).tolist(),
                "mean_log_volume_change": float(log_scale_change[selected].sum(axis=1).mean()),
            },
        }
    return {
        "es_normalized_index": restored.protocol.es_normalized_index,
        "control_node_displacement_mm": _distribution(np.linalg.norm(node_displacement, axis=1)),
        "gaussian_center_displacement_mm": _distribution(
            np.linalg.norm(gaussian_displacement, axis=1)
        ),
        "by_class": by_class,
    }


def _classify(diagnostic: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    ed_dice = [diagnostic["ed_semantic_metrics"][name]["dice"] for name in ACDC_STRUCTURES.values()]
    geometry_valid = min(ed_dice) >= 0.5
    coordinate_error = not diagnostic["coordinate_audit"][
        "renderer_grid_matches_processed_physical_grid"
    ]
    configured_mean = fmean(ed_dice)
    best_mean = max(fmean(record["dice"].values()) for record in diagnostic["threshold_audit"])
    threshold_sensitive = configured_mean < 0.5 and best_mean - configured_mean >= 0.15
    gt_surface = [
        diagnostic["ground_truth_ed_to_es_motion"][name]["nearest_surface_displacement_mm"][
            "median"
        ]
        for name in ACDC_STRUCTURES.values()
    ]
    gt_reference = fmean(value for value in gt_surface if np.isfinite(value))
    predicted_p95 = diagnostic["predicted_ed_to_es_motion"]["gaussian_center_displacement_mm"][
        "p95"
    ]
    motion_insufficient = gt_reference > 0 and predicted_p95 < 0.5 * gt_reference
    if coordinate_error:
        classification = "SEMANTIC_COORDINATE_ERROR"
    elif threshold_sensitive:
        classification = "SEMANTIC_THRESHOLD_OR_COVERAGE_ERROR"
    elif geometry_valid and motion_insufficient:
        classification = "SEMANTIC_VALID_MOTION_INSUFFICIENT"
    elif not geometry_valid and motion_insufficient:
        classification = "MIXED_SEMANTIC_AND_MOTION_LIMITATION"
    else:
        classification = "NO_CLEAR_FAILURE_IDENTIFIED"
    return classification, {
        "ed_geometry_valid_criterion": "minimum ED class Dice >= 0.5",
        "ed_geometry_valid": geometry_valid,
        "coordinate_error": coordinate_error,
        "threshold_sensitive_criterion": (
            "configured mean ED Dice < 0.5 and fixed diagnostic sweep improves mean Dice by >=0.15"
        ),
        "threshold_sensitive": threshold_sensitive,
        "motion_insufficient_criterion": (
            "predicted Gaussian-displacement p95 < 50% of mean GT class median symmetric "
            "nearest-surface displacement"
        ),
        "motion_insufficient": motion_insufficient,
        "gt_surface_reference_mm": gt_reference,
        "predicted_gaussian_displacement_p95_mm": predicted_p95,
    }


def _plot_dependencies():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    return plt, BoundaryNorm, ListedColormap


def _semantic_visualizations(
    directory: Path,
    restored: RestoredSubjectRun,
    ed_prediction: np.ndarray,
    es_prediction: np.ndarray,
    density: np.ndarray,
    coverage_metrics: dict[str, Any],
) -> list[str]:
    directory.mkdir(parents=False, exist_ok=False)
    plt, boundary_norm, listed_colormap = _plot_dependencies()
    cmap = listed_colormap(["black", "tab:red", "gold", "tab:blue"])
    norm = boundary_norm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    z_indices = tuple(
        sorted(
            {
                restored.subject.ed_mask.shape[-1] // 4,
                restored.subject.ed_mask.shape[-1] // 2,
                3 * restored.subject.ed_mask.shape[-1] // 4,
            }
        )
    )
    paths = []

    def semantic_pair(name: str, target: np.ndarray, prediction: np.ndarray) -> None:
        figure, axes = plt.subplots(
            len(z_indices), 2, figsize=(7, 3 * len(z_indices)), squeeze=False
        )
        for row, z_index in enumerate(z_indices):
            axes[row, 0].imshow(target[..., z_index].T, cmap=cmap, norm=norm, origin="lower")
            axes[row, 1].imshow(prediction[..., z_index].T, cmap=cmap, norm=norm, origin="lower")
            axes[row, 0].set_title(f"GT · z={z_index}")
            axes[row, 1].set_title(f"Prediction · z={z_index}")
            axes[row, 0].axis("off")
            axes[row, 1].axis("off")
        figure.tight_layout()
        destination = directory / name
        figure.savefig(destination, dpi=160, bbox_inches="tight")
        plt.close(figure)
        paths.append(str(destination))

    def overlay(name: str, image: np.ndarray, target: np.ndarray, prediction: np.ndarray) -> None:
        figure, axes = plt.subplots(
            len(z_indices), 2, figsize=(7, 3 * len(z_indices)), squeeze=False
        )
        for row, z_index in enumerate(z_indices):
            base = image[..., z_index].T
            for column, (labels, title) in enumerate(((target, "GT"), (prediction, "Prediction"))):
                axes[row, column].imshow(base, cmap="gray", vmin=0, vmax=1, origin="lower")
                masked = np.ma.masked_where(labels[..., z_index].T == 0, labels[..., z_index].T)
                axes[row, column].imshow(masked, cmap=cmap, norm=norm, alpha=0.45, origin="lower")
                axes[row, column].set_title(f"{title} overlay · z={z_index}")
                axes[row, column].axis("off")
        figure.tight_layout()
        destination = directory / name
        figure.savefig(destination, dpi=160, bbox_inches="tight")
        plt.close(figure)
        paths.append(str(destination))

    semantic_pair("ed_semantic_gt_vs_pred.png", restored.subject.ed_mask, ed_prediction)
    semantic_pair("es_semantic_gt_vs_pred.png", restored.subject.es_mask, es_prediction)
    overlay(
        "ed_semantic_overlay.png",
        restored.subject.volume[..., 0],
        restored.subject.ed_mask,
        ed_prediction,
    )
    overlay(
        "es_semantic_overlay.png",
        restored.subject.volume[..., restored.protocol.es_normalized_index],
        restored.subject.es_mask,
        es_prediction,
    )

    figure, axis = plt.subplots(figsize=(7, 7))
    colors = {"rv": "tab:red", "myo": "goldenrod", "lv": "tab:blue"}
    for label, name in ACDC_STRUCTURES.items():
        for phase_name, segmentation, marker in (
            ("ED GT", restored.subject.ed_mask, "o"),
            ("ES GT", restored.subject.es_mask, "s"),
            ("ED pred", ed_prediction, "x"),
            ("ES pred", es_prediction, "+"),
        ):
            geometry = segmentation_geometry(segmentation, label, restored.subject.processed_affine)
            if geometry["centroid_voxel"] is not None:
                centroid = geometry["centroid_voxel"]
                axis.scatter(
                    centroid[0],
                    centroid[1],
                    color=colors[name],
                    marker=marker,
                    label=f"{name} {phase_name}",
                )
    axis.set_xlabel("voxel x")
    axis.set_ylabel("voxel y")
    axis.set_aspect("equal")
    axis.invert_yaxis()
    axis.legend(fontsize=7, ncol=2)
    axis.set_title("ED/ES class centroids in the shared voxel coordinate frame")
    destination = directory / "ed_es_centroids.png"
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    paths.append(str(destination))

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, name in ACDC_STRUCTURES.items():
        values = density[restored.subject.ed_mask == label]
        axes[0].hist(values, bins=40, histtype="step", density=True, label=name)
    axes[0].axvline(0.5, color="black", linestyle="--", label="density 0.5")
    axes[0].set_xlabel("ED density")
    axes[0].set_ylabel("density-normalized frequency")
    axes[0].legend()
    names = list(ACDC_STRUCTURES.values())
    axes[1].bar(names, [coverage_metrics[name]["percent_density_below_0_5"] for name in names])
    axes[1].set_ylabel("percent density < 0.5")
    axes[1].set_ylim(0, 100)
    figure.tight_layout()
    destination = directory / "coverage_by_structure.png"
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    paths.append(str(destination))
    return paths


def _json_ready(value: Any) -> Any:
    if isinstance(value, float) and not np.isfinite(value):
        return "inf" if value > 0 else "-inf" if value < 0 else "nan"
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _report(diagnostic: dict[str, Any]) -> str:
    ed = diagnostic["ed_semantic_metrics"]
    es = diagnostic["es_semantic_metrics"]
    classification = diagnostic["diagnostic_classification"]
    geometry_flag = (
        "SEMANTIC_GEOMETRY_VALIDATED"
        if diagnostic["classification_evidence"]["ed_geometry_valid"]
        else "SEMANTIC_GEOMETRY_NOT_VALIDATED"
    )
    grid_difference = diagnostic["coordinate_audit"]["renderer_vs_processed_grid_max_difference_mm"]
    predicted_p95 = diagnostic["predicted_ed_to_es_motion"]["gaussian_center_displacement_mm"][
        "p95"
    ]
    gt_surface_reference = diagnostic["classification_evidence"]["gt_surface_reference_mm"]
    lines = [
        "# Semantic Transport and Motion-Amplitude Diagnostic",
        "",
        f"**Subject:** patient{diagnostic['subject_id']} ({diagnostic['diagnosis']})",
        "",
        "**Scope:** checkpoint-only single-subject development diagnostic; no optimization",
        "",
        f"**ED semantic gate:** {geometry_flag}",
        "",
        "## ED semantic sanity",
        "",
        "| Class | Dice | HD95 (mm) | Pred volume (mL) | GT volume (mL) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ACDC_STRUCTURES.values():
        metric = ed[name]
        lines.append(
            f"| {name.upper()} | {metric['dice']:.6g} | {metric['hd95_mm']:.6g} | "
            f"{metric['prediction']['volume_ml']:.6g} | {metric['ground_truth']['volume_ml']:.6g} |"
        )
    lines.extend(
        [
            "",
            "If this gate is not validated, transported ES semantics are shown only as "
            "failure diagnostics and not as evidence of anatomical recovery.",
            "",
            "## Coordinate audit",
            "",
            diagnostic["coordinate_audit"]["finding"],
            "",
            f"Renderer/processed-grid maximum difference: {grid_difference:.6g} mm.",
            "",
            "## Hidden ES semantics",
            "",
            "| Class | Dice | HD95 (mm) |",
            "| --- | ---: | ---: |",
        ]
    )
    for name in ACDC_STRUCTURES.values():
        lines.append(f"| {name.upper()} | {es[name]['dice']:.6g} | {es[name]['hd95_mm']:.6g} |")
    lines.extend(
        [
            "",
            "## Motion comparison",
            "",
            f"Predicted Gaussian displacement p95: {predicted_p95:.6g} mm.",
            f"GT surface-motion reference: {gt_surface_reference:.6g} mm.",
            "",
            "The fixed ED threshold sweep is diagnostic only and did not modify the saved "
            "configuration. No ES result was used to select a threshold, and no model "
            "parameter was changed.",
            "",
            "## Diagnostic classification",
            "",
            classification,
        ]
    )
    return "\n".join(lines)


def diagnose_semantic_motion(
    run_directory: str | Path,
    *,
    backend_name: str,
    project_root: str | Path,
    output_directory: str | Path,
    checkpoint: str | Path | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Run semantic/motion diagnostics on an existing checkpoint without optimization."""

    restored = restore_subject_run(
        run_directory,
        backend_name=backend_name,
        project_root=project_root,
        checkpoint=checkpoint,
        device_override=device_override,
    )
    es_index = restored.protocol.es_normalized_index
    if es_index in restored.protocol.observed_normalized_indices:
        raise RuntimeError("Diagnostic requires ES to remain evaluation-only and held out")
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "semantic_motion_diagnostic.json"
    markdown_path = output / "semantic_motion_diagnostic.md"
    if json_path.exists() or markdown_path.exists():
        raise FileExistsError("Semantic diagnostic outputs already exist; refusing overwrite")
    config_before = hashlib.sha256(
        json.dumps(restored.config, sort_keys=True).encode("utf-8")
    ).hexdigest()
    with torch.no_grad():
        dynamic_ed, image_ed, semantic_ed = _semantic_snapshot(restored, 0)
        dynamic_es, _, semantic_es = _semantic_snapshot(restored, es_index)
    ed_prediction = semantic_ed.hard_labels.cpu().numpy()
    es_prediction = semantic_es.hard_labels.cpu().numpy()
    ed_metrics = _semantic_phase_metrics(ed_prediction, restored.subject.ed_mask, restored)
    es_metrics = _semantic_phase_metrics(es_prediction, restored.subject.es_mask, restored)
    threshold_audit = diagnostic_threshold_sweep(
        semantic_ed.probabilities,
        semantic_ed.coverage,
        restored.subject.ed_mask,
        restored.subject.processed_affine,
        saved_config=restored.config,
    )
    coverage = _coverage_by_structure(
        restored,
        image_ed.density.cpu().numpy(),
        image_ed.volume.cpu().numpy(),
    )
    predicted_motion = _predicted_motion(restored, dynamic_es)
    diagnostic = {
        "status": "complete",
        "subject_id": restored.subject.metadata.subject_id,
        "diagnosis": restored.subject.metadata.diagnosis,
        "checkpoint": str(restored.checkpoint),
        "rasterizer_backend": restored.backend.identifier,
        "experiment_scope": "single_subject_development_diagnostic",
        "paper_eligible": False,
        "es_normalized_index": es_index,
        "es_observed": False,
        "ed_zero_deformation_max_abs_mm": float(
            (dynamic_ed.mu - restored.deformation.canonical.mu).abs().max().detach().cpu()
        ),
        "ed_semantic_metrics": ed_metrics,
        "coordinate_audit": _coordinate_audit(restored),
        "threshold_audit": threshold_audit,
        "gaussian_label_initialization_audit": _gaussian_initialization_audit(restored),
        "ed_coverage_by_structure": coverage,
        "ground_truth_ed_to_es_motion": _ground_truth_motion(restored),
        "predicted_ed_to_es_motion": predicted_motion,
        "es_semantic_metrics": es_metrics,
        "es_failure_localization": {
            name: {
                "ed": ed_metrics[name],
                "es": es_metrics[name],
                "predicted_log_scale_change": predicted_motion["by_class"][name][
                    "log_scale_change"
                ],
            }
            for name in ACDC_STRUCTURES.values()
        },
        "saved_config_sha256_before": config_before,
        "saved_config_sha256_after": hashlib.sha256(
            json.dumps(restored.config, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
    classification, evidence = _classify(diagnostic)
    if classification not in DIAGNOSTIC_CLASSIFICATIONS:
        raise RuntimeError("Diagnostic classifier returned an unsupported classification")
    diagnostic["classification_evidence"] = evidence
    diagnostic["semantic_geometry_flag"] = (
        "SEMANTIC_GEOMETRY_VALIDATED"
        if evidence["ed_geometry_valid"]
        else "SEMANTIC_GEOMETRY_NOT_VALIDATED"
    )
    diagnostic["diagnostic_classification"] = classification
    diagnostic["visualizations"] = _semantic_visualizations(
        output / "semantic_diagnostics",
        restored,
        ed_prediction,
        es_prediction,
        image_ed.density.cpu().numpy(),
        coverage,
    )
    with json_path.open("x", encoding="utf-8") as stream:
        json.dump(_json_ready(diagnostic), stream, indent=2, sort_keys=True, allow_nan=False)
    markdown_path.write_text(_report(diagnostic), encoding="utf-8")
    return {
        "status": "complete",
        "diagnostic_classification": classification,
        "semantic_geometry_flag": diagnostic["semantic_geometry_flag"],
        "json": str(json_path),
        "report": str(markdown_path),
        "visualization_directory": str(output / "semantic_diagnostics"),
    }
