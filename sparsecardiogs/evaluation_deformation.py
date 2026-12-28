"""Evaluation-only sampling and diagnostics for the learned control-node deformation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch import Tensor

from sparsecardiogs.models import PeriodicGaussianDeformation

GAUSSIAN_GROUPS = (("all", None), ("lv", 3), ("myo", 2), ("rv", 1))


def _xyz_statistics(values: Tensor) -> dict[str, list[float]]:
    """Summarize an ``[N,3]`` tensor without collapsing anatomical axes."""

    return {
        "mean_xyz": values.mean(dim=0).cpu().tolist(),
        "median_xyz": values.median(dim=0).values.cpu().tolist(),
        "mean_absolute_xyz": values.abs().mean(dim=0).cpu().tolist(),
        "p95_absolute_xyz": torch.quantile(values.abs(), 0.95, dim=0).cpu().tolist(),
    }


def _factor_statistics(values: Tensor) -> dict[str, list[float]]:
    return {
        "mean_xyz": values.mean(dim=0).cpu().tolist(),
        "median_xyz": values.median(dim=0).values.cpu().tolist(),
        "p95_xyz": torch.quantile(values, 0.95, dim=0).cpu().tolist(),
    }


def _motion_distribution(values: Tensor) -> dict[str, float]:
    values = values.reshape(-1)
    return {
        "mean": float(values.mean().cpu()),
        "median": float(values.median().cpu()),
        "p95": float(torch.quantile(values, 0.95).cpu()),
        "max": float(values.max().cpu()),
    }


def evaluate_gaussian_motion_identifiability(
    deformation: PeriodicGaussianDeformation,
    *,
    total_frames: int,
    es_index: int,
) -> dict[str, Any]:
    """Report translation and dynamic-scale behavior for every discrete cardiac phase."""

    if total_frames < 2 or not 0 <= es_index < total_frames:
        raise ValueError("total_frames and es_index do not define a valid cardiac cycle")
    device = deformation.control_nodes.device
    dtype = deformation.control_nodes.dtype
    canonical = deformation.canonical
    labels = canonical.semantic_label
    per_phase = []
    with torch.no_grad():
        for phase in range(total_frames):
            time = torch.tensor(phase / total_frames, device=device, dtype=dtype)
            dynamic = deformation(time)
            translation = dynamic.mu - canonical.mu
            delta_log_scale = dynamic.log_scale - canonical.log_scale
            groups = {}
            for name, label in GAUSSIAN_GROUPS:
                selected = (
                    torch.ones_like(labels, dtype=torch.bool) if label is None else labels == label
                )
                if not selected.any().item():
                    raise ValueError(f"Gaussian motion diagnostics require nonempty group {name}")
                group_translation = torch.linalg.vector_norm(translation[selected], dim=-1)
                group_log_scale = delta_log_scale[selected]
                scale_factors = group_log_scale.exp()
                volume_factor = group_log_scale.sum(dim=-1).exp()
                groups[name] = {
                    "gaussian_count": int(selected.sum().item()),
                    "translation_magnitude_mm": _motion_distribution(group_translation),
                    "dynamic_log_scale": _xyz_statistics(group_log_scale),
                    "dynamic_scale_factor": _factor_statistics(scale_factors),
                    "gaussian_scale_volume_factor": _motion_distribution(volume_factor),
                }
            per_phase.append(
                {
                    "normalized_phase_index": phase,
                    "normalized_time": phase / total_frames,
                    "groups": groups,
                }
            )
    hidden_es_groups = per_phase[es_index]["groups"]
    return {
        "scale_mode": deformation.scale_mode,
        "motion_mlp_output_dimension": 6,
        "per_phase": per_phase,
        "hidden_es": {
            "normalized_phase_index": es_index,
            "groups": hidden_es_groups,
            "compact_summary": {
                "translation_p95_mm": hidden_es_groups["all"]["translation_magnitude_mm"]["p95"],
                "mean_gaussian_scale_volume_factor": hidden_es_groups["all"][
                    "gaussian_scale_volume_factor"
                ]["mean"],
            },
        },
    }


def dense_lbs_displacement(
    deformation: PeriodicGaussianDeformation,
    points_mm: Tensor,
    time: Tensor,
    *,
    chunk_size: int = 8192,
) -> Tensor:
    """Extend version-1 node translation to arbitrary physical points using its LBS formula."""

    if points_mm.ndim != 2 or points_mm.shape[1] != 3:
        raise ValueError("points_mm must have shape [P,3]")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    nodes = deformation.control_nodes
    node_translation = deformation.node_delta(time)[..., :3]
    if node_translation.ndim != 2:
        raise ValueError("dense deformation evaluation requires one scalar cardiac time")
    radius = deformation.log_radius.exp()
    outputs = []
    for start in range(0, points_mm.shape[0], chunk_size):
        points = points_mm[start : start + chunk_size]
        distances = torch.cdist(points, nodes)
        squared_distance, indices = distances.square().topk(
            k=deformation.neighbors, dim=-1, largest=False
        )
        local_radius = radius[indices]
        log_affinity = -squared_distance / (2 * local_radius.square().clamp_min(1e-12))
        weights = functional.softmax(log_affinity, dim=-1)
        outputs.append((weights[..., None] * node_translation[indices]).sum(dim=-2))
    return torch.cat(outputs, dim=0)


def _sampled_lattice(
    shape: tuple[int, int, int],
    affine: np.ndarray,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[tuple[Tensor, Tensor, Tensor], Tensor]:
    maximum_samples = (32, 32, 16)
    strides = tuple(
        max(1, math.ceil(size / maximum))
        for size, maximum in zip(shape, maximum_samples, strict=True)
    )
    axes = tuple(
        torch.arange(0, size, stride, device=device)
        for size, stride in zip(shape, strides, strict=True)
    )
    index_grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).to(dtype=dtype)
    matrix = torch.as_tensor(affine, device=device, dtype=dtype)
    homogeneous = torch.cat((index_grid, torch.ones_like(index_grid[..., :1])), dim=-1)
    points = (homogeneous @ matrix.transpose(-1, -2))[..., :3]
    return axes, points


def _distribution(values: Tensor) -> dict[str, float]:
    values = values.reshape(-1)
    if values.numel() == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "p95": float("nan"),
            "max": float("nan"),
        }
    return {
        "mean": float(values.mean().cpu()),
        "std": float(values.std(unbiased=False).cpu()),
        "min": float(values.min().cpu()),
        "p95": float(torch.quantile(values, 0.95).cpu()),
        "max": float(values.max().cpu()),
    }


def evaluate_deformation_quality(
    deformation: PeriodicGaussianDeformation,
    *,
    total_frames: int,
    output_shape: tuple[int, int, int],
    processed_affine: np.ndarray,
    cardiac_roi: np.ndarray,
    myocardium_mask: np.ndarray,
) -> dict[str, Any]:
    """Evaluate a sampled dense LBS field and discrete periodic node smoothness.

    The dense field is defined at evaluation time by applying the existing eight-neighbor
    radial LBS equation to physical voxel centers. It is sampled at no more than
    ``32×32×16`` lattice locations. Its physical Jacobian is obtained from finite differences
    of the deformed world coordinates; this does not add a trainable deformation model.
    """

    if total_frames < 2:
        raise ValueError("deformation evaluation requires at least two cardiac phases")
    shape = tuple(int(value) for value in output_shape)
    if np.asarray(cardiac_roi).shape != shape or np.asarray(myocardium_mask).shape != shape:
        raise ValueError("deformation masks must match the output shape")
    device = deformation.control_nodes.device
    dtype = deformation.control_nodes.dtype
    axes, world_grid = _sampled_lattice(shape, processed_affine, device=device, dtype=dtype)
    sample_shape = tuple(int(axis.numel()) for axis in axes)
    numpy_axes = tuple(axis.detach().cpu().numpy() for axis in axes)
    roi_sample = torch.as_tensor(np.asarray(cardiac_roi)[np.ix_(*numpy_axes)] > 0, device=device)
    myo_sample = torch.as_tensor(
        np.asarray(myocardium_mask)[np.ix_(*numpy_axes)] > 0, device=device
    )
    if not roi_sample.any().item():
        raise ValueError("sampled cardiac ROI is empty")
    affine_linear = torch.as_tensor(
        np.asarray(processed_affine)[:3, :3], device=device, dtype=dtype
    )
    inverse_affine = torch.linalg.inv(affine_linear)
    axis_coordinates = tuple(axis.to(dtype=dtype) for axis in axes)
    jacobian_values: list[Tensor] = []
    myocardium_deviation: list[Tensor] = []
    displacement_values: list[Tensor] = []
    per_phase: list[dict[str, Any]] = []
    node_translations: list[Tensor] = []
    with torch.no_grad():
        for phase in range(total_frames):
            time = torch.tensor(phase / total_frames, device=device, dtype=dtype)
            node_translations.append(deformation.node_delta(time)[..., :3])
            displacement = dense_lbs_displacement(
                deformation, world_grid.reshape(-1, 3), time
            ).reshape(*sample_shape, 3)
            magnitude = torch.linalg.vector_norm(displacement, dim=-1)
            roi_magnitude = magnitude[roi_sample]
            displacement_values.append(roi_magnitude.cpu())
            gradients_by_component = []
            for component in range(3):
                gradients = torch.gradient(
                    displacement[..., component],
                    spacing=axis_coordinates,
                    dim=(0, 1, 2),
                    edge_order=1,
                )
                gradients_by_component.append(torch.stack(gradients, dim=-1))
            displacement_jacobian_index = torch.stack(gradients_by_component, dim=-2)
            jacobian = (
                affine_linear.reshape(1, 1, 1, 3, 3) + displacement_jacobian_index
            ) @ inverse_affine
            determinant = torch.linalg.det(jacobian)
            roi_determinant = determinant[roi_sample]
            jacobian_values.append(roi_determinant.cpu())
            if myo_sample.any().item():
                myocardium_deviation.append((determinant[myo_sample] - 1).abs().cpu())
            per_phase.append(
                {
                    "normalized_phase_index": phase,
                    "displacement_magnitude_mm": _distribution(roi_magnitude),
                    "jacobian_determinant": _distribution(roi_determinant),
                    "percent_det_j_le_zero": float(
                        100 * (roi_determinant <= 0).float().mean().cpu()
                    ),
                    "mean_abs_det_j_minus_one_myocardium": (
                        float((determinant[myo_sample] - 1).abs().mean().cpu())
                        if myo_sample.any().item()
                        else None
                    ),
                }
            )
    stacked_nodes = torch.stack(node_translations, dim=0)
    acceleration = (
        torch.roll(stacked_nodes, shifts=-1, dims=0)
        - 2 * stacked_nodes
        + torch.roll(stacked_nodes, shifts=1, dims=0)
    )
    all_jacobian = torch.cat(jacobian_values)
    all_displacement = torch.cat(displacement_values)
    all_myo_deviation = torch.cat(myocardium_deviation) if myocardium_deviation else None
    return {
        "status": "complete",
        "jacobian_supported": True,
        "dense_field_definition": (
            "Evaluation-only physical-space field: for each sampled voxel center, select the "
            "eight nearest learned control nodes and apply the existing radius-weighted "
            "normalized linear-blend-skinning translation."
        ),
        "sampling": {
            "full_shape": list(shape),
            "sample_shape": list(sample_shape),
            "sampled_voxels": int(world_grid[..., 0].numel()),
            "coordinate_system": "physical_mm",
            "jacobian_method": (
                "finite differences with respect to sampled voxel indices, transformed to "
                "world coordinates using the processed affine"
            ),
        },
        "jacobian_determinant": _distribution(all_jacobian),
        "percent_det_j_le_zero": float(100 * (all_jacobian <= 0).float().mean()),
        "mean_abs_det_j_minus_one_myocardium": (
            float(all_myo_deviation.mean()) if all_myo_deviation is not None else None
        ),
        "displacement_magnitude_mm": _distribution(all_displacement),
        "temporal_smoothness": {
            "definition": "mean squared periodic second difference of control-node translation",
            "value": float(acceleration.square().sum(dim=-1).mean().cpu()),
            "includes_last_to_ed_transition": True,
        },
        "per_phase": per_phase,
    }
