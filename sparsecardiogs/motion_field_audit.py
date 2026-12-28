"""Observed-only diagnostics for learned control-node motion-field collapse."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from sparsecardiogs.data import ObservedPhaseDataset
from sparsecardiogs.losses import (
    FeatureCorrespondenceConfig,
    LossWeights,
    control_node_edges,
    local_normalized_cross_correlation_loss,
    multiscale_cosine_feature_loss,
    myocardial_incompressibility_loss,
    reconstruction_loss,
    registration_displacement_loss,
    scale_regularization_loss,
    spatial_motion_smoothness_loss,
    temporal_acceleration_loss,
    total_objective,
)
from sparsecardiogs.models import PeriodicGaussianDeformation
from sparsecardiogs.optimization import StageSchedule, configuration_hash
from sparsecardiogs.registration import (
    RegistrationDisplacementConfig,
    displacement_fit_metrics,
)
from sparsecardiogs.translation_auxiliary import translation_only_auxiliary_render
from sparsecardiogs.workflows import (
    RestoredSubjectRun,
    correspondence_from_config,
    reconstruction_weighting_from_config,
    restore_subject_run,
    translation_only_auxiliary_from_config,
)

MOTION_CLASSIFICATIONS = frozenset(
    {
        "MOTION_GLOBAL_TRANSLATION_COLLAPSE",
        "MOTION_GRADIENT_TOO_SMALL",
        "MOTION_REGULARIZATION_DOMINANT",
        "MOTION_INPUT_CONDITIONING_SUSPECT",
        "NO_SINGLE_MOTION_FAILURE_IDENTIFIED",
    }
)
GAUSSIAN_CLASSES = ((1, "rv"), (2, "myo"), (3, "lv"))


def _float(value: Tensor) -> float:
    return float(value.detach().cpu())


def _vector(value: Tensor) -> list[float]:
    return [float(item) for item in value.detach().cpu().tolist()]


def _restored_feature(restored: RestoredSubjectRun):
    """Support legacy/test restored objects that predate feature correspondence."""

    return getattr(restored, "feature_correspondence", None)


def _restored_registration(restored: RestoredSubjectRun):
    return getattr(restored, "registration_fields", None)


def _registration_config(config: dict[str, Any]) -> RegistrationDisplacementConfig:
    settings = config.get("loss", {}).get("registration_displacement")
    if settings is None or not bool(settings.get("enabled", False)):
        return RegistrationDisplacementConfig()
    return RegistrationDisplacementConfig(
        enabled=True,
        mode=str(settings["mode"]),
        weight=float(settings["weight"]),
        beta_mm=float(settings["beta_mm"]),
        artifact=str(settings["artifact"]),
        gradient_scope=str(settings["gradient_scope"]),
        exclude_ed=bool(settings["exclude_ed"]),
        target_space=str(settings["target_space"]),
        target_parameterization=str(settings["target_parameterization"]),
        detach_sampling_coordinates=bool(settings["detach_sampling_coordinates"]),
    )


def control_node_vector_diversity(displacement: Tensor) -> dict[str, Any]:
    """Summarize spatial diversity in one ``[J,3]`` control-node displacement field."""

    if displacement.ndim != 2 or displacement.shape[1] != 3 or displacement.shape[0] < 1:
        raise ValueError("displacement must have shape [J,3] with at least one node")
    if not torch.isfinite(displacement).all().item():
        raise ValueError("displacement must contain only finite values")
    magnitude = torch.linalg.vector_norm(displacement, dim=-1)
    mean = displacement.mean(dim=0)
    centered = displacement - mean
    variance_xyz = displacement.var(dim=0, unbiased=False)
    centered_magnitude = torch.linalg.vector_norm(centered, dim=-1)
    epsilon = torch.finfo(displacement.dtype).eps
    nonzero = magnitude > epsilon
    valid_count = int(nonzero.sum().item())
    if valid_count >= 2:
        directions = displacement[nonzero] / magnitude[nonzero, None]
        direction_sum = directions.sum(dim=0)
        cosine = (direction_sum.square().sum() - valid_count) / (valid_count * (valid_count - 1))
        mean_pairwise_cosine = _float(cosine.clamp(-1, 1))
        cosine_threshold = math.cos(math.radians(15))
        largest_aligned_group = torch.zeros((), device=displacement.device, dtype=torch.long)
        for candidates in directions.split(256):
            aligned_count = (
                candidates.matmul(directions.transpose(0, 1))
                .ge(cosine_threshold)
                .sum(dim=1)
                .max()
            )
            largest_aligned_group = torch.maximum(largest_aligned_group, aligned_count)
        single_direction_fraction = _float(
            largest_aligned_group.to(displacement.dtype) / displacement.shape[0]
        )
    else:
        mean_pairwise_cosine = 0.0
        single_direction_fraction = _float(nonzero.to(displacement.dtype).mean())
    mean_magnitude = torch.linalg.vector_norm(mean)
    if mean_magnitude > epsilon:
        mean_direction = mean / mean_magnitude
        aligned = torch.zeros_like(nonzero)
        aligned[nonzero] = (displacement[nonzero] / magnitude[nonzero, None]).matmul(
            mean_direction
        ) >= math.cos(math.radians(15))
        aligned_fraction = _float(aligned.to(displacement.dtype).mean())
        mean_direction_xyz: list[float] | None = _vector(mean_direction)
    else:
        aligned_fraction = 0.0
        mean_direction_xyz = None
    return {
        "node_count": int(displacement.shape[0]),
        "mean_xyz_mm": _vector(mean),
        "std_xyz_mm": _vector(displacement.std(dim=0, unbiased=False)),
        "magnitude_mm": {
            "p05": _float(torch.quantile(magnitude, 0.05)),
            "p50": _float(torch.quantile(magnitude, 0.50)),
            "p95": _float(torch.quantile(magnitude, 0.95)),
            "max": _float(magnitude.max()),
            "mean": _float(magnitude.mean()),
            "rms": _float(magnitude.square().mean().sqrt()),
        },
        "spatial_variance_xyz_mm2": _vector(variance_xyz),
        "spatial_vector_variance_mm2": _float(variance_xyz.sum()),
        "mean_pairwise_cosine_similarity": mean_pairwise_cosine,
        "fraction_within_15_degrees_of_single_direction": single_direction_fraction,
        "global_mean_direction_xyz": mean_direction_xyz,
        "fraction_within_15_degrees_of_global_mean": aligned_fraction,
        "mean_centered_displacement": {
            "variance_xyz_mm2": _vector(centered.var(dim=0, unbiased=False)),
            "mean_squared_magnitude_mm2": _float(centered.square().sum(dim=-1).mean()),
            "p95_magnitude_mm": _float(torch.quantile(centered_magnitude, 0.95)),
        },
    }


def class_specific_gaussian_motion(
    canonical_means: Tensor,
    dynamic_means: Tensor,
    semantic_labels: Tensor,
) -> dict[str, Any]:
    """Report fixed-ED-label Gaussian motion without rasterizing or accessing target images."""

    if canonical_means.shape != dynamic_means.shape or canonical_means.ndim != 2:
        raise ValueError("canonical_means and dynamic_means must share shape [N,3]")
    if canonical_means.shape[1] != 3 or semantic_labels.shape != canonical_means.shape[:1]:
        raise ValueError("semantic labels must have shape [N]")
    displacement = dynamic_means - canonical_means
    result: dict[str, Any] = {}
    for label, name in GAUSSIAN_CLASSES:
        selected = semantic_labels == label
        if not selected.any().item():
            raise ValueError(f"Motion audit requires at least one {name.upper()} Gaussian")
        vectors = displacement[selected]
        magnitudes = torch.linalg.vector_norm(vectors, dim=-1)
        centroid_shift = dynamic_means[selected].mean(0) - canonical_means[selected].mean(0)
        result[name] = {
            "gaussian_count": int(selected.sum().item()),
            "mean_displacement_xyz_mm": _vector(vectors.mean(0)),
            "mean_magnitude_mm": _float(magnitudes.mean()),
            "p95_magnitude_mm": _float(torch.quantile(magnitudes, 0.95)),
            "centroid_shift": {
                "vector_xyz_mm": _vector(centroid_shift),
                "magnitude_mm": _float(torch.linalg.vector_norm(centroid_shift)),
            },
        }
    return result


def _magnitude_statistics(values: Tensor) -> dict[str, float]:
    values = values.reshape(-1)
    return {
        "mean": _float(values.mean()),
        "p50": _float(torch.quantile(values, 0.50)),
        "p95": _float(torch.quantile(values, 0.95)),
        "max": _float(values.max()),
    }


def fourier_parameter_audit(
    deformation: PeriodicGaussianDeformation,
    *,
    near_zero_threshold_mm: float = 1e-8,
) -> dict[str, Any]:
    """Summarize node-specific Fourier coefficients without accessing image targets."""

    sine = deformation.fourier_sine_coefficients
    cosine = deformation.fourier_cosine_coefficients
    if sine is None or cosine is None:
        return {
            "available": False,
            "reason": "translation mode does not use node-specific Fourier coefficients",
        }
    if near_zero_threshold_mm < 0:
        raise ValueError("near_zero_threshold_mm must be non-negative")
    with torch.no_grad():
        sine = sine.detach()
        cosine = cosine.detach()
        sine_magnitude = torch.linalg.vector_norm(sine, dim=-1)
        cosine_magnitude = torch.linalg.vector_norm(cosine, dim=-1)
        joint_magnitude = (sine_magnitude.square() + cosine_magnitude.square()).sqrt()
        vector_magnitudes = torch.cat((sine_magnitude.reshape(-1), cosine_magnitude.reshape(-1)))
        per_harmonic = []
        for harmonic in range(sine.shape[1]):
            sine_vectors = sine[:, harmonic]
            cosine_vectors = cosine[:, harmonic]
            per_harmonic.append(
                {
                    "harmonic": harmonic + 1,
                    "sine_vector_magnitude_mm": _magnitude_statistics(
                        sine_magnitude[:, harmonic]
                    ),
                    "cosine_vector_magnitude_mm": _magnitude_statistics(
                        cosine_magnitude[:, harmonic]
                    ),
                    "joint_vector_magnitude_mm": _magnitude_statistics(
                        joint_magnitude[:, harmonic]
                    ),
                    "sine_spatial_vector_variance_mm2": _float(
                        sine_vectors.var(dim=0, unbiased=False).sum()
                    ),
                    "cosine_spatial_vector_variance_mm2": _float(
                        cosine_vectors.var(dim=0, unbiased=False).sum()
                    ),
                }
            )
        return {
            "available": True,
            "coefficient_units": "physical_mm",
            "sine_shape": list(sine.shape),
            "cosine_shape": list(cosine.shape),
            "near_zero_threshold_mm": near_zero_threshold_mm,
            "fraction_near_zero_coefficient_vectors": _float(
                (vector_magnitudes <= near_zero_threshold_mm).to(sine.dtype).mean()
            ),
            "total_coefficient_l2_mm": _float(
                (sine.square().sum() + cosine.square().sum()).sqrt()
            ),
            "all_coefficient_vector_magnitude_mm": _magnitude_statistics(vector_magnitudes),
            "sine_spatial_vector_variance_across_nodes_mm2": _float(
                sine.var(dim=0, unbiased=False).sum()
            ),
            "cosine_spatial_vector_variance_across_nodes_mm2": _float(
                cosine.var(dim=0, unbiased=False).sum()
            ),
            "per_harmonic": per_harmonic,
        }


def motion_mlp_input_audit(
    deformation: PeriodicGaussianDeformation,
    observed_normalized_indices: Iterable[int],
    total_frames: int,
) -> dict[str, Any]:
    """Describe the exact spatial and temporal features supplied to the existing MLP."""

    indices = tuple(int(index) for index in observed_normalized_indices)
    if total_frames < 1 or not indices:
        raise ValueError("At least one observed phase and a positive total_frames are required")
    nodes = deformation.control_nodes.detach()
    normalized = (nodes - deformation.spatial_center) / deformation.spatial_half_extent
    times = torch.tensor(
        [index / total_frames for index in indices], device=nodes.device, dtype=nodes.dtype
    )
    encoded = deformation.time_encoding(times)
    embedding_dimension = (
        deformation.node_embedding_dim
        if deformation.translation_mode == "global_local_residual"
        else 0
    )
    local_input_dimension = 3 + int(encoded.shape[-1]) + embedding_dimension
    node_fourier = deformation.translation_mode == "node_fourier"
    return {
        "translation_mode": deformation.translation_mode,
        "translation_parameterization": (
            "direct_node_specific_periodic_fourier_coefficients"
            if node_fourier
            else "neural_motion_function"
        ),
        "translation_uses_shared_mlp": not node_fourier,
        "translation_uses_node_embeddings": deformation.node_embeddings is not None,
        "control_node_coordinates": "learned control_nodes",
        "geometry_coordinate_units": "physical_mm",
        "raw_coordinate_min_xyz_mm": _vector(nodes.amin(0)),
        "raw_coordinate_max_xyz_mm": _vector(nodes.amax(0)),
        "coordinates_normalized_before_mlp": True,
        "normalization_formula": "(control_nodes - spatial_center) / spatial_half_extent",
        "normalization_center_xyz_mm": _vector(deformation.spatial_center),
        "normalization_half_extent_xyz_mm": _vector(deformation.spatial_half_extent),
        "normalized_coordinate_min_xyz": _vector(normalized.amin(0)),
        "normalized_coordinate_max_xyz": _vector(normalized.amax(0)),
        "raw_physical_mm_coordinates_supplied_directly": False,
        "periodic_time_encoding": {
            "frequencies": deformation.time_encoding.frequencies,
            "observed_normalized_indices": list(indices),
            "minimum": _float(encoded.min()),
            "maximum": _float(encoded.max()),
            "dimension": int(encoded.shape[-1]),
        },
        "concatenated_input": {
            "purpose": "dynamic_scale_only" if node_fourier else "node_motion",
            "spatial_dimension": 3,
            "temporal_dimension": int(encoded.shape[-1]),
            "node_embedding_dimension": embedding_dimension,
            "total_dimension": local_input_dimension,
            "order": (
                "normalized_control_node_xyz_then_periodic_time_encoding_then_node_embedding"
                if embedding_dimension
                else "normalized_control_node_xyz_then_periodic_time_encoding"
            ),
        },
        "global_branch_input": (
            {
                "depends_only_on_periodic_time_encoding": True,
                "dimension": int(encoded.shape[-1]),
            }
            if deformation.translation_mode == "global_local_residual"
            else None
        ),
        "node_fourier_input": (
            {
                "depends_only_on_periodic_time_basis": True,
                "frequencies": deformation.time_encoding.frequencies,
                "shared_neural_translation_function": False,
            }
            if node_fourier
            else None
        ),
    }


def observed_phase_motion(
    deformation: PeriodicGaussianDeformation,
    observed_normalized_indices: Iterable[int],
    total_frames: int,
) -> list[dict[str, Any]]:
    """Evaluate node and fixed-label Gaussian motion at observed phases only."""

    records = []
    with torch.no_grad():
        for index in observed_normalized_indices:
            time = torch.tensor(
                int(index) / total_frames,
                device=deformation.control_nodes.device,
                dtype=deformation.control_nodes.dtype,
            )
            node_delta = deformation.node_delta(time)
            translation = deformation.translation_components(time)
            dynamic = deformation(time)
            gaussian_delta_scale = dynamic.log_scale - deformation.canonical.log_scale
            scale_magnitude = torch.linalg.vector_norm(gaussian_delta_scale, dim=-1)
            scale_factors = torch.exp(gaussian_delta_scale)
            scale_volume_factor = torch.exp(gaussian_delta_scale.sum(dim=-1))
            records.append(
                {
                    "normalized_phase_index": int(index),
                    "normalized_time": int(index) / total_frames,
                    "control_nodes": control_node_vector_diversity(node_delta[..., :3]),
                    "translation_branches": {
                        "global": {
                            "mean_vector_xyz_mm": _vector(translation.global_translation),
                            "magnitude_mm": _float(
                                torch.linalg.vector_norm(translation.global_translation)
                            ),
                        },
                        "local_residual": control_node_vector_diversity(translation.local_residual),
                        "total": control_node_vector_diversity(translation.total_translation),
                        "local_to_global_motion_ratio": (
                            _float(
                                torch.quantile(
                                    torch.linalg.vector_norm(translation.local_residual, dim=-1),
                                    0.95,
                                )
                            )
                            / max(
                                _float(torch.linalg.vector_norm(translation.global_translation)),
                                torch.finfo(deformation.control_nodes.dtype).eps,
                            )
                        ),
                    },
                    "dynamic_log_scale_magnitude": {
                        "mean": _float(scale_magnitude.mean()),
                        "p95": _float(torch.quantile(scale_magnitude, 0.95)),
                        "max": _float(scale_magnitude.max()),
                    },
                    "dynamic_scale": {
                        "mean_absolute_log_scale_per_axis": _vector(
                            gaussian_delta_scale.abs().mean(dim=0)
                        ),
                        "mean_scale_factor_per_axis": _vector(scale_factors.mean(dim=0)),
                        "scale_volume_factor": {
                            "min": _float(scale_volume_factor.min()),
                            "mean": _float(scale_volume_factor.mean()),
                            "p50": _float(torch.quantile(scale_volume_factor, 0.50)),
                            "p95": _float(torch.quantile(scale_volume_factor, 0.95)),
                            "max": _float(scale_volume_factor.max()),
                        },
                    },
                    "gaussian_classes": class_specific_gaussian_motion(
                        deformation.canonical.mu,
                        dynamic.mu,
                        deformation.canonical.semantic_label,
                    ),
                }
            )
    return records


def stage_milestones(schedule: StageSchedule) -> dict[str, int]:
    """Return completed-iteration counts for prescribed stage snapshots."""

    stage2_start = schedule.stage1_iterations
    stage3_start = stage2_start + schedule.stage2_iterations
    return {
        "end_stage1": stage2_start,
        "early_stage2": stage2_start + math.ceil(schedule.stage2_iterations * 0.25),
        "middle_stage2": stage2_start + math.ceil(schedule.stage2_iterations * 0.50),
        "end_stage2": stage3_start,
        "early_stage3": stage3_start + math.ceil(schedule.stage3_iterations * 0.25),
        "middle_stage3": stage3_start + math.ceil(schedule.stage3_iterations * 0.50),
        "late_stage3": stage3_start + math.ceil(schedule.stage3_iterations * 0.75),
        "end_stage3": schedule.total_iterations,
    }


def _aggregate_observed_motion(records: list[dict[str, Any]]) -> dict[str, Any]:
    non_ed = [record for record in records if record["normalized_phase_index"] != 0]
    selected = non_ed or records
    return {
        "phase_scope": "observed_non_ed" if non_ed else "observed_ed_only",
        "mean_control_node_translation_mm": sum(
            record["control_nodes"]["magnitude_mm"]["mean"] for record in selected
        )
        / len(selected),
        "mean_p95_control_node_translation_mm": sum(
            record["control_nodes"]["magnitude_mm"]["p95"] for record in selected
        )
        / len(selected),
        "mean_spatial_vector_variance_mm2": sum(
            record["control_nodes"]["spatial_vector_variance_mm2"] for record in selected
        )
        / len(selected),
        "mean_pairwise_cosine_similarity": sum(
            record["control_nodes"]["mean_pairwise_cosine_similarity"] for record in selected
        )
        / len(selected),
        "mean_fraction_within_15_degrees_of_global_mean": sum(
            record["control_nodes"]["fraction_within_15_degrees_of_global_mean"]
            for record in selected
        )
        / len(selected),
        "mean_dynamic_log_scale_magnitude": sum(
            record["dynamic_log_scale_magnitude"]["mean"] for record in selected
        )
        / len(selected),
        "mean_absolute_dynamic_log_scale_per_axis": [
            sum(
                record["dynamic_scale"]["mean_absolute_log_scale_per_axis"][axis]
                for record in selected
            )
            / len(selected)
            for axis in range(3)
        ],
        "mean_scale_factor_per_axis": [
            sum(
                record["dynamic_scale"]["mean_scale_factor_per_axis"][axis]
                for record in selected
            )
            / len(selected)
            for axis in range(3)
        ],
        "mean_scale_volume_factor": sum(
            record["dynamic_scale"]["scale_volume_factor"]["mean"] for record in selected
        )
        / len(selected),
    }


def _observed_reconstruction(restored: RestoredSubjectRun) -> dict[str, Any]:
    observed = ObservedPhaseDataset(restored.subject.volume, restored.protocol)
    roi = torch.as_tensor(restored.subject.ed_mask > 0, device=restored.device)
    weighting = reconstruction_weighting_from_config(
        restored.config,
        observed,
        roi,
        dtype=restored.deformation.control_nodes.dtype,
    )
    auxiliary_config = translation_only_auxiliary_from_config(restored.config)
    correspondence_config = correspondence_from_config(restored.config, auxiliary_config)
    feature = _restored_feature(restored)
    feature_config = FeatureCorrespondenceConfig() if feature is None else feature.config
    registration_config = _registration_config(restored.config)
    registration_fields = _restored_registration(restored)
    auxiliary_available = restored.deformation.translation_mode == "node_fourier"
    values = []
    with torch.no_grad():
        for index in observed.normalized_indices:
            sample = observed[index]
            time = torch.tensor(
                index / restored.protocol.total_frames,
                device=restored.device,
                dtype=restored.deformation.control_nodes.dtype,
            )
            dynamic = restored.deformation(time)
            prediction = restored.renderer(
                dynamic.mu,
                dynamic.scale,
                dynamic.quaternion,
                dynamic.intensity,
                affine=restored.render_affine,
            ).volume
            loss = reconstruction_loss(
                prediction,
                sample,
                observed,
                roi_mask=roi,
                l1_spatial_weight=None if weighting is None else weighting.weight,
            )
            auxiliary_prediction = (
                translation_only_auxiliary_render(
                    restored.deformation,
                    restored.renderer,
                    time,
                    render_affine=restored.render_affine,
                )
                if auxiliary_available
                else None
            )
            auxiliary_loss = (
                reconstruction_loss(
                    auxiliary_prediction,
                    sample,
                    observed,
                    roi_mask=roi,
                ).total
                if auxiliary_prediction is not None
                else None
            )
            correspondence_loss = (
                local_normalized_cross_correlation_loss(
                    auxiliary_prediction,
                    sample,
                    observed,
                    roi_mask=roi,
                    window_size=correspondence_config.window_size,
                    epsilon=correspondence_config.epsilon,
                ).total
                if auxiliary_prediction is not None and index != 0
                else None
            )
            feature_metrics = (
                feature.loss(
                    auxiliary_prediction,
                    sample,
                    observed,
                    roi_mask=roi,
                )
                if feature is not None and auxiliary_prediction is not None and index != 0
                else None
            )
            registration_target = (
                registration_fields.target_for_nodes(index, restored.deformation.control_nodes)
                if registration_config.enabled
                and registration_fields is not None
                and index != 0
                else None
            )
            predicted_node_displacement = (
                restored.deformation.node_fourier_translation(time)
                if registration_target is not None
                else None
            )
            registration_loss = (
                registration_displacement_loss(
                    predicted_node_displacement,
                    registration_target,
                    beta_mm=registration_config.beta_mm,
                )
                if predicted_node_displacement is not None and registration_target is not None
                else None
            )
            values.append(
                {
                    "normalized_phase_index": index,
                    "reconstruction": _float(loss.total),
                    "ordinary_reconstruction": _float(loss.ordinary_total),
                    "weighted_reconstruction": _float(loss.total),
                    "primary_reconstruction": _float(loss.total),
                    "translation_only_auxiliary_reconstruction": (
                        None if auxiliary_loss is None else _float(auxiliary_loss)
                    ),
                    "correspondence_eligible": index != 0,
                    "local_normalized_cross_correlation_loss": (
                        None if correspondence_loss is None else _float(correspondence_loss)
                    ),
                    "feature_correspondence_eligible": index != 0,
                    "feature_correspondence_loss": (
                        None if feature_metrics is None else _float(feature_metrics.total)
                    ),
                    "feature_correspondence_level_losses": (
                        None
                        if feature_metrics is None
                        else {
                            level: _float(value)
                            for level, value in feature_metrics.level_losses.items()
                        }
                    ),
                    "registration_displacement_loss": (
                        None if registration_loss is None else _float(registration_loss)
                    ),
                    "registration_fit": (
                        None
                        if predicted_node_displacement is None or registration_target is None
                        else displacement_fit_metrics(
                            predicted_node_displacement, registration_target
                        )
                    ),
                }
            )
    auxiliary_values = [
        item["translation_only_auxiliary_reconstruction"]
        for item in values
        if item["translation_only_auxiliary_reconstruction"] is not None
    ]
    correspondence_values = [
        item["local_normalized_cross_correlation_loss"]
        for item in values
        if item["local_normalized_cross_correlation_loss"] is not None
    ]
    feature_values = [
        item["feature_correspondence_loss"]
        for item in values
        if item["feature_correspondence_loss"] is not None
    ]
    registration_values = [
        item["registration_displacement_loss"]
        for item in values
        if item["registration_displacement_loss"] is not None
    ]
    registration_fits = [
        item["registration_fit"] for item in values if item["registration_fit"] is not None
    ]
    registration_cosines = [
        item["vector_cosine_mean"]
        for item in registration_fits
        if item["vector_cosine_mean"] is not None
    ]
    registration_angles = [
        item["angular_error_median_degrees"]
        for item in registration_fits
        if item["angular_error_median_degrees"] is not None
    ]
    return {
        "target_access_scope": "ObservedPhaseDataset_only",
        "motion_weighting_enabled": weighting is not None,
        "translation_only_auxiliary_enabled_during_training": auxiliary_config.enabled,
        "translation_only_auxiliary_available": auxiliary_available,
        "correspondence_enabled_during_training": correspondence_config.enabled,
        "correspondence_window_size": list(correspondence_config.window_size),
        "correspondence_epsilon": correspondence_config.epsilon,
        "feature_correspondence_enabled_during_training": feature_config.enabled,
        "feature_correspondence_levels": list(feature_config.levels),
        "feature_correspondence_epsilon": feature_config.epsilon,
        "registration_displacement_enabled_during_training": registration_config.enabled,
        "per_observed_phase": values,
        "mean": sum(item["reconstruction"] for item in values) / len(values),
        "ordinary_mean": sum(item["ordinary_reconstruction"] for item in values)
        / len(values),
        "weighted_mean": sum(item["weighted_reconstruction"] for item in values)
        / len(values),
        "primary_mean": sum(item["primary_reconstruction"] for item in values) / len(values),
        "translation_only_auxiliary_mean": (
            None if not auxiliary_values else sum(auxiliary_values) / len(auxiliary_values)
        ),
        "registration_displacement_mean": (
            None
            if not registration_values
            else sum(registration_values) / len(registration_values)
        ),
        "registration_endpoint_error_mean_mm": (
            None
            if not registration_fits
            else sum(item["endpoint_error_mean_mm"] for item in registration_fits)
            / len(registration_fits)
        ),
        "registration_endpoint_error_p95_mm": (
            None
            if not registration_fits
            else sum(item["endpoint_error_p95_mm"] for item in registration_fits)
            / len(registration_fits)
        ),
        "registration_vector_cosine_mean": (
            None
            if not registration_cosines
            else sum(registration_cosines) / len(registration_cosines)
        ),
        "registration_magnitude_ratio_mean": (
            None
            if not registration_fits
            else sum(item["magnitude_ratio"] for item in registration_fits)
            / len(registration_fits)
        ),
        "registration_angular_error_median_degrees": (
            None
            if not registration_angles
            else sum(registration_angles) / len(registration_angles)
        ),
        "local_normalized_cross_correlation_mean": (
            None
            if not correspondence_values
            else sum(correspondence_values) / len(correspondence_values)
        ),
        "feature_correspondence_mean": (
            None if not feature_values else sum(feature_values) / len(feature_values)
        ),
    }


def _observed_regularizer_summary(
    restored: RestoredSubjectRun, edges: Tensor
) -> dict[str, Any]:
    """Evaluate motion regularizers at observed non-ED phases for retention diagnostics."""

    phases = [index for index in restored.protocol.observed_normalized_indices if index != 0]
    loss = restored.config["loss"]
    spatial_settings = loss.get("spatial", {})
    temporal_values = []
    spatial_values = []
    with torch.no_grad():
        for phase in phases:
            phase_time = torch.tensor(
                phase / restored.protocol.total_frames,
                device=restored.device,
                dtype=restored.deformation.control_nodes.dtype,
            )
            temporal_values.append(
                temporal_acceleration_loss(
                    restored.deformation.node_delta,
                    phase_time,
                    float(loss["temporal_step"]),
                )
            )
            spatial_values.append(
                spatial_motion_smoothness_loss(
                    restored.deformation.control_nodes,
                    restored.deformation.node_delta(phase_time)[..., :3],
                    edges.to(restored.device),
                    float(loss["spatial_sigma_mm"]),
                    reduction=str(spatial_settings.get("reduction", "weighted_sum")),
                    epsilon=float(spatial_settings.get("epsilon", 1e-8)),
                )
            )
    temporal = torch.stack(temporal_values).mean()
    spatial = torch.stack(spatial_values).mean()
    return {
        "phase_scope": phases,
        "temporal_loss": _float(temporal),
        "weighted_temporal_contribution": _float(float(loss["temporal_weight"]) * temporal),
        "spatial_reduction": str(spatial_settings.get("reduction", "weighted_sum")),
        "spatial_loss": _float(spatial),
        "weighted_spatial_contribution": _float(float(loss["spatial_weight"]) * spatial),
    }


def observed_correspondence_diagnostic(restored: RestoredSubjectRun) -> dict[str, Any]:
    """Compare canonical and learned alignment using observed non-ED phases only."""

    if restored.deformation.translation_mode != "node_fourier":
        return {
            "available": False,
            "reason": "translation-only correspondence requires node_fourier motion",
            "held_out_targets_accessed": False,
        }
    observed = ObservedPhaseDataset(restored.subject.volume, restored.protocol)
    roi = torch.as_tensor(restored.subject.ed_mask > 0, device=restored.device)
    auxiliary = translation_only_auxiliary_from_config(restored.config)
    correspondence = correspondence_from_config(restored.config, auxiliary)
    records = []
    with torch.no_grad():
        canonical_time = torch.zeros(
            (), device=restored.device, dtype=restored.deformation.control_nodes.dtype
        )
        canonical_prediction = translation_only_auxiliary_render(
            restored.deformation,
            restored.renderer,
            canonical_time,
            render_affine=restored.render_affine,
        )
        for index in observed.normalized_indices:
            if index == 0:
                continue
            sample = observed[index]
            time = torch.tensor(
                index / restored.protocol.total_frames,
                device=restored.device,
                dtype=restored.deformation.control_nodes.dtype,
            )
            deformed_prediction = translation_only_auxiliary_render(
                restored.deformation,
                restored.renderer,
                time,
                render_affine=restored.render_affine,
            )
            before = local_normalized_cross_correlation_loss(
                canonical_prediction,
                sample,
                observed,
                roi_mask=roi,
                window_size=correspondence.window_size,
                epsilon=correspondence.epsilon,
            )
            after = local_normalized_cross_correlation_loss(
                deformed_prediction,
                sample,
                observed,
                roi_mask=roi,
                window_size=correspondence.window_size,
                epsilon=correspondence.epsilon,
            )
            records.append(
                {
                    "normalized_phase_index": index,
                    "before_deformation_mean_correlation": _float(before.mean_correlation),
                    "after_deformation_mean_correlation": _float(after.mean_correlation),
                    "correlation_improvement": _float(
                        after.mean_correlation - before.mean_correlation
                    ),
                    "before_deformation_loss": _float(before.total),
                    "after_deformation_loss": _float(after.total),
                    "loss_improvement": _float(before.total - after.total),
                }
            )
    return {
        "available": True,
        "target_access_scope": "ObservedPhaseDataset_non_ed_only",
        "observed_normalized_indices": [
            index for index in observed.normalized_indices if index != 0
        ],
        "held_out_targets_accessed": False,
        "window_size": list(correspondence.window_size),
        "epsilon": correspondence.epsilon,
        "per_phase": records,
        "mean_correlation_improvement": sum(
            record["correlation_improvement"] for record in records
        )
        / len(records),
        "mean_loss_improvement": sum(record["loss_improvement"] for record in records)
        / len(records),
    }


def observed_feature_alignment_diagnostic(restored: RestoredSubjectRun) -> dict[str, Any]:
    """Compare canonical and learned feature alignment using observed non-ED phases only."""

    feature = _restored_feature(restored)
    if feature is None:
        return {
            "available": False,
            "reason": "frozen feature correspondence is disabled",
            "held_out_targets_accessed": False,
        }
    observed = ObservedPhaseDataset(restored.subject.volume, restored.protocol)
    roi = torch.as_tensor(restored.subject.ed_mask > 0, device=restored.device)
    records = []
    with torch.no_grad():
        canonical_time = torch.zeros(
            (), device=restored.device, dtype=restored.deformation.control_nodes.dtype
        )
        canonical_render = translation_only_auxiliary_render(
            restored.deformation,
            restored.renderer,
            canonical_time,
            render_affine=restored.render_affine,
        )
        canonical_features = feature.source_features(canonical_render)
        for index in observed.normalized_indices:
            if index == 0:
                continue
            sample = observed[index]
            target_features = feature.target_features(sample, observed)
            before = multiscale_cosine_feature_loss(
                canonical_features,
                target_features,
                roi_mask=roi,
                levels=feature.config.levels,
                level_weights=feature.config.level_weights,
                epsilon=feature.config.epsilon,
            )
            time = torch.tensor(
                index / restored.protocol.total_frames,
                device=restored.device,
                dtype=restored.deformation.control_nodes.dtype,
            )
            deformed_render = translation_only_auxiliary_render(
                restored.deformation,
                restored.renderer,
                time,
                render_affine=restored.render_affine,
            )
            after = feature.loss(deformed_render, sample, observed, roi_mask=roi)
            records.append(
                {
                    "normalized_phase_index": index,
                    "before_loss": _float(before.total),
                    "after_loss": _float(after.total),
                    "loss_improvement": _float(before.total - after.total),
                    "levels": {
                        level: {
                            "before_cosine_similarity": _float(
                                before.level_cosine_similarities[level]
                            ),
                            "after_cosine_similarity": _float(
                                after.level_cosine_similarities[level]
                            ),
                            "cosine_similarity_improvement": _float(
                                after.level_cosine_similarities[level]
                                - before.level_cosine_similarities[level]
                            ),
                            "before_loss": _float(before.level_losses[level]),
                            "after_loss": _float(after.level_losses[level]),
                            "loss_improvement": _float(
                                before.level_losses[level] - after.level_losses[level]
                            ),
                        }
                        for level in feature.config.levels
                    },
                }
            )
    return {
        "available": True,
        "target_access_scope": "ObservedPhaseDataset_non_ed_only",
        "observed_normalized_indices": [
            index for index in observed.normalized_indices if index != 0
        ],
        "held_out_targets_accessed": False,
        "artifact_hash": feature.artifact_manifest["artifact_hash"],
        "levels": list(feature.config.levels),
        "epsilon": feature.config.epsilon,
        "per_phase": records,
        "mean_loss_improvement": sum(record["loss_improvement"] for record in records)
        / len(records),
    }


def _validate_checkpoint_state(restored: RestoredSubjectRun, state: dict[str, Any]) -> None:
    if state.get("configuration_hash") != configuration_hash(restored.config):
        raise ValueError("Motion audit checkpoint configuration hash mismatch")
    if state.get("scale_mode", "unconstrained") != restored.deformation.scale_mode:
        raise ValueError("Motion audit checkpoint scale mode mismatch")
    if state.get("translation_mode", "shared_mlp") != restored.deformation.translation_mode:
        raise ValueError("Motion audit checkpoint translation mode mismatch")
    if state.get("protocol") != asdict(restored.protocol):
        raise ValueError("Motion audit checkpoint phase protocol mismatch")
    if state.get("subject_id") != restored.subject.metadata.subject_id:
        raise ValueError("Motion audit checkpoint subject mismatch")
    expected_feature_hash = (
        None
        if _restored_feature(restored) is None
        else _restored_feature(restored).artifact_manifest["artifact_hash"]
    )
    if state.get("feature_artifact_hash") != expected_feature_hash:
        raise ValueError("Motion audit feature artifact hash mismatch")
    expected_registration_hash = (
        None
        if _restored_registration(restored) is None
        else _restored_registration(restored).manifest_hash
    )
    if state.get("registration_manifest_hash") != expected_registration_hash:
        raise ValueError("Motion audit registration artifact hash mismatch")
    expected_initialization = (
        restored.config.get("model", {})
        .get("motion", {})
        .get("fourier_initialization", {"mode": "zero"})
    )
    checkpoint_initialization = state.get(
        "fourier_initialization",
        {"mode": "zero", "artifact": None, "stage1_source_run": None, "applied": False},
    )
    checkpoint_contract = {
        key: checkpoint_initialization.get(key)
        for key in ("mode", "artifact", "stage1_source_run")
    }
    expected_contract = {
        "mode": expected_initialization.get("mode", "zero"),
        "artifact": expected_initialization.get("artifact"),
        "stage1_source_run": expected_initialization.get("stage1_source_run"),
    }
    if checkpoint_contract != expected_contract:
        raise ValueError("Motion audit checkpoint Fourier initialization mismatch")
    if expected_contract["mode"] != "zero" and not checkpoint_initialization.get(
        "applied", False
    ):
        raise ValueError("Motion audit checkpoint predates required Fourier initialization")


def stage_wise_motion_evolution(restored: RestoredSubjectRun) -> dict[str, Any]:
    """Audit prescribed milestones from immutable checkpoints without resuming training."""

    stages = restored.config["optimization"]["stages"]
    schedule = StageSchedule(
        int(stages["canonical_ed_iterations"]),
        int(stages["motion_iterations"]),
        int(stages["joint_iterations"]),
    )
    milestones = stage_milestones(schedule)
    final_state = {
        name: value.detach().clone() for name, value in restored.deformation.state_dict().items()
    }
    records: dict[str, Any] = {}
    missing = []
    try:
        for name, completed_iterations in milestones.items():
            path = (
                restored.run_directory / "checkpoints" / "final.pt"
                if completed_iterations == schedule.total_iterations
                else restored.run_directory
                / "checkpoints"
                / f"iteration_{completed_iterations - 1:06d}.pt"
            )
            if not path.is_file():
                missing.append(
                    {
                        "milestone": name,
                        "completed_iterations": completed_iterations,
                        "expected_checkpoint": str(path),
                    }
                )
                continue
            state = torch.load(path, map_location=restored.device, weights_only=False)
            _validate_checkpoint_state(restored, state)
            restored.deformation.load_state_dict(state["deformation"])
            motion = observed_phase_motion(
                restored.deformation,
                restored.protocol.observed_normalized_indices,
                restored.protocol.total_frames,
            )
            records[name] = {
                "completed_iterations": completed_iterations,
                "checkpoint": str(path),
                "motion_summary": _aggregate_observed_motion(motion),
                "observed_phase_motion": motion,
                "observed_reconstruction": _observed_reconstruction(restored),
                "fourier_parameters": fourier_parameter_audit(restored.deformation),
                "observed_motion_regularizers": _observed_regularizer_summary(
                    restored,
                    state.get("regularizer_edges")
                    if state.get("regularizer_edges") is not None
                    else control_node_edges(
                        restored.deformation.control_nodes.detach(),
                        int(restored.config["model"]["node_neighbors"]),
                    ),
                ),
            }
    finally:
        restored.deformation.load_state_dict(final_state)
    initialization = (
        restored.config.get("model", {})
        .get("motion", {})
        .get("fourier_initialization", {"mode": "zero"})
    )
    retention: dict[str, Any] = {"available": False}
    if initialization.get("mode", "zero") != "zero" and "end_stage1" in records:
        initial = records["end_stage1"]
        records["initialized_stage2_start"] = initial
        initial_motion = initial["motion_summary"]["mean_control_node_translation_mm"]
        initial_fit = initial["observed_reconstruction"]
        values = {}
        for name, record in records.items():
            if name in {"end_stage1", "initialized_stage2_start"}:
                continue
            current_fit = record["observed_reconstruction"]
            current_motion = record["motion_summary"]["mean_control_node_translation_mm"]
            values[name] = {
                "magnitude_retention": (
                    current_motion / initial_motion if initial_motion > 0 else None
                ),
                "registration_endpoint_error_mean_mm": current_fit[
                    "registration_endpoint_error_mean_mm"
                ],
                "registration_endpoint_error_p95_mm": current_fit[
                    "registration_endpoint_error_p95_mm"
                ],
                "registration_endpoint_error_change_from_initialization_mm": (
                    current_fit["registration_endpoint_error_mean_mm"]
                    - initial_fit["registration_endpoint_error_mean_mm"]
                ),
                "registration_magnitude_ratio": current_fit[
                    "registration_magnitude_ratio_mean"
                ],
                "registration_vector_cosine_mean": current_fit[
                    "registration_vector_cosine_mean"
                ],
                "registration_angular_error_median_degrees": current_fit[
                    "registration_angular_error_median_degrees"
                ],
                "registration_magnitude_ratio_retention": (
                    current_fit["registration_magnitude_ratio_mean"]
                    / initial_fit["registration_magnitude_ratio_mean"]
                    if initial_fit["registration_magnitude_ratio_mean"]
                    else None
                ),
            }
        retention = {
            "available": True,
            "initialization_milestone": "initialized_stage2_start",
            "initial_mean_control_node_translation_mm": initial_motion,
            "initial_registration_endpoint_error_mean_mm": initial_fit[
                "registration_endpoint_error_mean_mm"
            ],
            "initial_registration_magnitude_ratio": initial_fit[
                "registration_magnitude_ratio_mean"
            ],
            "initial_registration_vector_cosine_mean": initial_fit[
                "registration_vector_cosine_mean"
            ],
            "initial_registration_angular_error_median_degrees": initial_fit[
                "registration_angular_error_median_degrees"
            ],
            "milestones": values,
            "automatic_threshold": False,
        }
    return {
        "milestones": records,
        "missing_milestones": missing,
        "motion_retention": retention,
    }


def motion_audit_run_identity(restored: RestoredSubjectRun) -> str:
    """Build a readable identity including controlled scientific modifiers."""

    run_key = f"{restored.deformation.translation_mode}__{restored.deformation.scale_mode}"
    if restored.deformation.translation_mode == "node_fourier":
        spatial = restored.config.get("loss", {}).get("spatial", {})
        reduction = spatial.get("reduction", "weighted_sum")
        initialization = (
            restored.config.get("model", {})
            .get("motion", {})
            .get("fourier_initialization", {})
            .get("mode", "zero")
        )
        run_key += f"__spatial_{reduction}__fourier_init_{initialization}"
    return run_key


def require_unique_motion_audit_identity(existing: dict[str, Any], run_key: str) -> None:
    """Reject only scientifically identical comparison identities."""

    if run_key in existing:
        raise ValueError(
            "Scientifically duplicate run configurations may not enter one audit: "
            f"{run_key}"
        )


def _gradient_l2(gradients: Iterable[Tensor | None]) -> float:
    squared = None
    for gradient in gradients:
        if gradient is None:
            continue
        value = gradient.detach().double().square().sum()
        squared = value if squared is None else squared + value
    return 0.0 if squared is None else float(squared.sqrt().cpu())


def _component_head_gradient(
    scalar: Tensor,
    output_weight: Tensor,
    output_bias: Tensor,
    *,
    retain_graph: bool,
    translation_enabled: bool = True,
) -> dict[str, float]:
    if not scalar.requires_grad:
        return {"translation_head": 0.0, "scale_head": 0.0}
    weight_gradient, bias_gradient = torch.autograd.grad(
        scalar,
        (output_weight, output_bias),
        retain_graph=retain_graph,
        allow_unused=True,
    )
    if weight_gradient is None or bias_gradient is None:
        return {"translation_head": 0.0, "scale_head": 0.0}
    return {
        "translation_head": (
            _gradient_l2((weight_gradient[:3], bias_gradient[:3]))
            if translation_enabled
            else 0.0
        ),
        "scale_head": _gradient_l2((weight_gradient[3:], bias_gradient[3:])),
    }


def _component_fourier_gradient(
    scalar: Tensor,
    deformation: PeriodicGaussianDeformation,
    *,
    retain_graph: bool,
) -> dict[str, Any]:
    sine = deformation.fourier_sine_coefficients
    cosine = deformation.fourier_cosine_coefficients
    if sine is None or cosine is None or not scalar.requires_grad:
        return {
            "sine": 0.0,
            "cosine": 0.0,
            "combined": 0.0,
            "per_harmonic": [],
        }
    sine_gradient, cosine_gradient = torch.autograd.grad(
        scalar,
        (sine, cosine),
        retain_graph=retain_graph,
        allow_unused=True,
    )
    per_harmonic = []
    for harmonic in range(sine.shape[1]):
        sine_slice = None if sine_gradient is None else sine_gradient[:, harmonic]
        cosine_slice = None if cosine_gradient is None else cosine_gradient[:, harmonic]
        per_harmonic.append(
            {
                "harmonic": harmonic + 1,
                "sine": _gradient_l2((sine_slice,)),
                "cosine": _gradient_l2((cosine_slice,)),
                "combined": _gradient_l2((sine_slice, cosine_slice)),
            }
        )
    return {
        "sine": _gradient_l2((sine_gradient,)),
        "cosine": _gradient_l2((cosine_gradient,)),
        "combined": _gradient_l2((sine_gradient, cosine_gradient)),
        "per_harmonic": per_harmonic,
    }


def _gradient_by_harmonic(gradient: Tensor | None) -> list[dict[str, float | int]]:
    if gradient is None:
        return []
    return [
        {"harmonic": harmonic + 1, "gradient_l2": _gradient_l2((gradient[:, harmonic],))}
        for harmonic in range(gradient.shape[1])
    ]


def _reconstruction_motion_gradient(
    scalar: Tensor, deformation: PeriodicGaussianDeformation
) -> dict[str, float]:
    node_fourier = deformation.translation_mode == "node_fourier"
    local = _component_head_gradient(
        scalar,
        deformation.motion_mlp.output.weight,
        deformation.motion_mlp.output.bias,
        retain_graph=True,
        translation_enabled=not node_fourier,
    )
    fourier = _component_fourier_gradient(scalar, deformation, retain_graph=True)
    return {
        "translation_gradient_l2": (
            fourier["combined"] if node_fourier else local["translation_head"]
        ),
        "scale_gradient_l2": local["scale_head"],
    }


def _motion_only_gradient_isolation(
    scalar: Tensor | None, deformation: PeriodicGaussianDeformation
) -> dict[str, float | bool]:
    if scalar is None:
        return {"available": False}
    dynamic_scale_parameters = tuple(deformation.motion_mlp.parameters())
    parameters = (
        deformation.fourier_sine_coefficients,
        deformation.fourier_cosine_coefficients,
        deformation.control_nodes,
        deformation.log_radius,
        *dynamic_scale_parameters,
        deformation.canonical.mu,
        deformation.canonical.log_scale,
        deformation.canonical.intensity,
        deformation.canonical.quaternion,
    )
    gradients = torch.autograd.grad(
        scalar,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )
    motion_count = len(dynamic_scale_parameters)
    return {
        "available": True,
        "fourier_sine_coefficients": _gradient_l2((gradients[0],)),
        "fourier_cosine_coefficients": _gradient_l2((gradients[1],)),
        "control_nodes": _gradient_l2((gradients[2],)),
        "node_log_radius": _gradient_l2((gradients[3],)),
        "dynamic_scale_parameters": _gradient_l2(gradients[4 : 4 + motion_count]),
        "canonical_means": _gradient_l2((gradients[4 + motion_count],)),
        "canonical_log_scales": _gradient_l2((gradients[5 + motion_count],)),
        "canonical_intensities": _gradient_l2((gradients[6 + motion_count],)),
        "canonical_rotations": _gradient_l2((gradients[7 + motion_count],)),
    }


def gradient_and_regularizer_audit(
    restored: RestoredSubjectRun,
    *,
    spatial_edges: Tensor | None = None,
    spatial_graph_source: str = "recomputed_from_audited_control_nodes",
) -> dict[str, Any]:
    """Recompute observed-only Stage-3 gradients without taking an optimizer step."""

    observed = ObservedPhaseDataset(restored.subject.volume, restored.protocol)
    phase_index = next((index for index in observed.normalized_indices if index != 0), 0)
    sample = observed[phase_index]
    deformation = restored.deformation
    time = torch.tensor(
        phase_index / restored.protocol.total_frames,
        device=restored.device,
        dtype=deformation.control_nodes.dtype,
    )
    dynamic = deformation(time)
    prediction = restored.renderer(
        dynamic.mu,
        dynamic.scale,
        dynamic.quaternion,
        dynamic.intensity,
        affine=restored.render_affine,
    ).volume
    roi = torch.as_tensor(restored.subject.ed_mask > 0, device=restored.device)
    weighting = reconstruction_weighting_from_config(
        restored.config,
        observed,
        roi,
        dtype=deformation.control_nodes.dtype,
    )
    reconstruction_metrics = reconstruction_loss(
        prediction,
        sample,
        observed,
        roi_mask=roi,
        l1_spatial_weight=None if weighting is None else weighting.weight,
    )
    reconstruction = reconstruction_metrics.total
    ordinary_reconstruction = reconstruction_metrics.ordinary_total
    auxiliary_config = translation_only_auxiliary_from_config(restored.config)
    correspondence_config = correspondence_from_config(restored.config, auxiliary_config)
    feature = _restored_feature(restored)
    feature_config = FeatureCorrespondenceConfig() if feature is None else feature.config
    auxiliary_prediction = (
        translation_only_auxiliary_render(
            deformation,
            restored.renderer,
            time,
            render_affine=restored.render_affine,
        )
        if deformation.translation_mode == "node_fourier"
        else None
    )
    auxiliary_reconstruction = (
        reconstruction_loss(
            auxiliary_prediction,
            sample,
            observed,
            roi_mask=roi,
        ).total
        if auxiliary_prediction is not None
        else None
    )
    weighted_auxiliary = (
        None
        if auxiliary_reconstruction is None
        else auxiliary_config.weight * auxiliary_reconstruction
    )
    correspondence_loss = (
        local_normalized_cross_correlation_loss(
            auxiliary_prediction,
            sample,
            observed,
            roi_mask=roi,
            window_size=correspondence_config.window_size,
            epsilon=correspondence_config.epsilon,
        ).total
        if auxiliary_prediction is not None and phase_index != 0
        else None
    )
    weighted_correspondence = (
        None
        if correspondence_loss is None
        else correspondence_config.weight * correspondence_loss
    )
    feature_metrics = (
        feature.loss(auxiliary_prediction, sample, observed, roi_mask=roi)
        if feature is not None and auxiliary_prediction is not None and phase_index != 0
        else None
    )
    feature_loss = None if feature_metrics is None else feature_metrics.total
    weighted_feature = (
        None if feature_loss is None else feature_config.weight * feature_loss
    )
    registration_config = _registration_config(restored.config)
    registration_fields = _restored_registration(restored)
    registration_target = (
        registration_fields.target_for_nodes(phase_index, deformation.control_nodes)
        if registration_config.enabled and registration_fields is not None and phase_index != 0
        else None
    )
    predicted_node_displacement = (
        deformation.node_fourier_translation(time)
        if registration_target is not None
        else None
    )
    registration_loss = (
        registration_displacement_loss(
            predicted_node_displacement,
            registration_target,
            beta_mm=registration_config.beta_mm,
        )
        if predicted_node_displacement is not None and registration_target is not None
        else None
    )
    weighted_registration = (
        None
        if registration_loss is None
        else registration_config.weight * registration_loss
    )
    combined_reconstruction = reconstruction
    if auxiliary_config.enabled and weighted_auxiliary is not None:
        combined_reconstruction = combined_reconstruction + weighted_auxiliary
    if correspondence_config.enabled and weighted_correspondence is not None:
        combined_reconstruction = combined_reconstruction + weighted_correspondence
    if feature_config.enabled and weighted_feature is not None:
        combined_reconstruction = combined_reconstruction + weighted_feature
    if registration_config.enabled and weighted_registration is not None:
        combined_reconstruction = combined_reconstruction + weighted_registration
    temporal = temporal_acceleration_loss(
        deformation.node_delta, time, float(restored.config["loss"]["temporal_step"])
    )
    edges = (
        control_node_edges(
            deformation.control_nodes.detach(), int(restored.config["model"]["node_neighbors"])
        )
        if spatial_edges is None
        else spatial_edges.to(device=restored.device, dtype=torch.long)
    )
    spatial = spatial_motion_smoothness_loss(
        deformation.control_nodes,
        deformation.node_delta(time)[..., :3],
        edges,
        float(restored.config["loss"]["spatial_sigma_mm"]),
        reduction=str(
            restored.config["loss"].get("spatial", {}).get("reduction", "weighted_sum")
        ),
        epsilon=float(restored.config["loss"].get("spatial", {}).get("epsilon", 1e-8)),
    )
    spatial_settings = restored.config["loss"].get("spatial", {})
    spatial_reduction = str(spatial_settings.get("reduction", "weighted_sum"))
    spatial_epsilon = float(spatial_settings.get("epsilon", 1e-8))
    edge_first, edge_second = edges[:, 0], edges[:, 1]
    edge_squared_distance = (
        deformation.control_nodes[edge_first] - deformation.control_nodes[edge_second]
    ).square().sum(-1)
    edge_weights = torch.exp(
        -edge_squared_distance
        / (2 * float(restored.config["loss"]["spatial_sigma_mm"]) ** 2)
    )
    spatial_weight_sum = edge_weights.sum()
    spatial_weighted_sum = spatial_motion_smoothness_loss(
        deformation.control_nodes,
        deformation.node_delta(time)[..., :3],
        edges,
        float(restored.config["loss"]["spatial_sigma_mm"]),
        reduction="weighted_sum",
        epsilon=spatial_epsilon,
    )
    spatial_weighted_mean = spatial_weighted_sum / (spatial_weight_sum + spatial_epsilon)
    delta_log_scale = dynamic.log_scale - deformation.canonical.log_scale
    incompressibility = myocardial_incompressibility_loss(
        delta_log_scale, deformation.canonical.semantic_label
    )
    scale = scale_regularization_loss(delta_log_scale)
    weights = restored.config["loss"]
    weighted_tensors = {
        "reconstruction": combined_reconstruction,
        "temporal": float(weights["temporal_weight"]) * temporal,
        "spatial": float(weights["spatial_weight"]) * spatial,
        "incompressibility": float(weights["incompressibility_weight"]) * incompressibility,
        "scale": float(weights["scale_weight"]) * scale,
    }
    unweighted_tensors = {
        "reconstruction": combined_reconstruction,
        "temporal": temporal,
        "spatial": spatial,
        "incompressibility": incompressibility,
        "scale": scale,
    }
    loss_weights = LossWeights(
        temporal=float(weights["temporal_weight"]),
        spatial=float(weights["spatial_weight"]),
        incompressibility=float(weights["incompressibility_weight"]),
        scale=float(weights["scale_weight"]),
    )
    losses = total_objective(
        reconstruction,
        temporal,
        spatial,
        incompressibility,
        scale,
        loss_weights,
    )
    expected_loss_total = losses.total
    if auxiliary_config.enabled and weighted_auxiliary is not None:
        expected_loss_total = expected_loss_total + weighted_auxiliary
    if correspondence_config.enabled and weighted_correspondence is not None:
        expected_loss_total = expected_loss_total + weighted_correspondence
    if feature_config.enabled and weighted_feature is not None:
        expected_loss_total = expected_loss_total + weighted_feature
    if registration_config.enabled and weighted_registration is not None:
        expected_loss_total = expected_loss_total + weighted_registration
    # ``RestoredSubjectRun`` intentionally has no optimizer. Use the same float32 addition order
    # as the trainer rather than regrouping the weighted components; regrouping can differ by one
    # ULP even though the mathematical expression is identical.
    total = expected_loss_total
    named_parameters = [
        (f"local.{name}", parameter)
        for name, parameter in deformation.motion_mlp.named_parameters()
    ]
    if deformation.global_motion_mlp is not None:
        named_parameters.extend(
            (f"global.{name}", parameter)
            for name, parameter in deformation.global_motion_mlp.named_parameters()
        )
    if deformation.node_embeddings is not None:
        named_parameters.append(("node_embeddings", deformation.node_embeddings))
    if deformation.fourier_sine_coefficients is not None:
        named_parameters.append(("fourier.sine", deformation.fourier_sine_coefficients))
    if deformation.fourier_cosine_coefficients is not None:
        named_parameters.append(("fourier.cosine", deformation.fourier_cosine_coefficients))
    parameters = [parameter for _, parameter in named_parameters]
    canonical_parameters = [deformation.canonical.mu, deformation.canonical.log_scale]
    gradients = torch.autograd.grad(
        total,
        (*parameters, *canonical_parameters),
        retain_graph=True,
        allow_unused=True,
    )
    parameter_gradients = dict(
        zip((name for name, _ in named_parameters), gradients[: len(parameters)], strict=True)
    )
    output_weight_gradient = parameter_gradients["local.output.weight"]
    output_bias_gradient = parameter_gradients["local.output.bias"]
    if output_weight_gradient is None or output_bias_gradient is None:
        raise RuntimeError("Motion output head unexpectedly received no total-objective gradient")
    earlier = [
        parameter_gradients[name]
        for name, _ in named_parameters
        if name.startswith("local.hidden.")
    ]
    earlier_global = [
        parameter_gradients[name]
        for name, _ in named_parameters
        if name.startswith("global.hidden.")
    ]
    global_output_gradient = (
        (
            parameter_gradients["global.output.weight"],
            parameter_gradients["global.output.bias"],
        )
        if deformation.global_motion_mlp is not None
        else (None, None)
    )
    component_gradients = {}
    node_fourier = deformation.translation_mode == "node_fourier"
    for name, scalar in weighted_tensors.items():
        local = _component_head_gradient(
            scalar,
            deformation.motion_mlp.output.weight,
            deformation.motion_mlp.output.bias,
            retain_graph=True,
            translation_enabled=not node_fourier,
        )
        global_branch = (
            _component_head_gradient(
                scalar,
                deformation.global_motion_mlp.output.weight,
                deformation.global_motion_mlp.output.bias,
                retain_graph=True,
            )
            if deformation.global_motion_mlp is not None
            else {"translation_head": 0.0, "scale_head": 0.0}
        )
        fourier = _component_fourier_gradient(scalar, deformation, retain_graph=True)
        component_gradients[name] = {
            "local_translation_head": (
                fourier["combined"] if node_fourier else local["translation_head"]
            ),
            "local_scale_head": local["scale_head"],
            "global_translation_head": global_branch["translation_head"],
            "fourier_sine_coefficients": fourier["sine"],
            "fourier_cosine_coefficients": fourier["cosine"],
            "fourier_coefficients_by_harmonic": fourier["per_harmonic"],
        }
    primary_gradients = _reconstruction_motion_gradient(reconstruction, deformation)
    auxiliary_gradients = (
        None
        if auxiliary_reconstruction is None
        else _reconstruction_motion_gradient(auxiliary_reconstruction, deformation)
    )
    weighted_auxiliary_gradients = (
        None
        if weighted_auxiliary is None
        else _reconstruction_motion_gradient(weighted_auxiliary, deformation)
    )
    correspondence_gradients = (
        None
        if correspondence_loss is None
        else _reconstruction_motion_gradient(correspondence_loss, deformation)
    )
    weighted_correspondence_gradients = (
        None
        if weighted_correspondence is None
        else _reconstruction_motion_gradient(weighted_correspondence, deformation)
    )
    feature_gradients = (
        None
        if feature_loss is None
        else _reconstruction_motion_gradient(feature_loss, deformation)
    )
    weighted_feature_gradients = (
        None
        if weighted_feature is None
        else _reconstruction_motion_gradient(weighted_feature, deformation)
    )
    registration_gradients = (
        None
        if registration_loss is None
        else _reconstruction_motion_gradient(registration_loss, deformation)
    )
    weighted_registration_gradients = (
        None
        if weighted_registration is None
        else _reconstruction_motion_gradient(weighted_registration, deformation)
    )
    registration_fourier_gradients = (
        None
        if registration_loss is None
        else _component_fourier_gradient(registration_loss, deformation, retain_graph=True)
    )
    weighted_registration_fourier_gradients = (
        None
        if weighted_registration is None
        else _component_fourier_gradient(weighted_registration, deformation, retain_graph=True)
    )
    combined_reconstruction_gradients = _reconstruction_motion_gradient(
        combined_reconstruction, deformation
    )
    ordinary_local = _component_head_gradient(
        ordinary_reconstruction,
        deformation.motion_mlp.output.weight,
        deformation.motion_mlp.output.bias,
        retain_graph=True,
        translation_enabled=not node_fourier,
    )
    ordinary_fourier = _component_fourier_gradient(
        ordinary_reconstruction, deformation, retain_graph=True
    )
    weighted_primary_gradients = _reconstruction_motion_gradient(reconstruction, deformation)
    ordinary_translation_gradient = (
        ordinary_fourier["combined"]
        if node_fourier
        else ordinary_local["translation_head"]
    )
    ordinary_scale_gradient = ordinary_local["scale_head"]

    def safe_ratio(numerator: float, denominator: float) -> float | None:
        return (
            numerator / denominator
            if denominator > torch.finfo(deformation.control_nodes.dtype).eps
            else None
        )
    reconstruction_head = component_gradients["reconstruction"]["local_translation_head"]
    regularizer_head = math.sqrt(
        sum(
            component_gradients[name]["local_translation_head"] ** 2
            for name in ("temporal", "spatial", "incompressibility", "scale")
        )
    )
    global_weight_gradient, global_bias_gradient = global_output_gradient
    sine_gradient = parameter_gradients.get("fourier.sine")
    cosine_gradient = parameter_gradients.get("fourier.cosine")
    translation_output_gradient = (
        (sine_gradient, cosine_gradient)
        if node_fourier
        else (output_weight_gradient[:3], output_bias_gradient[:3])
    )
    auxiliary_isolation = _motion_only_gradient_isolation(
        auxiliary_reconstruction, deformation
    )
    correspondence_isolation = _motion_only_gradient_isolation(
        correspondence_loss, deformation
    )
    feature_isolation = _motion_only_gradient_isolation(feature_loss, deformation)
    registration_isolation = _motion_only_gradient_isolation(registration_loss, deformation)
    if feature is not None:
        feature_isolation = {
            **feature_isolation,
            "encoder_parameters": 0.0,
            "encoder_parameters_frozen": all(
                not parameter.requires_grad and parameter.grad is None
                for parameter in feature.encoder.parameters()
            ),
            "decoder_in_sparsecardiogs_optimizer": False,
        }
    return {
        "target_access_scope": "ObservedPhaseDataset_only",
        "observed_normalized_phase_index": phase_index,
        "normalized_time": phase_index / restored.protocol.total_frames,
        "optimizer_step_performed": False,
        "spatial_regularizer_graph_source": spatial_graph_source,
        "parameter_gradient_l2": {
            "translation_output_head": _gradient_l2(translation_output_gradient),
            "translation_output_weight_row_norms": (
                []
                if node_fourier
                else [_gradient_l2((output_weight_gradient[index],)) for index in range(3)]
            ),
            "translation_output_bias_row_absolute_gradients": (
                []
                if node_fourier
                else [
                    abs(float(output_bias_gradient[index].detach().cpu())) for index in range(3)
                ]
            ),
            "scale_output_head": _gradient_l2(
                (output_weight_gradient[3:], output_bias_gradient[3:])
            ),
            "scale_output_weight_row_norms": [
                _gradient_l2((output_weight_gradient[index],)) for index in range(3, 6)
            ],
            "scale_output_bias_row_absolute_gradients": [
                abs(float(output_bias_gradient[index].detach().cpu())) for index in range(3, 6)
            ],
            "earlier_motion_mlp_layers": _gradient_l2(earlier),
            "global_translation_output_head": _gradient_l2(
                (global_weight_gradient, global_bias_gradient)
            ),
            "earlier_global_mlp_layers": _gradient_l2(earlier_global),
            "node_embeddings": _gradient_l2((parameter_gradients.get("node_embeddings"),)),
            "fourier_sine_coefficients": _gradient_l2((sine_gradient,)),
            "fourier_cosine_coefficients": _gradient_l2((cosine_gradient,)),
            "fourier_sine_by_harmonic": _gradient_by_harmonic(sine_gradient),
            "fourier_cosine_by_harmonic": _gradient_by_harmonic(cosine_gradient),
            "canonical_means": _gradient_l2((gradients[-2],)),
            "canonical_scales_log_parameter": _gradient_l2((gradients[-1],)),
        },
        "regularizer_contributions": {
            "spatial_reduction": {
                "mode": spatial_reduction,
                "epsilon": spatial_epsilon,
                "raw_selected_loss": _float(spatial),
                "raw_weighted_sum_loss": _float(spatial_weighted_sum),
                "normalized_weighted_mean_loss": _float(spatial_weighted_mean),
                "sum_edge_weights": _float(spatial_weight_sum),
                "weighted_spatial_contribution": _float(
                    float(weights["spatial_weight"]) * spatial
                ),
                "weighted_spatial_fourier_gradient_l2": component_gradients["spatial"][
                    "local_translation_head"
                ],
            },
            "unweighted": {name: _float(value) for name, value in unweighted_tensors.items()},
            "weighted": {name: _float(value) for name, value in weighted_tensors.items()},
            "translation_head_weighted_gradient_l2": component_gradients,
            "combined_regularizer_translation_head_gradient_l2": regularizer_head,
            "reconstruction_translation_head_gradient_l2": reconstruction_head,
            "regularizer_to_reconstruction_translation_gradient_ratio": (
                regularizer_head / reconstruction_head
                if reconstruction_head > torch.finfo(deformation.control_nodes.dtype).eps
                else None
            ),
            "regularization_comparable_or_larger": regularizer_head >= reconstruction_head,
        },
        "translation_only_auxiliary": {
            "enabled_during_training": auxiliary_config.enabled,
            "weight": auxiliary_config.weight,
            "gradient_scope": auxiliary_config.gradient_scope,
            "primary_reconstruction": _float(reconstruction),
            "auxiliary_reconstruction": (
                None
                if auxiliary_reconstruction is None
                else _float(auxiliary_reconstruction)
            ),
            "weighted_auxiliary_reconstruction_contribution": (
                None if weighted_auxiliary is None else _float(weighted_auxiliary)
            ),
            "primary_translation_gradient_l2": primary_gradients[
                "translation_gradient_l2"
            ],
            "auxiliary_translation_gradient_l2_before_weight": (
                None
                if auxiliary_gradients is None
                else auxiliary_gradients["translation_gradient_l2"]
            ),
            "weighted_auxiliary_translation_gradient_l2": (
                None
                if weighted_auxiliary_gradients is None
                else weighted_auxiliary_gradients["translation_gradient_l2"]
            ),
            "combined_reconstruction_translation_gradient_l2": (
                combined_reconstruction_gradients["translation_gradient_l2"]
            ),
            "primary_scale_gradient_l2": primary_gradients["scale_gradient_l2"],
            "auxiliary_scale_gradient_l2": (
                None
                if auxiliary_gradients is None
                else auxiliary_gradients["scale_gradient_l2"]
            ),
            "combined_reconstruction_scale_gradient_l2": (
                combined_reconstruction_gradients["scale_gradient_l2"]
            ),
            "auxiliary_to_primary_translation_gradient_ratio": (
                None
                if auxiliary_gradients is None
                else safe_ratio(
                    auxiliary_gradients["translation_gradient_l2"],
                    primary_gradients["translation_gradient_l2"],
                )
            ),
            "combined_translation_to_scale_gradient_ratio": safe_ratio(
                combined_reconstruction_gradients["translation_gradient_l2"],
                combined_reconstruction_gradients["scale_gradient_l2"],
            ),
            "regularizer_to_combined_reconstruction_translation_gradient_ratio": safe_ratio(
                regularizer_head,
                combined_reconstruction_gradients["translation_gradient_l2"],
            ),
            "gradient_isolation": auxiliary_isolation,
        },
        "correspondence": {
            "enabled_during_training": correspondence_config.enabled,
            "mode": correspondence_config.mode,
            "weight": correspondence_config.weight,
            "window_size": list(correspondence_config.window_size),
            "epsilon": correspondence_config.epsilon,
            "gradient_scope": correspondence_config.gradient_scope,
            "exclude_ed": correspondence_config.exclude_ed,
            "render_source": correspondence_config.render_source,
            "raw_loss": (
                None if correspondence_loss is None else _float(correspondence_loss)
            ),
            "weighted_contribution": (
                None if weighted_correspondence is None else _float(weighted_correspondence)
            ),
            "raw_translation_gradient_l2": (
                None
                if correspondence_gradients is None
                else correspondence_gradients["translation_gradient_l2"]
            ),
            "weighted_translation_gradient_l2": (
                None
                if weighted_correspondence_gradients is None
                else weighted_correspondence_gradients["translation_gradient_l2"]
            ),
            "dynamic_scale_gradient_l2": (
                None
                if correspondence_gradients is None
                else correspondence_gradients["scale_gradient_l2"]
            ),
            "combined_reconstruction_correspondence_translation_gradient_l2": (
                combined_reconstruction_gradients["translation_gradient_l2"]
            ),
            "combined_scale_gradient_l2": combined_reconstruction_gradients[
                "scale_gradient_l2"
            ],
            "combined_translation_to_scale_gradient_ratio": safe_ratio(
                combined_reconstruction_gradients["translation_gradient_l2"],
                combined_reconstruction_gradients["scale_gradient_l2"],
            ),
            "regularizer_to_combined_translation_gradient_ratio": safe_ratio(
                regularizer_head,
                combined_reconstruction_gradients["translation_gradient_l2"],
            ),
            "gradient_isolation": correspondence_isolation,
        },
        "feature_correspondence": {
            "enabled_during_training": feature_config.enabled,
            "mode": feature_config.mode,
            "weight": feature_config.weight,
            "levels": list(feature_config.levels),
            "level_weights": list(feature_config.level_weights),
            "epsilon": feature_config.epsilon,
            "gradient_scope": feature_config.gradient_scope,
            "exclude_ed": feature_config.exclude_ed,
            "render_source": feature_config.render_source,
            "artifact_path": feature_config.encoder_artifact,
            "artifact_hash": (
                None if feature is None else feature.artifact_manifest["artifact_hash"]
            ),
            "raw_level_losses": (
                None
                if feature_metrics is None
                else {
                    level: _float(value)
                    for level, value in feature_metrics.level_losses.items()
                }
            ),
            "raw_level_cosine_similarities": (
                None
                if feature_metrics is None
                else {
                    level: _float(value)
                    for level, value in feature_metrics.level_cosine_similarities.items()
                }
            ),
            "raw_loss": None if feature_loss is None else _float(feature_loss),
            "weighted_contribution": (
                None if weighted_feature is None else _float(weighted_feature)
            ),
            "raw_translation_gradient_l2": (
                None
                if feature_gradients is None
                else feature_gradients["translation_gradient_l2"]
            ),
            "weighted_translation_gradient_l2": (
                None
                if weighted_feature_gradients is None
                else weighted_feature_gradients["translation_gradient_l2"]
            ),
            "dynamic_scale_gradient_l2": (
                None
                if feature_gradients is None
                else feature_gradients["scale_gradient_l2"]
            ),
            "encoder_parameter_gradient_l2": 0.0 if feature is not None else None,
            "combined_translation_gradient_l2": combined_reconstruction_gradients[
                "translation_gradient_l2"
            ],
            "combined_scale_gradient_l2": combined_reconstruction_gradients[
                "scale_gradient_l2"
            ],
            "combined_translation_to_scale_gradient_ratio": safe_ratio(
                combined_reconstruction_gradients["translation_gradient_l2"],
                combined_reconstruction_gradients["scale_gradient_l2"],
            ),
            "regularizer_to_combined_translation_gradient_ratio": safe_ratio(
                regularizer_head,
                combined_reconstruction_gradients["translation_gradient_l2"],
            ),
            "gradient_isolation": feature_isolation,
        },
        "registration_displacement": {
            "enabled_during_training": registration_config.enabled,
            "mode": registration_config.mode,
            "weight": registration_config.weight,
            "beta_mm": registration_config.beta_mm,
            "artifact_path": registration_config.artifact,
            "manifest_hash": (
                None if registration_fields is None else registration_fields.manifest_hash
            ),
            "source_phase": (
                None
                if registration_fields is None
                else registration_fields.manifest["source_phase"]
            ),
            "target_phases": (
                []
                if registration_fields is None
                else registration_fields.manifest["target_observed_phases"]
            ),
            "coordinate_contract": (
                None
                if registration_fields is None
                else registration_fields.manifest["coordinate_contract"]
            ),
            "field_hashes": (
                {}
                if registration_fields is None
                else {
                    phase: record["displacement_sha256"]
                    for phase, record in registration_fields.manifest["fields"].items()
                }
            ),
            "raw_loss": None if registration_loss is None else _float(registration_loss),
            "weighted_contribution": (
                None if weighted_registration is None else _float(weighted_registration)
            ),
            "fit": (
                None
                if predicted_node_displacement is None or registration_target is None
                else displacement_fit_metrics(predicted_node_displacement, registration_target)
            ),
            "raw_translation_gradient_l2": (
                None
                if registration_gradients is None
                else registration_gradients["translation_gradient_l2"]
            ),
            "raw_fourier_sine_gradient_l2": (
                None
                if registration_fourier_gradients is None
                else registration_fourier_gradients["sine"]
            ),
            "raw_fourier_cosine_gradient_l2": (
                None
                if registration_fourier_gradients is None
                else registration_fourier_gradients["cosine"]
            ),
            "weighted_translation_gradient_l2": (
                None
                if weighted_registration_gradients is None
                else weighted_registration_gradients["translation_gradient_l2"]
            ),
            "weighted_fourier_sine_gradient_l2": (
                None
                if weighted_registration_fourier_gradients is None
                else weighted_registration_fourier_gradients["sine"]
            ),
            "weighted_fourier_cosine_gradient_l2": (
                None
                if weighted_registration_fourier_gradients is None
                else weighted_registration_fourier_gradients["cosine"]
            ),
            "dynamic_scale_gradient_l2": (
                None
                if registration_gradients is None
                else registration_gradients["scale_gradient_l2"]
            ),
            "combined_translation_gradient_l2": (
                combined_reconstruction_gradients["translation_gradient_l2"]
            ),
            "combined_scale_gradient_l2": combined_reconstruction_gradients[
                "scale_gradient_l2"
            ],
            "combined_translation_to_scale_gradient_ratio": safe_ratio(
                combined_reconstruction_gradients["translation_gradient_l2"],
                combined_reconstruction_gradients["scale_gradient_l2"],
            ),
            "regularizer_to_combined_translation_gradient_ratio": safe_ratio(
                regularizer_head,
                combined_reconstruction_gradients["translation_gradient_l2"],
            ),
            "gradient_isolation": registration_isolation,
        },
        "reconstruction_weighting_comparison": {
            "enabled": weighting is not None,
            "ordinary_reconstruction": _float(ordinary_reconstruction),
            "weighted_reconstruction": _float(reconstruction),
            "ordinary_translation_gradient_l2": ordinary_translation_gradient,
            "weighted_translation_gradient_l2": weighted_primary_gradients[
                "translation_gradient_l2"
            ],
            "ordinary_scale_gradient_l2": ordinary_scale_gradient,
            "weighted_scale_gradient_l2": weighted_primary_gradients["scale_gradient_l2"],
            "weighted_to_ordinary_translation_gradient_ratio": safe_ratio(
                weighted_primary_gradients["translation_gradient_l2"],
                ordinary_translation_gradient,
            ),
            "weighted_to_ordinary_scale_gradient_ratio": safe_ratio(
                weighted_primary_gradients["scale_gradient_l2"],
                ordinary_scale_gradient,
            ),
            "ordinary_scale_to_translation_gradient_ratio": safe_ratio(
                ordinary_scale_gradient,
                ordinary_translation_gradient,
            ),
            "weighted_scale_to_translation_gradient_ratio": safe_ratio(
                weighted_primary_gradients["scale_gradient_l2"],
                weighted_primary_gradients["translation_gradient_l2"],
            ),
            "ordinary_translation_to_scale_gradient_ratio": safe_ratio(
                ordinary_translation_gradient,
                ordinary_scale_gradient,
            ),
            "weighted_translation_to_scale_gradient_ratio": safe_ratio(
                weighted_primary_gradients["translation_gradient_l2"],
                weighted_primary_gradients["scale_gradient_l2"],
            ),
        },
        "total_objective_value": _float(total),
        "loss_api_total_consistency_error": _float((expected_loss_total - total).abs()),
    }


def logged_stage3_regularizer_contributions(restored: RestoredSubjectRun) -> dict[str, Any]:
    """Summarize exact unweighted values appended by actual Stage-3 training steps."""

    log_path = restored.run_directory / "training.jsonl"
    if not log_path.is_file():
        return {"available": False, "reason": "training.jsonl is missing"}
    records = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    stage3 = [record for record in records if record.get("stage") == "stage3_joint"]
    if not stage3:
        return {"available": False, "reason": "run contains no Stage-3 log records"}
    weights = restored.config["loss"]
    multipliers = {
        "reconstruction": 1.0,
        "temporal": float(weights["temporal_weight"]),
        "spatial": float(weights["spatial_weight"]),
        "incompressibility": float(weights["incompressibility_weight"]),
        "scale": float(weights["scale_weight"]),
    }
    components = tuple(multipliers)
    unweighted_mean = {
        name: sum(float(record[name]) for record in stage3) / len(stage3) for name in components
    }
    last = stage3[-1]
    auxiliary_records = [
        record for record in stage3 if "auxiliary_reconstruction" in record
    ]
    correspondence_records = [record for record in stage3 if "correspondence" in record]
    feature_records = [
        record for record in stage3 if "feature_correspondence" in record
    ]
    registration_records = [
        record for record in stage3 if "registration_displacement" in record
    ]
    return {
        "available": True,
        "source": str(log_path),
        "record_count": len(stage3),
        "target_scope": "actual sampled observed training phases",
        "regularizer_time_scope": "actual independently sampled continuous Stage-3 times",
        "unweighted_mean": unweighted_mean,
        "weighted_mean": {
            name: value * multipliers[name] for name, value in unweighted_mean.items()
        },
        "translation_only_auxiliary": (
            {"enabled": False}
            if not auxiliary_records
            else {
                "enabled": True,
                "mean_unweighted": sum(
                    float(record["auxiliary_reconstruction"])
                    for record in auxiliary_records
                )
                / len(auxiliary_records),
                "mean_weighted": sum(
                    float(record["weighted_auxiliary_reconstruction"])
                    for record in auxiliary_records
                )
                / len(auxiliary_records),
            }
        ),
        "correspondence": (
            {"enabled": False}
            if not correspondence_records
            else {
                "enabled": True,
                "eligible_record_count": len(correspondence_records),
                "mean_unweighted": sum(
                    float(record["correspondence"]) for record in correspondence_records
                )
                / len(correspondence_records),
                "mean_weighted": sum(
                    float(record["weighted_correspondence"])
                    for record in correspondence_records
                )
                / len(correspondence_records),
            }
        ),
        "feature_correspondence": (
            {"enabled": False}
            if not feature_records
            else {
                "enabled": True,
                "eligible_record_count": len(feature_records),
                "mean_unweighted": sum(
                    float(record["feature_correspondence"])
                    for record in feature_records
                )
                / len(feature_records),
                "mean_weighted": sum(
                    float(record["weighted_feature_correspondence"])
                    for record in feature_records
                )
                / len(feature_records),
                "mean_by_level": {
                    level: sum(
                        float(record[f"feature_correspondence_{level.lower()}"])
                        for record in feature_records
                    )
                    / len(feature_records)
                    for level in ("F1", "F2", "F3")
                },
            }
        ),
        "registration_displacement": (
            {"enabled": False}
            if not registration_records
            else {
                "enabled": True,
                "eligible_record_count": len(registration_records),
                "mean_unweighted": sum(
                    float(record["registration_displacement"])
                    for record in registration_records
                )
                / len(registration_records),
                "mean_weighted": sum(
                    float(record["weighted_registration_displacement"])
                    for record in registration_records
                )
                / len(registration_records),
            }
        ),
        "last_record": {
            "iteration": int(last["iteration"]),
            "phase_index": int(last["phase_index"]),
            "regularizer_time": last["regularizer_time"],
            "unweighted": {name: float(last[name]) for name in components},
            "weighted": {name: float(last[name]) * multipliers[name] for name in components},
        },
    }


def classify_motion_failure(
    runs: dict[str, dict[str, Any]],
) -> tuple[str, list[str], dict[str, Any]]:
    """Apply explicit observed-only criteria; hidden phases never enter this classifier."""

    if not runs:
        raise ValueError("At least one run audit is required")
    collapse_modes = []
    small_gradient_modes = []
    dominant_modes = []
    conditioning_modes = []
    for mode, audit in runs.items():
        phase_records = [
            record
            for record in audit["observed_phase_motion"]
            if record["normalized_phase_index"] != 0
        ] or audit["observed_phase_motion"]
        collapsed_phases = 0
        for record in phase_records:
            nodes = record["control_nodes"]
            rms = nodes["magnitude_mm"]["rms"]
            residual_rms = math.sqrt(
                nodes["mean_centered_displacement"]["mean_squared_magnitude_mm2"]
            )
            residual_ratio = residual_rms / rms if rms > 1e-12 else 0.0
            directional = (
                nodes["mean_pairwise_cosine_similarity"] >= 0.8
                or nodes["fraction_within_15_degrees_of_global_mean"] >= 0.75
            )
            if residual_ratio <= 0.25 and directional:
                collapsed_phases += 1
        if collapsed_phases >= math.ceil(len(phase_records) / 2):
            collapse_modes.append(mode)
        gradient = audit["gradient_audit"]
        reconstruction_gradient = gradient["regularizer_contributions"][
            "reconstruction_translation_head_gradient_l2"
        ]
        if reconstruction_gradient <= 1e-10:
            small_gradient_modes.append(mode)
        if gradient["regularizer_contributions"]["regularization_comparable_or_larger"]:
            dominant_modes.append(mode)
        input_audit = audit["motion_mlp_input_audit"]
        normalized_min = input_audit["normalized_coordinate_min_xyz"]
        normalized_max = input_audit["normalized_coordinate_max_xyz"]
        spans = [upper - lower for lower, upper in zip(normalized_min, normalized_max, strict=True)]
        if input_audit.get("translation_uses_shared_mlp", True) and (
            input_audit["raw_physical_mm_coordinates_supplied_directly"]
            or max(abs(value) for value in (*normalized_min, *normalized_max)) > 1.25
            or min(spans) < 0.25
        ):
            conditioning_modes.append(mode)
    majority = math.ceil(len(runs) / 2)
    if len(collapse_modes) >= majority:
        classification = "MOTION_GLOBAL_TRANSLATION_COLLAPSE"
    elif len(small_gradient_modes) >= majority:
        classification = "MOTION_GRADIENT_TOO_SMALL"
    elif len(dominant_modes) >= majority:
        classification = "MOTION_REGULARIZATION_DOMINANT"
    elif len(conditioning_modes) >= majority:
        classification = "MOTION_INPUT_CONDITIONING_SUSPECT"
    else:
        classification = "NO_SINGLE_MOTION_FAILURE_IDENTIFIED"
    warnings = [
        *(f"GLOBAL_TRANSLATION_PATTERN:{mode}" for mode in collapse_modes),
        *(f"RECONSTRUCTION_TRANSLATION_GRADIENT_TOO_SMALL:{mode}" for mode in small_gradient_modes),
        *(
            f"REGULARIZATION_TRANSLATION_GRADIENT_COMPARABLE_OR_LARGER:{mode}"
            for mode in dominant_modes
        ),
        *(f"MOTION_INPUT_RANGE_SUSPECT:{mode}" for mode in conditioning_modes),
    ]
    evidence = {
        "classification_uses_hidden_phases": False,
        "global_translation_criterion": (
            "At least half of observed non-ED phases have mean-centered displacement RMS / "
            "total RMS <= 0.25 and cosine similarity >= 0.8 or >=75% of nodes within 15 degrees"
        ),
        "gradient_too_small_criterion": (
            "observed reconstruction translation-head gradient <= 1e-10"
        ),
        "regularization_dominant_criterion": (
            "combined weighted regularizer translation-head gradient >= reconstruction "
            "translation-head gradient"
        ),
        "input_conditioning_criterion": (
            "raw millimetres supplied directly, normalized magnitude >1.25, or an axis span <0.25"
        ),
        "modes_with_global_translation_pattern": collapse_modes,
        "modes_with_small_reconstruction_gradient": small_gradient_modes,
        "modes_with_regularization_comparable_or_larger": dominant_modes,
        "modes_with_suspect_input_range": conditioning_modes,
    }
    return classification, warnings, evidence


def _run_audit(restored: RestoredSubjectRun) -> dict[str, Any]:
    if restored.config.get("governance", {}).get("role") != "development":
        raise PermissionError("Motion-field audit is restricted to development runs")
    if restored.protocol.es_normalized_index in restored.protocol.observed_normalized_indices:
        raise RuntimeError("Motion-field audit requires hidden ES to remain unobserved")
    motion = observed_phase_motion(
        restored.deformation,
        restored.protocol.observed_normalized_indices,
        restored.protocol.total_frames,
    )
    checkpoint_state = torch.load(
        restored.checkpoint, map_location=restored.device, weights_only=False
    )
    _validate_checkpoint_state(restored, checkpoint_state)
    saved_edges = checkpoint_state.get("regularizer_edges")
    graph_source = (
        "saved_training_regularizer_graph"
        if saved_edges is not None
        else "recomputed_from_final_nodes_legacy_checkpoint_approximation"
    )
    observed = ObservedPhaseDataset(restored.subject.volume, restored.protocol)
    weighting = reconstruction_weighting_from_config(
        restored.config,
        observed,
        torch.as_tensor(restored.subject.ed_mask > 0, device=restored.device),
        dtype=restored.deformation.control_nodes.dtype,
    )
    auxiliary_config = translation_only_auxiliary_from_config(restored.config)
    correspondence_config = correspondence_from_config(restored.config, auxiliary_config)
    feature_config = (
        FeatureCorrespondenceConfig()
        if _restored_feature(restored) is None
        else _restored_feature(restored).config
    )
    registration_config = _registration_config(restored.config)
    return {
        "run_directory": str(restored.run_directory),
        "checkpoint": str(restored.checkpoint),
        "scale_mode": restored.deformation.scale_mode,
        "translation_mode": restored.deformation.translation_mode,
        "subject_id": restored.subject.metadata.subject_id,
        "paper_eligible": False,
        "target_access_scope": "observed_phases_only",
        "observed_normalized_indices": list(restored.protocol.observed_normalized_indices),
        "held_out_targets_accessed": False,
        "es_observed": False,
        "reconstruction_motion_weighting": (
            {"enabled": False}
            if weighting is None
            else {"enabled": True, **weighting.audit}
        ),
        "translation_only_auxiliary": asdict(auxiliary_config),
        "correspondence": asdict(correspondence_config),
        "feature_correspondence": asdict(feature_config),
        "feature_artifact": (
            None
            if _restored_feature(restored) is None
            else _restored_feature(restored).artifact_manifest
        ),
        "registration_displacement": asdict(registration_config),
        "registration_artifact": (
            None
            if _restored_registration(restored) is None
            else _restored_registration(restored).manifest
        ),
        "motion_mlp_input_audit": motion_mlp_input_audit(
            restored.deformation,
            restored.protocol.observed_normalized_indices,
            restored.protocol.total_frames,
        ),
        "fourier_parameter_audit": fourier_parameter_audit(restored.deformation),
        "observed_phase_motion": motion,
        "observed_correspondence_diagnostic": observed_correspondence_diagnostic(restored),
        "observed_feature_alignment_diagnostic": observed_feature_alignment_diagnostic(
            restored
        ),
        "stage_wise_motion_evolution": stage_wise_motion_evolution(restored),
        "gradient_audit": gradient_and_regularizer_audit(
            restored,
            spatial_edges=saved_edges,
            spatial_graph_source=graph_source,
        ),
        "logged_stage3_regularizer_contributions": logged_stage3_regularizer_contributions(
            restored
        ),
        "audit_warnings": (
            []
            if saved_edges is not None
            else [
                "LEGACY_CHECKPOINT_MISSING_FIXED_SPATIAL_GRAPH: spatial gradient audit uses "
                "a graph recomputed from final nodes; training-log scalar contributions "
                "remain exact"
            ]
        ),
    }


def registration_field_fit_diagnostic(
    restored: RestoredSubjectRun, registration_fields: Any
) -> dict[str, Any]:
    """Compare one learned node field with the same frozen observed pseudo-correspondence."""

    if restored.deformation.translation_mode != "node_fourier":
        return {"available": False, "reason": "run does not use node_fourier translation"}
    records = []
    with torch.no_grad():
        for phase in restored.protocol.observed_normalized_indices:
            if phase == 0:
                continue
            time = torch.tensor(
                phase / restored.protocol.total_frames,
                device=restored.device,
                dtype=restored.deformation.control_nodes.dtype,
            )
            predicted = restored.deformation.node_fourier_translation(time)
            target = registration_fields.target_for_nodes(
                phase, restored.deformation.control_nodes
            )
            records.append(
                {
                    "normalized_phase_index": phase,
                    **displacement_fit_metrics(predicted, target),
                }
            )
    return {
        "available": True,
        "target_access_scope": "observed_non_ed_registration_pseudo_correspondence_only",
        "held_out_targets_accessed": False,
        "manifest_hash": registration_fields.manifest_hash,
        "pseudo_correspondence_not_ground_truth": True,
        "per_phase": records,
        "mean_endpoint_error_mm": sum(item["endpoint_error_mean_mm"] for item in records)
        / len(records),
        "mean_vector_cosine": (
            sum(
                item["vector_cosine_mean"]
                for item in records
                if item["vector_cosine_mean"] is not None
            )
            / sum(item["vector_cosine_mean"] is not None for item in records)
            if any(item["vector_cosine_mean"] is not None for item in records)
            else None
        ),
        "mean_magnitude_ratio": sum(item["magnitude_ratio"] for item in records)
        / len(records),
    }


def _markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# SparseCardioGS Motion-Field Audit",
        "",
        "Observed-phase development diagnostic only. No optimizer step, held-out image, or ES "
        "mask was used.",
        "",
    ]
    for mode, audit in payload["runs"].items():
        input_audit = audit["motion_mlp_input_audit"]
        lines.extend(
            [
                f"## {mode}",
                "",
                f"Run: `{audit['run_directory']}`",
                f"Per-run classification: `{payload['per_run_classification'][mode]}`",
                "",
                "### Motion MLP input",
                "",
                f"- Raw control-node units: {input_audit['geometry_coordinate_units']}",
                f"- Raw coordinates supplied directly: "
                f"{input_audit['raw_physical_mm_coordinates_supplied_directly']}",
                f"- Normalized coordinate min: {input_audit['normalized_coordinate_min_xyz']}",
                f"- Normalized coordinate max: {input_audit['normalized_coordinate_max_xyz']}",
                f"- Concatenated input dimension: "
                f"{input_audit['concatenated_input']['total_dimension']}",
                f"- Observed temporal-variation weighting enabled: "
                f"{audit['reconstruction_motion_weighting']['enabled']}",
                f"- Translation-only auxiliary enabled: "
                f"{audit['translation_only_auxiliary']['enabled']}",
                "",
                "### Observed-phase control-node diversity",
                "",
                "| Phase | Mean (mm) | P95 (mm) | Spatial variance (mm²) | Mean cosine | "
                "Within 15° |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for record in audit["observed_phase_motion"]:
            nodes = record["control_nodes"]
            lines.append(
                f"| {record['normalized_phase_index']} | {nodes['magnitude_mm']['mean']:.6g} | "
                f"{nodes['magnitude_mm']['p95']:.6g} | "
                f"{nodes['spatial_vector_variance_mm2']:.6g} | "
                f"{nodes['mean_pairwise_cosine_similarity']:.6g} | "
                f"{nodes['fraction_within_15_degrees_of_global_mean']:.6g} |"
            )
        lines.extend(
            [
                "",
                "### Observed-phase dynamic scale",
                "",
                "| Phase | Mean log-scale magnitude | Mean abs log-scale xyz | "
                "Mean scale-volume factor |",
                "| ---: | ---: | --- | ---: |",
            ]
        )
        for record in audit["observed_phase_motion"]:
            scale = record["dynamic_scale"]
            lines.append(
                f"| {record['normalized_phase_index']} | "
                f"{record['dynamic_log_scale_magnitude']['mean']:.6g} | "
                f"{scale['mean_absolute_log_scale_per_axis']} | "
                f"{scale['scale_volume_factor']['mean']:.6g} |"
            )
        lines.extend(
            [
                "",
                "### Global/local translation decomposition",
                "",
                "| Phase | Global vector xyz (mm) | Global magnitude | Local mean | Local p95 | "
                "Local max | Local variance | Local cosine | Local within 15° | Local/global |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for record in audit["observed_phase_motion"]:
            branches = record["translation_branches"]
            global_branch = branches["global"]
            local = branches["local_residual"]
            lines.append(
                f"| {record['normalized_phase_index']} | "
                f"{global_branch['mean_vector_xyz_mm']} | "
                f"{global_branch['magnitude_mm']:.6g} | "
                f"{local['magnitude_mm']['mean']:.6g} | "
                f"{local['magnitude_mm']['p95']:.6g} | "
                f"{local['magnitude_mm']['max']:.6g} | "
                f"{local['spatial_vector_variance_mm2']:.6g} | "
                f"{local['mean_pairwise_cosine_similarity']:.6g} | "
                f"{local['fraction_within_15_degrees_of_single_direction']:.6g} | "
                f"{branches['local_to_global_motion_ratio']:.6g} |"
            )
        lines.extend(
            [
                "",
                "### Fixed-label Gaussian motion",
                "",
                "| Phase | Class | Mean vector xyz (mm) | Mean magnitude (mm) | P95 (mm) | "
                "Centroid shift (mm) |",
                "| ---: | --- | --- | ---: | ---: | ---: |",
            ]
        )
        for record in audit["observed_phase_motion"]:
            for name, values in record["gaussian_classes"].items():
                lines.append(
                    f"| {record['normalized_phase_index']} | {name.upper()} | "
                    f"{values['mean_displacement_xyz_mm']} | {values['mean_magnitude_mm']:.6g} | "
                    f"{values['p95_magnitude_mm']:.6g} | "
                    f"{values['centroid_shift']['magnitude_mm']:.6g} |"
                )
        lines.extend(["", "### Stage-wise evolution", ""])
        for name, values in audit["stage_wise_motion_evolution"]["milestones"].items():
            summary = values["motion_summary"]
            lines.append(
                f"- {name} ({values['completed_iterations']} iterations): mean/p95 node motion "
                f"{summary['mean_control_node_translation_mm']:.6g}/"
                f"{summary['mean_p95_control_node_translation_mm']:.6g} mm; spatial variance "
                f"{summary['mean_spatial_vector_variance_mm2']:.6g} mm²; mean cosine "
                f"{summary['mean_pairwise_cosine_similarity']:.6g}; within 15° "
                f"{summary['mean_fraction_within_15_degrees_of_global_mean']:.6g}; dynamic-scale "
                f"magnitude {summary['mean_dynamic_log_scale_magnitude']:.6g}; ordinary/weighted "
                f"observed reconstruction "
                f"{values['observed_reconstruction']['ordinary_mean']:.6g}/"
                f"{values['observed_reconstruction']['weighted_mean']:.6g}; translation-only "
                f"auxiliary reconstruction "
                f"{values['observed_reconstruction']['translation_only_auxiliary_mean']}; "
                f"LNCC correspondence loss "
                f"{values['observed_reconstruction']['local_normalized_cross_correlation_mean']}; "
                f"feature correspondence loss "
                f"{values['observed_reconstruction']['feature_correspondence_mean']}; "
                f"registration displacement loss/EPE/cosine/magnitude ratio "
                f"{values['observed_reconstruction']['registration_displacement_mean']}/"
                f"{values['observed_reconstruction']['registration_endpoint_error_mean_mm']}/"
                f"{values['observed_reconstruction']['registration_vector_cosine_mean']}/"
                f"{values['observed_reconstruction']['registration_magnitude_ratio_mean']}."
            )
        if audit["stage_wise_motion_evolution"]["missing_milestones"]:
            lines.append(
                f"- Missing checkpoint milestones: "
                f"{audit['stage_wise_motion_evolution']['missing_milestones']}"
            )
        gradients = audit["gradient_audit"]
        fourier = audit["fourier_parameter_audit"]
        if fourier["available"]:
            lines.extend(
                [
                    "",
                    "### Node-specific Fourier parameters",
                    "",
                    f"- Coefficient shapes: sine `{fourier['sine_shape']}`, cosine "
                    f"`{fourier['cosine_shape']}`",
                    f"- Total coefficient L2: {fourier['total_coefficient_l2_mm']:.6g} mm",
                    f"- Fraction near zero: "
                    f"{fourier['fraction_near_zero_coefficient_vectors']:.6g}",
                    f"- Per-harmonic statistics: {fourier['per_harmonic']}",
                ]
            )
        lines.extend(
            [
                "",
                "### Observed-only gradient and Stage-3 regularizer audit",
                "",
                f"- Parameter gradient L2: {gradients['parameter_gradient_l2']}",
                f"- Unweighted losses: {gradients['regularizer_contributions']['unweighted']}",
                f"- Weighted losses: {gradients['regularizer_contributions']['weighted']}",
                f"- Regularizer/reconstruction translation-gradient ratio: "
                f"{gradients['regularizer_contributions']['regularizer_to_reconstruction_translation_gradient_ratio']}",
                f"- Ordinary/weighted reconstruction and gradient comparison: "
                f"{gradients['reconstruction_weighting_comparison']}",
                f"- Translation-only auxiliary reconstruction and gradients: "
                f"{gradients['translation_only_auxiliary']}",
                f"- Local normalized cross-correlation correspondence and gradients: "
                f"{gradients['correspondence']}",
                f"- Frozen feature correspondence and gradients: "
                f"{gradients['feature_correspondence']}",
                f"- Frozen registration pseudo-displacement and gradients: "
                f"{gradients['registration_displacement']}",
                "",
            ]
        )
        correspondence = audit["observed_correspondence_diagnostic"]
        lines.extend(["### Observed-only local correspondence diagnostic", ""])
        if correspondence["available"]:
            lines.extend(
                [
                    f"- Window/epsilon: {correspondence['window_size']}/"
                    f"{correspondence['epsilon']}",
                    f"- Mean learned-deformation correlation improvement: "
                    f"{correspondence['mean_correlation_improvement']}",
                    f"- Per non-ED observed phase: {correspondence['per_phase']}",
                    "",
                ]
            )
        else:
            lines.extend([f"- Unavailable: {correspondence['reason']}", ""])
        feature_alignment = audit["observed_feature_alignment_diagnostic"]
        lines.extend(["### Observed-only frozen feature alignment diagnostic", ""])
        if feature_alignment["available"]:
            lines.extend(
                [
                    f"- Artifact hash: {feature_alignment['artifact_hash']}",
                    f"- Mean learned-deformation feature-loss improvement: "
                    f"{feature_alignment['mean_loss_improvement']}",
                    f"- Per non-ED observed phase: {feature_alignment['per_phase']}",
                    "",
                ]
            )
        else:
            lines.extend([f"- Unavailable: {feature_alignment['reason']}", ""])
        registration_fit = payload.get("registration_field_fit", {}).get(mode)
        lines.extend(["### Observed registration-field fit diagnostic", ""])
        if registration_fit and registration_fit.get("available"):
            lines.extend(
                [
                    "Registration fields are frozen pseudo-correspondence, not ground-truth "
                    "motion.",
                    "",
                    f"- Per non-ED observed phase: {registration_fit['per_phase']}",
                    f"- Mean endpoint error: {registration_fit['mean_endpoint_error_mm']} mm",
                    f"- Mean vector cosine: {registration_fit['mean_vector_cosine']}",
                    f"- Mean magnitude ratio: {registration_fit['mean_magnitude_ratio']}",
                    "",
                ]
            )
        else:
            lines.extend(["- Unavailable: no common frozen registration artifact.", ""])
    if payload.get("registration_field_fit_comparison", {}).get("available"):
        lines.extend(
            [
                "## Baseline vs registration-supervised field fit",
                "",
                "This observed-only comparison uses the same frozen registration pseudo-targets. ",
                "It is not a physiological ground-truth comparison.",
                "",
                str(payload["registration_field_fit_comparison"]),
                "",
            ]
        )
    lines.extend(
        [
            "## Classification",
            "",
            payload["classification"],
            "",
            "Supporting warnings:",
            "",
            *(f"- {warning}" for warning in payload["supporting_warnings"]),
        ]
    )
    return "\n".join(lines) + "\n"


def audit_motion_field_runs(
    run_directories: Iterable[str | Path],
    *,
    backend_name: str,
    project_root: str | Path,
    output_directory: str | Path,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Audit one or more development checkpoints and write exclusive JSON/Markdown outputs."""

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    runs: dict[str, dict[str, Any]] = {}
    restored_runs: dict[str, RestoredSubjectRun] = {}
    for directory in run_directories:
        restored = restore_subject_run(
            directory,
            backend_name=backend_name,
            project_root=project_root,
            device_override=device_override,
        )
        run_key = motion_audit_run_identity(restored)
        weighting_settings = (
            restored.config.get("loss", {})
            .get("reconstruction", {})
            .get("motion_weighting")
        )
        if weighting_settings is not None and bool(weighting_settings.get("enabled", False)):
            run_key += f"__{weighting_settings.get('mode', 'unknown_weighting')}"
        auxiliary_settings = (
            restored.config.get("loss", {})
            .get("reconstruction", {})
            .get("translation_only_auxiliary")
        )
        if auxiliary_settings is not None and bool(auxiliary_settings.get("enabled", False)):
            run_key += "__translation_only_auxiliary"
        correspondence_settings = restored.config.get("loss", {}).get("correspondence")
        if correspondence_settings is not None and bool(
            correspondence_settings.get("enabled", False)
        ):
            run_key += "__local_normalized_cross_correlation"
        feature_settings = restored.config.get("loss", {}).get("feature_correspondence")
        if feature_settings is not None and bool(feature_settings.get("enabled", False)):
            run_key += "__frozen_multiscale_feature_correspondence"
        registration_settings = restored.config.get("loss", {}).get(
            "registration_displacement"
        )
        if registration_settings is not None and bool(
            registration_settings.get("enabled", False)
        ):
            run_key += "__observed_registration_displacement"
        require_unique_motion_audit_identity(runs, run_key)
        runs[run_key] = _run_audit(restored)
        restored_runs[run_key] = restored
    registration_artifacts = [
        _restored_registration(restored)
        for restored in restored_runs.values()
        if _restored_registration(restored) is not None
    ]
    unique_registration_hashes = {
        artifact.manifest_hash for artifact in registration_artifacts
    }
    if len(unique_registration_hashes) > 1:
        raise ValueError("One audit cannot compare different registration artifacts")
    registration_field_fit: dict[str, Any] = {}
    registration_field_fit_comparison: dict[str, Any] = {"available": False}
    if registration_artifacts:
        common_registration = registration_artifacts[0]
        registration_field_fit = {
            key: registration_field_fit_diagnostic(restored, common_registration)
            for key, restored in restored_runs.items()
        }
        supervised_keys = [
            key
            for key, restored in restored_runs.items()
            if _registration_config(restored.config).enabled
        ]
        baseline_keys = [
            key
            for key, restored in restored_runs.items()
            if not _registration_config(restored.config).enabled
            and restored.deformation.translation_mode == "node_fourier"
        ]
        if len(supervised_keys) == 1 and len(baseline_keys) == 1:
            baseline_key = baseline_keys[0]
            supervised_key = supervised_keys[0]
            baseline_by_phase = {
                item["normalized_phase_index"]: item
                for item in registration_field_fit[baseline_key]["per_phase"]
            }
            supervised_by_phase = {
                item["normalized_phase_index"]: item
                for item in registration_field_fit[supervised_key]["per_phase"]
            }
            changes = []
            for phase in sorted(baseline_by_phase):
                baseline = baseline_by_phase[phase]
                supervised = supervised_by_phase[phase]
                baseline_cosine = baseline["vector_cosine_mean"]
                supervised_cosine = supervised["vector_cosine_mean"]
                changes.append(
                    {
                        "normalized_phase_index": phase,
                        "baseline_endpoint_error_mean_mm": baseline[
                            "endpoint_error_mean_mm"
                        ],
                        "supervised_endpoint_error_mean_mm": supervised[
                            "endpoint_error_mean_mm"
                        ],
                        "endpoint_error_change_mm": supervised[
                            "endpoint_error_mean_mm"
                        ]
                        - baseline["endpoint_error_mean_mm"],
                        "baseline_vector_cosine_mean": baseline_cosine,
                        "supervised_vector_cosine_mean": supervised_cosine,
                        "vector_cosine_change": (
                            None
                            if baseline_cosine is None or supervised_cosine is None
                            else supervised_cosine - baseline_cosine
                        ),
                        "baseline_magnitude_ratio": baseline["magnitude_ratio"],
                        "supervised_magnitude_ratio": supervised["magnitude_ratio"],
                        "magnitude_ratio_change": supervised["magnitude_ratio"]
                        - baseline["magnitude_ratio"],
                    }
                )
            registration_field_fit_comparison = {
                "available": True,
                "primary_short_run_gate": True,
                "automatic_success_threshold_encoded": False,
                "baseline_run": baseline_key,
                "registration_supervised_run": supervised_key,
                "manifest_hash": common_registration.manifest_hash,
                "per_phase_changes": changes,
                "mean_endpoint_error_change_mm": sum(
                    item["endpoint_error_change_mm"] for item in changes
                )
                / len(changes),
                "mean_magnitude_ratio_change": sum(
                    item["magnitude_ratio_change"] for item in changes
                )
                / len(changes),
            }
    classification, warnings, evidence = classify_motion_failure(runs)
    per_run_classification = {
        mode: classify_motion_failure({mode: audit})[0] for mode, audit in runs.items()
    }
    warnings.extend(
        warning for audit in runs.values() for warning in audit.get("audit_warnings", [])
    )
    if classification not in MOTION_CLASSIFICATIONS:
        raise RuntimeError("Unsupported motion-field classification")
    payload = {
        "status": "complete",
        "experiment_scope": "development_motion_field_diagnostic",
        "paper_eligible": False,
        "target_access_scope": "observed_phases_only",
        "hidden_es_used_for_classification": False,
        "runs": runs,
        "per_run_classification": per_run_classification,
        "classification": classification,
        "supporting_warnings": warnings,
        "classification_evidence": evidence,
        "registration_field_fit": registration_field_fit,
        "registration_field_fit_comparison": registration_field_fit_comparison,
    }
    json_path = output / "motion_field_audit.json"
    markdown_path = output / "motion_field_audit.md"
    with json_path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
    markdown_path.write_text(_markdown(payload), encoding="utf-8")
    return {
        "status": "complete",
        "classification": classification,
        "per_run_classification": per_run_classification,
        "json": str(json_path),
        "report": str(markdown_path),
    }
