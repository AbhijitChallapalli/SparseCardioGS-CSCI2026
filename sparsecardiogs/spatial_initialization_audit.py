"""Optimizer-free audit of spatial regularization at a fitted Fourier initialization."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from sparsecardiogs.config import load_config
from sparsecardiogs.data import ObservedPhaseDataset
from sparsecardiogs.data.audit import dataset_from_mapping
from sparsecardiogs.environment import environment_report
from sparsecardiogs.fourier_initialization_diagnostic import (
    EXPECTED_TARGETS,
    _fit_metrics,
    _learned_run_comparison,
    _load_run_contract,
    _sha256_file,
    _stable_hash,
    _tensor_hash,
    evaluate_coefficients,
    identify_end_stage1_checkpoint,
    load_validated_registration,
    phase_times,
    sample_registration_targets,
)
from sparsecardiogs.losses import (
    control_node_edges,
    myocardial_incompressibility_loss,
    reconstruction_loss,
    registration_displacement_loss,
    scale_regularization_loss,
    spatial_motion_smoothness_loss,
    temporal_acceleration_loss,
)
from sparsecardiogs.optimization import configure_determinism
from sparsecardiogs.registration import COORDINATE_CONTRACT, FrozenRegistrationFields
from sparsecardiogs.smoke_validation import select_smoke_backend
from sparsecardiogs.translation_auxiliary import translation_only_auxiliary_render
from sparsecardiogs.workflows import (
    RestoredSubjectRun,
    apply_physical_coordinate_contract,
    build_subject_components,
    normalize_subject_id,
    restore_subject_run,
)

SPATIAL_AUDIT_SCHEMA_VERSION = 1
CROSS_DEVICE_TARGET_ATOL_MM = 2e-5
CROSS_DEVICE_TARGET_RTOL = 2e-5


def _leaf_differences(first: Any, second: Any, prefix: str = "") -> dict[str, tuple[Any, Any]]:
    """Return leaf-level mapping differences for controlled-config validation."""

    if isinstance(first, dict) and isinstance(second, dict):
        differences: dict[str, tuple[Any, Any]] = {}
        for key in sorted(set(first) | set(second)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in first:
                differences[path] = (None, second[key])
            elif key not in second:
                differences[path] = (first[key], None)
            else:
                differences.update(_leaf_differences(first[key], second[key], path))
        return differences
    return {} if first == second else {prefix: (first, second)}


def validate_spatial_mean_config(
    parent: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, tuple[Any, Any]]:
    """Enforce the one-scientific-field controlled-experiment contract."""

    differences = _leaf_differences(parent, candidate)
    allowed = {"experiment.name", "experiment.profile", "loss.spatial.reduction"}
    if set(differences) != allowed:
        raise ValueError(f"Spatial-mean config has unexpected differences: {differences}")
    reduction = differences["loss.spatial.reduction"]
    if reduction != ("weighted_sum", "weighted_mean"):
        raise ValueError("Spatial reduction must change weighted_sum to weighted_mean")
    if float(candidate["loss"]["spatial_weight"]) != 1e-4:
        raise ValueError("Spatial-mean experiment must retain spatial_weight=1e-4")
    if candidate.get("governance", {}).get("role") != "development":
        raise PermissionError("Spatial-mean experiment is development-only")
    if candidate.get("governance", {}).get("automatic_hyperparameter_selection") is not False:
        raise PermissionError("Automatic hyperparameter selection must remain disabled")
    if candidate.get("runtime", {}).get("profile_is_paper_eligible") is not False:
        raise PermissionError("Spatial-mean experiment must be paper_eligible=false")
    return differences


def _directory_hashes(directory: Path) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): _sha256_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _tensor_content_equal(first: Tensor, second: Tensor) -> bool:
    """Compare immutable artifact content on CPU regardless of runtime device."""

    return torch.equal(first.detach().cpu(), second.detach().cpu())


def _cross_device_target_comparison(first: Tensor, second: Tensor) -> dict[str, Any]:
    """Audit float32 CPU/CUDA interpolation agreement without requiring bitwise identity."""

    first_cpu = first.detach().cpu()
    second_cpu = second.detach().cpu().to(dtype=first_cpu.dtype)
    same_shape = first_cpu.shape == second_cpu.shape
    finite = bool(
        same_shape
        and torch.isfinite(first_cpu).all().item()
        and torch.isfinite(second_cpu).all().item()
    )
    maximum_absolute_error_mm = (
        float((first_cpu - second_cpu).abs().max()) if finite and first_cpu.numel() else None
    )
    within_tolerance = bool(
        finite
        and torch.allclose(
            first_cpu,
            second_cpu,
            atol=CROSS_DEVICE_TARGET_ATOL_MM,
            rtol=CROSS_DEVICE_TARGET_RTOL,
        )
    )
    return {
        "same_shape": same_shape,
        "finite": finite,
        "maximum_absolute_error_mm": maximum_absolute_error_mm,
        "absolute_tolerance_mm": CROSS_DEVICE_TARGET_ATOL_MM,
        "relative_tolerance": CROSS_DEVICE_TARGET_RTOL,
        "within_tolerance": within_tolerance,
    }


def load_fourier_initialization_artifact(
    directory: str | Path,
    *,
    expected_subject_id: str,
    expected_stage1_checkpoint_hash: str,
    expected_registration_manifest_hash: str,
    expected_artifact_hash: str | None = None,
    expected_coefficient_artifact_hash: str | None = None,
    expected_processed_affine_fingerprint: str | None = None,
    expected_observed_phases: tuple[int, ...] = EXPECTED_TARGETS,
) -> tuple[Tensor, Tensor, dict[str, Any]]:
    """Authenticate the logical coefficient artifact and its source lineage."""

    directory = Path(directory)
    coefficient_path = directory / "minimum_norm_fourier_coefficients.pt"
    diagnostic_path = directory / "diagnostic.json"
    sampled_path = directory / "sampled_registration_targets.npz"
    dense_path = directory / "dense_trajectory_summary.npz"
    for path in (coefficient_path, diagnostic_path, sampled_path, dense_path):
        if not path.is_file():
            raise FileNotFoundError(f"Fourier initialization artifact file is missing: {path}")
    payload = torch.load(coefficient_path, map_location="cpu", weights_only=False)
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    sine = payload.pop("sine_coefficients")
    cosine = payload.pop("cosine_coefficients")
    artifact_hash = payload.pop("artifact_hash", None)
    if payload.get("sine_tensor_hash") != _tensor_hash(sine):
        raise ValueError("Fourier initialization sine tensor hash mismatch")
    if payload.get("cosine_tensor_hash") != _tensor_hash(cosine):
        raise ValueError("Fourier initialization cosine tensor hash mismatch")
    if artifact_hash != _stable_hash(payload):
        raise ValueError("Fourier initialization coefficient artifact hash mismatch")
    if payload.get("subject_id") != expected_subject_id:
        raise ValueError("Fourier initialization subject mismatch")
    if payload.get("stage1_checkpoint_hash") != expected_stage1_checkpoint_hash:
        recorded_source = diagnostic.get("source_run_directory", "<not recorded>")
        raise ValueError(
            "Fourier initialization Stage-1 checkpoint hash mismatch: "
            f"artifact expects {payload.get('stage1_checkpoint_hash')}, but the supplied "
            f"source run provides {expected_stage1_checkpoint_hash}. The artifact records "
            f"its exact source run as {recorded_source}. Pass that run with "
            "--stage1-source-run-dir; an independently trained registration run is not "
            "interchangeable."
        )
    if payload.get("registration_manifest_hash") != expected_registration_manifest_hash:
        raise ValueError("Fourier initialization registration manifest hash mismatch")
    if payload.get("units") != "physical_mm":
        raise ValueError("Fourier initialization physical-unit contract mismatch")
    if payload.get("coordinate_contract") != COORDINATE_CONTRACT:
        raise ValueError("Fourier initialization coordinate contract mismatch")
    if payload.get("harmonics") != 6:
        raise ValueError("Fourier initialization harmonic-count contract mismatch")
    if (
        expected_processed_affine_fingerprint is not None
        and payload.get("processed_affine_fingerprint")
        != expected_processed_affine_fingerprint
    ):
        raise ValueError("Fourier initialization processed-affine fingerprint mismatch")
    if len(expected_observed_phases) not in {2, 3, 5} or any(
        phase <= 0 for phase in expected_observed_phases
    ):
        raise ValueError("Fourier initialization requires 2, 3, or 5 non-ED observed phases")
    if payload.get("source_phase") != 0 or tuple(
        payload.get("observed_phases", ())
    ) != expected_observed_phases:
        raise ValueError("Fourier initialization observed-phase contract mismatch")
    if payload.get("paper_eligible") is not False or payload.get("trained_model") is not False:
        raise ValueError("Fourier initialization governance metadata mismatch")
    if tuple(sine.shape) != (1024, 6, 3) or sine.shape != cosine.shape:
        raise ValueError("Fourier initialization coefficient shape mismatch")
    if diagnostic.get("coefficient_artifact_hash") != artifact_hash:
        raise ValueError("Fourier diagnostic/coefficient artifact hash mismatch")
    if (
        expected_coefficient_artifact_hash is not None
        and artifact_hash != expected_coefficient_artifact_hash
    ):
        raise ValueError("Fourier initialization pinned coefficient artifact hash mismatch")
    if diagnostic.get("registration_artifact", {}).get("manifest_hash") != (
        expected_registration_manifest_hash
    ):
        raise ValueError("Fourier diagnostic registration manifest hash mismatch")
    with np.load(sampled_path, allow_pickle=False) as sampled:
        targets = torch.from_numpy(np.array(sampled["displacement_targets_mm"], copy=True))
    with np.load(dense_path, allow_pickle=False) as dense_values:
        dense_times = torch.from_numpy(np.array(dense_values["normalized_times"], copy=True))
        dense = torch.from_numpy(np.array(dense_values["displacement_mm"], copy=True))
    logical_core = {
        "coefficient_artifact_hash": artifact_hash,
        "sampled_targets_hash": _tensor_hash(targets),
        "dense_times_hash": _tensor_hash(dense_times),
        "dense_trajectory_hash": _tensor_hash(dense),
        "stage1_checkpoint_hash": expected_stage1_checkpoint_hash,
        "registration_manifest_hash": expected_registration_manifest_hash,
    }
    if diagnostic.get("artifact_hash") != _stable_hash(logical_core):
        raise ValueError("Fourier diagnostic logical artifact hash mismatch")
    if expected_artifact_hash is not None and diagnostic.get("artifact_hash") != (
        expected_artifact_hash
    ):
        raise ValueError("Fourier initialization pinned logical artifact hash mismatch")
    return sine.float(), cosine.float(), diagnostic


def spatial_edge_diagnostics(
    control_nodes_mm: Tensor,
    displacement_mm: Tensor,
    edges: Tensor,
    sigma_mm: float,
) -> dict[str, Any]:
    """Call the production loss and report non-mutating normalization alternatives."""

    first, second = edges[:, 0], edges[:, 1]
    squared_distance = (control_nodes_mm[first] - control_nodes_mm[second]).square().sum(-1)
    weights = torch.exp(-squared_distance / (2 * sigma_mm**2))
    differences = displacement_mm[first] - displacement_mm[second]
    difference_magnitude = torch.linalg.vector_norm(differences, dim=-1)
    production = spatial_motion_smoothness_loss(control_nodes_mm, displacement_mm, edges, sigma_mm)
    manual = (weights * difference_magnitude.square()).sum()
    if not torch.allclose(production, manual, atol=1e-6, rtol=1e-6):
        raise RuntimeError("Spatial audit calculation differs from the production regularizer")
    edge_count = int(edges.shape[0])
    weight_sum = weights.sum()
    effective = weight_sum.square() / weights.square().sum().clamp_min(1e-30)
    return {
        "raw_spatial_loss_mm2": float(production.detach().cpu()),
        "edge_displacement_difference_magnitude_mm": {
            "mean": float(difference_magnitude.mean().detach().cpu()),
            "median": float(difference_magnitude.median().detach().cpu()),
            "p95": float(torch.quantile(difference_magnitude, 0.95).detach().cpu()),
            "maximum": float(difference_magnitude.max().detach().cpu()),
        },
        "edge_count": edge_count,
        "sum_edge_weights": float(weight_sum.detach().cpu()),
        "mean_edge_weight": float(weights.mean().detach().cpu()),
        "effective_edge_count_kish": float(effective.detach().cpu()),
        "diagnostic_raw_loss_divided_by_edge_count_mm2": float(
            (production / edge_count).detach().cpu()
        ),
        "diagnostic_weighted_mean_raw_loss_divided_by_sum_weights_mm2": float(
            (production / weight_sum.clamp_min(1e-30)).detach().cpu()
        ),
        "production_behavior_modified": False,
    }


def _motion_state_spatial_report(
    *,
    label: str,
    nodes: Tensor,
    sine: Tensor,
    cosine: Tensor,
    edges: Tensor,
    sigma_mm: float,
    spatial_weight: float,
    total_frames: int,
) -> dict[str, Any]:
    times = phase_times(EXPECTED_TARGETS, total_frames)
    displacement = evaluate_coefficients(times, sine, cosine)
    per_phase = []
    for phase, vectors in zip(EXPECTED_TARGETS, displacement, strict=True):
        record = spatial_edge_diagnostics(nodes, vectors, edges, sigma_mm)
        record["normalized_phase_index"] = phase
        record["weighted_spatial_loss"] = spatial_weight * record["raw_spatial_loss_mm2"]
        per_phase.append(record)

    def aggregate(key: str) -> dict[str, float]:
        values = torch.tensor([record[key] for record in per_phase], dtype=torch.float64)
        return {
            "mean": float(values.mean()),
            "median": float(values.median()),
            "p95": float(torch.quantile(values, 0.95)),
            "maximum": float(values.max()),
        }

    return {
        "state": label,
        "per_phase": per_phase,
        "aggregate": {
            "raw_spatial_loss_mm2": aggregate("raw_spatial_loss_mm2"),
            "weighted_spatial_loss": aggregate("weighted_spatial_loss"),
            "raw_loss_divided_by_edge_count_mm2": aggregate(
                "diagnostic_raw_loss_divided_by_edge_count_mm2"
            ),
            "weighted_mean_divided_by_sum_weights_mm2": aggregate(
                "diagnostic_weighted_mean_raw_loss_divided_by_sum_weights_mm2"
            ),
            "sum_edge_weights": aggregate("sum_edge_weights"),
            "mean_edge_weight": aggregate("mean_edge_weight"),
            "effective_edge_count_kish": aggregate("effective_edge_count_kish"),
            "edge_difference_magnitude_mm": {
                statistic: float(
                    torch.tensor(
                        [
                            record["edge_displacement_difference_magnitude_mm"][statistic]
                            for record in per_phase
                        ],
                        dtype=torch.float64,
                    ).mean()
                )
                for statistic in ("mean", "median", "p95", "maximum")
            },
        },
    }


def _gradient_tensors(loss: Tensor, sine: Tensor, cosine: Tensor) -> tuple[Tensor, Tensor]:
    gradients = torch.autograd.grad(loss, (sine, cosine), allow_unused=True)
    return tuple(
        torch.zeros_like(parameter) if gradient is None else gradient.detach()
        for gradient, parameter in zip(gradients, (sine, cosine), strict=True)
    )


def _gradient_record(
    loss_factory: Callable[[], Tensor],
    *,
    weight: float,
    sine: Tensor,
    cosine: Tensor,
) -> tuple[dict[str, Any], tuple[Tensor, Tensor]]:
    raw = loss_factory()
    gradients = _gradient_tensors(raw, sine, cosine)
    sine_l2 = torch.linalg.vector_norm(gradients[0].double())
    cosine_l2 = torch.linalg.vector_norm(gradients[1].double())
    combined_l2 = torch.sqrt(sine_l2.square() + cosine_l2.square())
    return (
        {
            "raw_loss": float(raw.detach().cpu()),
            "weight": weight,
            "weighted_loss": float((weight * raw).detach().cpu()),
            "raw_fourier_sine_gradient_l2": float(sine_l2),
            "raw_fourier_cosine_gradient_l2": float(cosine_l2),
            "raw_combined_fourier_translation_gradient_l2": float(combined_l2),
            "weighted_fourier_sine_gradient_l2": float(abs(weight) * sine_l2),
            "weighted_fourier_cosine_gradient_l2": float(abs(weight) * cosine_l2),
            "weighted_combined_fourier_translation_gradient_l2": float(abs(weight) * combined_l2),
        },
        gradients,
    )


def _sum_gradients(
    components: dict[str, tuple[Tensor, Tensor]], weights: dict[str, float]
) -> tuple[Tensor, Tensor]:
    names = tuple(components)
    if not names:
        raise ValueError("At least one gradient component is required")
    return tuple(
        sum(
            (weights[name] * components[name][index] for name in names),
            torch.zeros_like(components[names[0]][index]),
        )
        for index in range(2)
    )


def _gradient_norm(gradients: tuple[Tensor, Tensor]) -> float:
    return float(torch.sqrt(sum(gradient.double().square().sum() for gradient in gradients)).cpu())


def _cosine(first: tuple[Tensor, Tensor], second: tuple[Tensor, Tensor]) -> float | None:
    a = torch.cat([value.reshape(-1).double() for value in first])
    b = torch.cat([value.reshape(-1).double() for value in second])
    denominator = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    if denominator <= torch.finfo(torch.float64).eps:
        return None
    return float(torch.dot(a, b) / denominator)


def _minimum_norm_gradient_audit(
    restored: Any,
    registration: FrozenRegistrationFields,
    targets: Tensor,
    edges: Tensor,
    source_config: dict[str, Any],
    registration_config: dict[str, Any],
) -> dict[str, Any]:
    deformation = restored.deformation
    sine = deformation.fourier_sine_coefficients
    cosine = deformation.fourier_cosine_coefficients
    if sine is None or cosine is None:
        raise RuntimeError("Gradient audit requires node-Fourier coefficients")
    observed = ObservedPhaseDataset(restored.subject.volume, restored.protocol)
    phases = tuple(restored.protocol.observed_normalized_indices[1:])
    if len(phases) not in {2, 3, 5}:
        raise ValueError("Gradient audit requires 2, 3, or 5 non-ED observed phases")
    if restored.protocol.es_normalized_index in phases:
        raise ValueError("Gradient audit cannot access the held-out end-systolic phase")
    if targets.ndim != 3 or targets.shape[1:] != (len(phases), 3):
        raise ValueError(
            "Registration targets must align with the subject-specific observed phases"
        )
    times = phase_times(phases, restored.protocol.total_frames).to(restored.device)
    roi = torch.as_tensor(restored.subject.ed_mask > 0, device=restored.device)

    def primary() -> Tensor:
        losses = []
        for phase, time in zip(phases, times, strict=True):
            dynamic = deformation(time)
            prediction = restored.renderer(
                dynamic.mu,
                dynamic.scale,
                dynamic.quaternion,
                dynamic.intensity,
                affine=restored.render_affine,
            ).volume
            losses.append(
                reconstruction_loss(prediction, observed[phase], observed, roi_mask=roi).total
            )
        return torch.stack(losses).mean()

    def auxiliary() -> Tensor:
        losses = []
        for phase, time in zip(phases, times, strict=True):
            prediction = translation_only_auxiliary_render(
                deformation, restored.renderer, time, render_affine=restored.render_affine
            )
            losses.append(
                reconstruction_loss(prediction, observed[phase], observed, roi_mask=roi).total
            )
        return torch.stack(losses).mean()

    targets_device = targets.to(restored.device)

    def registration_loss_value() -> Tensor:
        predicted = deformation.node_fourier_translation(times).permute(1, 0, 2)
        return registration_displacement_loss(
            predicted,
            targets_device,
            beta_mm=float(registration_config["loss"]["registration_displacement"]["beta_mm"]),
        )

    def temporal() -> Tensor:
        dense = torch.linspace(0, 1, 121, device=restored.device)
        return temporal_acceleration_loss(
            deformation.node_delta, dense, float(source_config["loss"]["temporal_step"])
        )

    def spatial() -> Tensor:
        spatial_settings = source_config["loss"].get("spatial", {})
        values = [
            spatial_motion_smoothness_loss(
                deformation.control_nodes,
                deformation.node_fourier_translation(time),
                edges.to(restored.device),
                float(source_config["loss"]["spatial_sigma_mm"]),
                reduction=str(spatial_settings.get("reduction", "weighted_sum")),
                epsilon=float(spatial_settings.get("epsilon", 1e-8)),
            )
            for time in times
        ]
        return torch.stack(values).mean()

    def spatial_weighted_sum() -> Tensor:
        values = [
            spatial_motion_smoothness_loss(
                deformation.control_nodes,
                deformation.node_fourier_translation(time),
                edges.to(restored.device),
                float(source_config["loss"]["spatial_sigma_mm"]),
                reduction="weighted_sum",
            )
            for time in times
        ]
        return torch.stack(values).mean()

    def incompressibility() -> Tensor:
        values = []
        for time in times:
            dynamic = deformation(time)
            values.append(
                myocardial_incompressibility_loss(
                    dynamic.log_scale - deformation.canonical.log_scale,
                    deformation.canonical.semantic_label,
                )
            )
        return torch.stack(values).mean()

    def scale() -> Tensor:
        return torch.stack(
            [
                scale_regularization_loss(
                    deformation(time).log_scale - deformation.canonical.log_scale
                )
                for time in times
            ]
        ).mean()

    weights = {
        "primary_reconstruction": 1.0,
        "translation_only_auxiliary": float(
            source_config["loss"]["reconstruction"]["translation_only_auxiliary"]["weight"]
        ),
        "registration_displacement": float(
            registration_config["loss"]["registration_displacement"]["weight"]
        ),
        "temporal_regularization": float(source_config["loss"]["temporal_weight"]),
        "spatial_regularization": float(source_config["loss"]["spatial_weight"]),
        "incompressibility": float(source_config["loss"]["incompressibility_weight"]),
        "scale_regularization": float(source_config["loss"]["scale_weight"]),
    }
    factories = {
        "primary_reconstruction": primary,
        "translation_only_auxiliary": auxiliary,
        "registration_displacement": registration_loss_value,
        "temporal_regularization": temporal,
        "spatial_regularization": spatial,
        "incompressibility": incompressibility,
        "scale_regularization": scale,
    }
    records: dict[str, Any] = {}
    raw_gradients: dict[str, tuple[Tensor, Tensor]] = {}
    for name, factory in factories.items():
        records[name], raw_gradients[name] = _gradient_record(
            factory, weight=weights[name], sine=sine, cosine=cosine
        )
    combined = _sum_gradients(raw_gradients, weights)
    reconstruction_combined = _sum_gradients(
        {
            name: raw_gradients[name]
            for name in ("primary_reconstruction", "translation_only_auxiliary")
        },
        weights,
    )
    theta = (sine.detach(), cosine.detach())
    spatial_gradient = raw_gradients["spatial_regularization"]
    gradient_dot_toward_zero = float(
        sum(
            (gradient.double() * -coefficient.double()).sum()
            for gradient, coefficient in zip(spatial_gradient, theta, strict=True)
        ).cpu()
    )
    theta_norm = math.sqrt(sum(float(coefficient.double().square().sum()) for coefficient in theta))
    fitted = deformation.node_fourier_translation(times).detach().cpu().permute(1, 0, 2)
    metric_targets = targets.detach().to(device=fitted.device, dtype=fitted.dtype)
    registration_metrics = _fit_metrics(
        fitted.reshape(-1, 3), metric_targets.reshape(-1, 3)
    )
    edge_device = edges.to(restored.device)
    first, second = edge_device[:, 0], edge_device[:, 1]
    edge_weights = torch.exp(
        -(
            deformation.control_nodes[first] - deformation.control_nodes[second]
        ).square().sum(-1)
        / (2 * float(source_config["loss"]["spatial_sigma_mm"]) ** 2)
    )
    reconstruction_gradient_norm = _gradient_norm(reconstruction_combined)
    weighted_spatial_gradient = records["spatial_regularization"][
        "weighted_combined_fourier_translation_gradient_l2"
    ]
    weighted_registration_gradient = records["registration_displacement"][
        "weighted_combined_fourier_translation_gradient_l2"
    ]
    weighted_temporal_gradient = records["temporal_regularization"][
        "weighted_combined_fourier_translation_gradient_l2"
    ]
    raw_spatial_sum = spatial_weighted_sum()
    spatial_epsilon = float(source_config["loss"].get("spatial", {}).get("epsilon", 1e-8))
    normalized_from_sum = raw_spatial_sum / (edge_weights.sum() + spatial_epsilon)
    return {
        "phase_scope": list(phases),
        "spatial_reduction": {
            "mode": str(
                source_config["loss"].get("spatial", {}).get("reduction", "weighted_sum")
            ),
            "epsilon": float(
                source_config["loss"].get("spatial", {}).get("epsilon", 1e-8)
            ),
            "sum_edge_weights": float(edge_weights.sum().detach().cpu()),
            "raw_weighted_sum_loss": float(raw_spatial_sum.detach().cpu()),
            "normalized_weighted_mean_from_sum": float(normalized_from_sum.detach().cpu()),
            "selected_minus_normalized_mean": float(
                (records["spatial_regularization"]["raw_loss"] - normalized_from_sum)
                .detach()
                .cpu()
            ),
        },
        "components": records,
        "combined_current_objective": {
            "weighted_loss": sum(record["weighted_loss"] for record in records.values()),
            "combined_fourier_translation_gradient_l2": _gradient_norm(combined),
        },
        "spatial_gradient_direction": {
            "cosine_gradient_spatial_vs_theta_initialization": _cosine(spatial_gradient, theta),
            "cosine_negative_spatial_gradient_vs_negative_theta": _cosine(
                tuple(-value for value in spatial_gradient), tuple(-value for value in theta)
            ),
            "sign_convention": (
                "A negative gradient_dot_direction_toward_zero means raw spatial loss "
                "decreases to first order along theta(alpha)=(1-alpha)*theta_init."
            ),
            "gradient_dot_direction_toward_zero": gradient_dot_toward_zero,
            "unit_directional_derivative_toward_zero": (
                gradient_dot_toward_zero / theta_norm if theta_norm > 0 else None
            ),
        },
        "registration_conflict": {
            "fit_at_initialization": registration_metrics,
            "weighted_spatial_gradient_l2": records["spatial_regularization"][
                "weighted_combined_fourier_translation_gradient_l2"
            ],
            "weighted_registration_gradient_l2": weighted_registration_gradient,
            "weighted_temporal_gradient_l2": weighted_temporal_gradient,
            "primary_plus_weighted_auxiliary_gradient_l2": reconstruction_gradient_norm,
            "spatial_to_primary_plus_auxiliary_gradient_ratio": (
                weighted_spatial_gradient / reconstruction_gradient_norm
                if reconstruction_gradient_norm > 0
                else None
            ),
            "spatial_to_registration_gradient_ratio": (
                weighted_spatial_gradient / weighted_registration_gradient
                if weighted_registration_gradient > 0
                else None
            ),
            "spatial_to_temporal_gradient_ratio": (
                weighted_spatial_gradient / weighted_temporal_gradient
                if weighted_temporal_gradient > 0
                else None
            ),
            "automatic_answer_threshold": False,
        },
        "temporal_vs_spatial": {
            "weighted_temporal_loss": records["temporal_regularization"]["weighted_loss"],
            "weighted_spatial_loss": records["spatial_regularization"]["weighted_loss"],
            "weighted_temporal_gradient_l2": records["temporal_regularization"][
                "weighted_combined_fourier_translation_gradient_l2"
            ],
            "weighted_spatial_gradient_l2": records["spatial_regularization"][
                "weighted_combined_fourier_translation_gradient_l2"
            ],
        },
        "held_out_targets_accessed": False,
        "registration_manifest_hash": registration.manifest_hash,
    }


def _markdown(audit: dict[str, Any]) -> str:
    production = audit["production_spatial_regularizer"]
    lines = [
        "# Spatial Regularization at Minimum-Norm Fourier Initialization",
        "",
        "Optimizer-free development audit using observed phases only. Registration fields are "
        "pseudo-correspondence, not ground-truth motion.",
        "",
        "## Production equation",
        "",
        f"```text\n{production['equation']}\n```",
        "",
        f"- Reduction: `{production['reduction']}`",
        f"- Edge normalization: `{production['edge_weight_normalization']}`",
        f"- Raw units: `{production['raw_units']}`",
        f"- sigma: `{production['sigma_mm']}` mm",
        f"- Saved edges: `{production['edge_count']}`",
        "",
        "## Three-state observed-phase comparison",
        "",
        "| State | Raw mean (mm²) | Weighted mean | Raw/edges | Raw/sum(weights) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for state in audit["three_state_comparison"]:
        aggregate = state["aggregate"]
        lines.append(
            f"| {state['state']} | {aggregate['raw_spatial_loss_mm2']['mean']:.6g} | "
            f"{aggregate['weighted_spatial_loss']['mean']:.6g} | "
            f"{aggregate['raw_loss_divided_by_edge_count_mm2']['mean']:.6g} | "
            f"{aggregate['weighted_mean_divided_by_sum_weights_mm2']['mean']:.6g} |"
        )
    lines.extend(
        [
            "",
            "No production loss, graph, weight, sigma, optimizer, checkpoint, or registration "
            "artifact was modified. No automatic scientific conclusion threshold is encoded.",
            "",
        ]
    )
    return "\n".join(lines)


def audit_spatial_regularizer_at_fourier_initialization(
    *,
    source_run_directory: str | Path,
    registration_run_directory: str | Path,
    registration_artifact_directory: str | Path,
    fourier_initialization_directory: str | Path,
    subject_value: str,
    backend_name: str,
    project_root: str | Path,
    output_directory: str | Path,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Create an immutable optimizer-free audit; never modify any input artifact."""

    subject_id = normalize_subject_id(subject_value)
    source_run = Path(source_run_directory)
    registration_run = Path(registration_run_directory)
    registration_directory = Path(registration_artifact_directory)
    fourier_directory = Path(fourier_initialization_directory)
    output_directory = Path(output_directory)
    if output_directory.exists():
        raise FileExistsError(
            f"Refusing to overwrite spatial initialization audit: {output_directory}"
        )
    input_hashes_before = {
        "source_run": _directory_hashes(source_run),
        "registration_run": _directory_hashes(registration_run),
        "registration_artifact": _directory_hashes(registration_directory),
        "fourier_initialization": _directory_hashes(fourier_directory),
    }
    checkpoint, stage1_state, source_config, protocol = identify_end_stage1_checkpoint(
        source_run, subject_id=subject_id
    )
    checkpoint_hash = _sha256_file(checkpoint)
    registration = load_validated_registration(
        registration_directory, subject_id=subject_id, protocol=protocol
    )
    sine_init, cosine_init, fourier_diagnostic = load_fourier_initialization_artifact(
        fourier_directory,
        expected_subject_id=subject_id,
        expected_stage1_checkpoint_hash=checkpoint_hash,
        expected_registration_manifest_hash=registration.manifest_hash,
    )
    registration_comparison = _learned_run_comparison(
        registration_run,
        registration,
        subject_id=subject_id,
        label="registration_supervised_short",
    )
    source_comparison = _learned_run_comparison(
        source_run,
        registration,
        subject_id=subject_id,
        label="translation_only_auxiliary_short",
    )
    registration_config, _, registration_protocol = _load_run_contract(registration_run, subject_id)
    if registration_protocol != protocol:
        raise ValueError("Registration-supervised run phase protocol mismatch")
    nodes_stage1 = stage1_state["deformation"]["control_nodes"].detach().cpu().float()
    edges = stage1_state["regularizer_edges"].detach().cpu().long()
    sigma_mm = float(source_config["loss"]["spatial_sigma_mm"])
    spatial_weight = float(source_config["loss"]["spatial_weight"])
    if spatial_weight != 1e-4:
        raise ValueError("Spatial initialization audit requires the unchanged weight 1e-4")
    zeros = torch.zeros_like(sine_init)
    final_source = torch.load(
        source_run / "checkpoints" / "final.pt", map_location="cpu", weights_only=False
    )
    final_deformation = final_source["deformation"]
    three_states = [
        _motion_state_spatial_report(
            label="end_stage1_zero_fourier_motion",
            nodes=nodes_stage1,
            sine=zeros,
            cosine=zeros,
            edges=edges,
            sigma_mm=sigma_mm,
            spatial_weight=spatial_weight,
            total_frames=protocol.total_frames,
        ),
        _motion_state_spatial_report(
            label="final_translation_only_auxiliary_short",
            nodes=final_deformation["control_nodes"].detach().cpu().float(),
            sine=final_deformation["fourier_sine_coefficients"].detach().cpu().float(),
            cosine=final_deformation["fourier_cosine_coefficients"].detach().cpu().float(),
            edges=edges,
            sigma_mm=sigma_mm,
            spatial_weight=spatial_weight,
            total_frames=protocol.total_frames,
        ),
        _motion_state_spatial_report(
            label="minimum_norm_registration_fourier_initialization",
            nodes=nodes_stage1,
            sine=sine_init,
            cosine=cosine_init,
            edges=edges,
            sigma_mm=sigma_mm,
            spatial_weight=spatial_weight,
            total_frames=protocol.total_frames,
        ),
    ]
    restored = restore_subject_run(
        source_run,
        backend_name=backend_name,
        project_root=project_root,
        checkpoint=checkpoint,
        device_override=device_override,
    )
    with torch.no_grad():
        restored.deformation.fourier_sine_coefficients.copy_(sine_init.to(restored.device))
        restored.deformation.fourier_cosine_coefficients.copy_(cosine_init.to(restored.device))
    sampled_targets = sample_registration_targets(registration, nodes_stage1)
    with np.load(
        fourier_directory / "sampled_registration_targets.npz", allow_pickle=False
    ) as stored:
        stored_nodes = torch.from_numpy(np.array(stored["control_nodes_mm"], copy=True))
        stored_targets = torch.from_numpy(np.array(stored["displacement_targets_mm"], copy=True))
    if not _tensor_content_equal(stored_nodes, nodes_stage1):
        raise ValueError("Fourier initialization Stage-1 control nodes mismatch")
    if not _tensor_content_equal(stored_targets, sampled_targets):
        raise ValueError("Fourier initialization sampled registration targets mismatch")
    gradient_audit = _minimum_norm_gradient_audit(
        restored,
        registration,
        sampled_targets,
        edges,
        source_config,
        registration_config,
    )
    input_hashes_after = {
        "source_run": _directory_hashes(source_run),
        "registration_run": _directory_hashes(registration_run),
        "registration_artifact": _directory_hashes(registration_directory),
        "fourier_initialization": _directory_hashes(fourier_directory),
    }
    if input_hashes_before != input_hashes_after:
        raise RuntimeError("An input checkpoint or artifact changed during the audit")
    edge_count = int(edges.shape[0])
    audit = {
        "schema_version": SPATIAL_AUDIT_SCHEMA_VERSION,
        "status": "complete",
        "subject_id": subject_id,
        "backend": restored.backend.identifier,
        "paper_eligible": False,
        "production_spatial_regularizer": {
            "production_function": "spatial_motion_smoothness_loss",
            "equation": (
                "sum_(j,k in E) exp(-||C_j-C_k||^2/(2*sigma_mm^2)) * ||DeltaC_j-DeltaC_k||_2^2"
            ),
            "displacement_difference": (
                "squared Euclidean vector norm; xyz squared components summed"
            ),
            "edge_weight_equation": "exp(-squared physical-mm node distance/(2*sigma_mm^2))",
            "sigma_mm": sigma_mm,
            "edge_weight_normalization": "none",
            "reduction": "distance-weighted SUM over unique saved graph edges",
            "division_by_edge_count": False,
            "division_by_sum_edge_weights": False,
            "xyz_components_averaged": False,
            "raw_units": "mm^2",
            "edge_count": edge_count,
            "control_node_count": int(nodes_stage1.shape[0]),
            "graph_density_dependence": (
                "Unnormalized accumulation grows with additional nonzero-difference edges; "
                "node count and graph density therefore affect scale."
            ),
            "spatial_weight": spatial_weight,
            "production_behavior_modified": False,
        },
        "three_state_comparison": three_states,
        "gradient_audit_at_minimum_norm_initialization": gradient_audit,
        "learned_short_run_registration_context": {
            "translation_only_auxiliary_short": source_comparison,
            "registration_supervised_short": registration_comparison,
        },
        "fourier_initialization": {
            "directory": str(fourier_directory),
            "artifact_hash": fourier_diagnostic["artifact_hash"],
            "coefficient_artifact_hash": fourier_diagnostic["coefficient_artifact_hash"],
        },
        "input_integrity": {
            "hashes_unchanged": True,
            "stage1_checkpoint_sha256": checkpoint_hash,
            "registration_manifest_hash": registration.manifest_hash,
        },
        "governance": {
            "classification_scope": "development_spatial_regularizer_initialization_audit",
            "observed_normalized_indices": list(protocol.observed_normalized_indices),
            "audited_image_phases": list(EXPECTED_TARGETS),
            "held_out_targets_accessed": False,
            "hidden_es_accessed": False,
            "optimizer_constructed": False,
            "optimizer_step_performed": False,
            "checkpoint_written": False,
            "input_artifact_modified": False,
            "automatic_answer_threshold": False,
        },
        "environment": environment_report(),
    }
    output_directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_directory.name}-", dir=output_directory.parent)
    )
    try:
        (temporary / "spatial_regularizer_initialization_audit.json").write_text(
            json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8"
        )
        (temporary / "spatial_regularizer_initialization_audit.md").write_text(
            _markdown(audit), encoding="utf-8"
        )
        (temporary / "input_hashes.json").write_text(
            json.dumps(input_hashes_before, indent=2, sort_keys=True), encoding="utf-8"
        )
        os.replace(temporary, output_directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {"output_directory": str(output_directory), **audit}


def preflight_graph_normalized_spatial_experiment(
    config_path: str | Path,
    *,
    source_run_directory: str | Path,
    registration_artifact_directory: str | Path,
    fourier_initialization_directory: str | Path,
    subject_value: str,
    backend_name: str,
    project_root: str | Path,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Evaluate zero and fitted Fourier states in memory without constructing an optimizer."""

    config_path = Path(config_path)
    config = load_config(config_path)
    parent = load_config(
        config_path.parent
        / "hpc_h100_patient001_node_fourier_spatial_1e4_translation_aux_regdisp_motion_audit.yaml"
    )
    differences = validate_spatial_mean_config(parent, config)
    apply_physical_coordinate_contract(config)
    selected = select_smoke_backend(backend_name, project_root)
    config["render"]["backend"] = selected.identifier
    subject_id = normalize_subject_id(subject_value)
    source_run_directory = Path(source_run_directory)
    missing_contract = [
        name
        for name in ("resolved_config.yaml", "run_manifest.json")
        if not (source_run_directory / name).is_file()
    ]
    if missing_contract:
        raise FileNotFoundError(
            "Stage-1 source run is invalid or unset: "
            f"{source_run_directory.resolve()}. Missing {', '.join(missing_contract)}. "
            "Pass the exact run recorded in the Fourier diagnostic, normally "
            "$SCGS_TRANSLATION_AUX_SHORT, using --stage1-source-run-dir."
        )
    checkpoint, stage1_state, _, source_protocol = identify_end_stage1_checkpoint(
        source_run_directory, subject_id=subject_id
    )
    checkpoint_hash = _sha256_file(checkpoint)
    configure_determinism(int(config["experiment"]["seed"]), deterministic=True)
    subject = dataset_from_mapping(config).load_subject(subject_id)
    components = build_subject_components(
        config,
        subject,
        backend_name,
        project_root,
        device_override=device_override,
        backend_selection=selected,
    )
    if components.protocol != source_protocol:
        raise ValueError("Spatial-mean preflight/source-run phase protocol mismatch")
    if components.protocol.es_normalized_index in components.protocol.observed_normalized_indices:
        raise RuntimeError("Spatial-mean preflight requires hidden end systole")
    if components.registration_fields is None:
        raise RuntimeError("Spatial-mean preflight requires authenticated registration fields")
    configured_registration = Path(
        config["loss"]["registration_displacement"]["artifact"]
    ).resolve()
    if configured_registration != Path(registration_artifact_directory).resolve():
        raise ValueError("Registration artifact argument differs from configured artifact")
    sine, cosine, fourier_diagnostic = load_fourier_initialization_artifact(
        fourier_initialization_directory,
        expected_subject_id=subject_id,
        expected_stage1_checkpoint_hash=checkpoint_hash,
        expected_registration_manifest_hash=components.registration_fields.manifest_hash,
    )
    components.deformation.load_state_dict(stage1_state["deformation"])
    components.deformation.eval()
    edges = stage1_state["regularizer_edges"].to(components.device)
    expected_edges = control_node_edges(
        components.deformation.control_nodes.detach(), components.regularizers.graph_neighbors
    )
    if not torch.equal(edges, expected_edges):
        raise ValueError("Saved Stage-1 graph differs from the unchanged production graph")
    restored = RestoredSubjectRun(
        Path(source_run_directory),
        config,
        subject,
        components.protocol,
        components.deformation,
        components.renderer,
        selected,
        components.device,
        components.render_affine,
        checkpoint,
        components.feature_correspondence,
        components.registration_fields,
    )
    nodes = components.deformation.control_nodes.detach().cpu()
    targets = sample_registration_targets(components.registration_fields, nodes)
    with np.load(
        Path(fourier_initialization_directory) / "sampled_registration_targets.npz",
        allow_pickle=False,
    ) as stored:
        stored_nodes = torch.from_numpy(np.array(stored["control_nodes_mm"], copy=True))
        stored_targets = torch.from_numpy(
            np.array(stored["displacement_targets_mm"], copy=True)
        )
    nodes_match_exactly = _tensor_content_equal(stored_nodes, nodes)
    target_sampling_comparison = _cross_device_target_comparison(stored_targets, targets)
    if not nodes_match_exactly:
        raise ValueError(
            "Fourier artifact control nodes do not exactly match the authenticated Stage-1 "
            "checkpoint"
        )
    if not target_sampling_comparison["within_tolerance"]:
        raise ValueError(
            "CUDA-resampled registration targets differ materially from the authenticated "
            f"Fourier artifact targets: {target_sampling_comparison}"
        )

    coefficient_pairs = {
        "zero_fourier_initialization": (torch.zeros_like(sine), torch.zeros_like(cosine)),
        "minimum_norm_registration_fourier_in_memory": (sine, cosine),
    }
    states: dict[str, Any] = {}
    for label, (state_sine, state_cosine) in coefficient_pairs.items():
        with torch.no_grad():
            components.deformation.fourier_sine_coefficients.copy_(
                state_sine.to(components.device)
            )
            components.deformation.fourier_cosine_coefficients.copy_(
                state_cosine.to(components.device)
            )
        states[label] = _minimum_norm_gradient_audit(
            restored,
            components.registration_fields,
            targets,
            edges,
            config,
            config,
        )

    minimum_norm = states["minimum_norm_registration_fourier_in_memory"]
    normalized = minimum_norm["components"]["spatial_regularization"]["raw_loss"]
    weight_sum = minimum_norm["spatial_reduction"]["sum_edge_weights"]
    old_sum = minimum_norm["spatial_reduction"]["raw_weighted_sum_loss"]
    normalized_from_sum = minimum_norm["spatial_reduction"][
        "normalized_weighted_mean_from_sum"
    ]
    return {
        "status": "complete",
        "subject_id": subject_id,
        "backend": selected.identifier,
        "spatial_reduction": "weighted_mean",
        "spatial_weight": float(config["loss"]["spatial_weight"]),
        "config_differences": {
            path: {"parent": before, "candidate": after}
            for path, (before, after) in differences.items()
        },
        "states": states,
        "minimum_norm_normalization_check": {
            "measured_old_weighted_sum_loss": old_sum,
            "sum_edge_weights": weight_sum,
            "measured_normalized_weighted_mean_loss": normalized,
            "independent_old_sum_divided_by_weight_sum_plus_epsilon": normalized_from_sum,
            "absolute_equivalence_error": abs(normalized - normalized_from_sum),
        },
        "fourier_initialization": {
            "use": "preflight_in_memory_only",
            "loaded_into_training": False,
            "artifact_hash": fourier_diagnostic["artifact_hash"],
        },
        "artifact_runtime_equivalence": {
            "control_nodes_exactly_equal": nodes_match_exactly,
            "registration_target_sampling": target_sampling_comparison,
            "comparison_reason": (
                "Authenticated targets were stored after CPU sampling; runtime preflight "
                "targets are sampled by the equivalent CUDA interpolation path."
            ),
        },
        "governance": {
            "paper_eligible": False,
            "automatic_hyperparameter_selection": False,
            "observed_normalized_indices": list(components.protocol.observed_normalized_indices),
            "held_out_targets_accessed": False,
            "hidden_es_accessed": False,
            "optimizer_constructed": False,
            "optimizer_step_performed": False,
            "artifact_written": False,
            "success_threshold_encoded": False,
        },
    }
