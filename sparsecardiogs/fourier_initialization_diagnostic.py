"""Observed-only minimum-norm fitting of the existing node-Fourier motion basis.

This module is deliberately analytical: it does not load cine images, construct an optimizer,
call backward, or modify a SparseCardioGS checkpoint. Registration fields are frozen
pseudo-correspondences rather than ground-truth cardiac motion.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import Tensor

from sparsecardiogs.config import load_config
from sparsecardiogs.data import PhaseProtocol
from sparsecardiogs.environment import environment_report
from sparsecardiogs.losses import spatial_motion_smoothness_loss, temporal_acceleration_loss
from sparsecardiogs.models import PeriodicTimeEncoding, evaluate_node_fourier_translation
from sparsecardiogs.optimization import CHECKPOINT_SCHEMA_VERSION, OptimizationStage
from sparsecardiogs.registration import (
    COORDINATE_CONTRACT,
    FrozenRegistrationFields,
    affine_fingerprint,
    displacement_fit_metrics,
    load_registration_artifact,
)

DIAGNOSTIC_SCHEMA_VERSION = 1
EXPECTED_OBSERVED = (0, 5, 10, 15, 20, 25)
EXPECTED_TARGETS = EXPECTED_OBSERVED[1:]
EXPECTED_HARMONICS = 6
EXPECTED_NODES = 1024
EXPECTED_GAUSSIANS = 8192


def _normalize_subject_id(value: str) -> str:
    candidate = str(value).lower().removeprefix("patient").zfill(3)
    if len(candidate) != 3 or not candidate.isdigit():
        raise ValueError(f"Invalid ACDC subject identifier: {value}")
    return candidate


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _tensor_hash(value: Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _configuration_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(yaml.safe_dump(config, sort_keys=True).encode("utf-8")).hexdigest()


def phase_times(phases: tuple[int, ...], total_frames: int) -> Tensor:
    """Apply the model's exact phase-index divided by total-frame convention."""

    if total_frames <= 0:
        raise ValueError("total_frames must be positive")
    if any(phase < 0 or phase >= total_frames for phase in phases):
        raise ValueError("Phase index is outside the cardiac cycle")
    return torch.tensor(phases, dtype=torch.float32) / total_frames


def fourier_design_matrix(times: Tensor, harmonics: int = EXPECTED_HARMONICS) -> Tensor:
    """Build `[sin(1..M), cos(1..M)-1]` using the actual model time encoder."""

    if harmonics != EXPECTED_HARMONICS:
        raise ValueError("This diagnostic requires exactly six Fourier harmonics")
    encoding = PeriodicTimeEncoding(harmonics)
    encoded = encoding(torch.as_tensor(times, dtype=torch.float32))
    return torch.cat((encoded[..., 0::2], encoded[..., 1::2] - 1), dim=-1).to(torch.float64)


def design_matrix_diagnostics(matrix: Tensor) -> dict[str, Any]:
    """Report rank and conditioning without claiming underdetermined identifiability."""

    matrix = torch.as_tensor(matrix, dtype=torch.float64)
    singular = torch.linalg.svdvals(matrix)
    rank = int(torch.linalg.matrix_rank(matrix).item())
    nonzero = singular[:rank]
    eigenvalues = torch.linalg.eigvalsh(matrix @ matrix.T)
    return {
        "shape": list(matrix.shape),
        "rank": rank,
        "number_of_unknown_coefficients": int(matrix.shape[1]),
        "number_of_observed_constraints_per_component": int(matrix.shape[0]),
        "null_space_dimension": int(matrix.shape[1] - rank),
        "singular_values": singular.tolist(),
        "largest_singular_value": float(nonzero.max()),
        "smallest_nonzero_singular_value": float(nonzero.min()),
        "condition_number_nonzero": float(nonzero.max() / nonzero.min()),
        "b_b_transpose_eigenvalues": eigenvalues.tolist(),
        "rows_linearly_independent": rank == matrix.shape[0],
        "uniquely_identifiable": False,
    }


def minimum_norm_coefficients(
    matrix: Tensor,
    targets: Tensor,
    *,
    rcond: float = 1e-12,
) -> tuple[Tensor, Tensor]:
    """Return Moore-Penrose minimum-L2-norm sine/cosine coefficient tensors."""

    matrix = torch.as_tensor(matrix, dtype=torch.float64)
    targets = torch.as_tensor(targets, dtype=torch.float64)
    if matrix.shape != (targets.shape[1], 2 * EXPECTED_HARMONICS):
        raise ValueError("Design matrix and target phase dimensions are inconsistent")
    if targets.ndim != 3 or targets.shape[-1] != 3:
        raise ValueError("Registration targets must have shape [nodes, phases, 3]")
    if rcond <= 0:
        raise ValueError("pseudoinverse rcond must be positive")
    coefficients = torch.einsum("uk,jkc->juc", torch.linalg.pinv(matrix, rtol=rcond), targets)
    sine = coefficients[:, :EXPECTED_HARMONICS].to(torch.float32).contiguous()
    cosine = coefficients[:, EXPECTED_HARMONICS:].to(torch.float32).contiguous()
    return sine, cosine


def evaluate_coefficients(times: Tensor, sine: Tensor, cosine: Tensor) -> Tensor:
    """Evaluate through the same functional path used by PeriodicGaussianDeformation."""

    encoding = PeriodicTimeEncoding(sine.shape[1]).to(device=sine.device)
    return evaluate_node_fourier_translation(times.to(sine.device), encoding, sine, cosine)


def _magnitude_summary(vectors: Tensor) -> dict[str, float]:
    magnitudes = torch.linalg.vector_norm(vectors.detach().double(), dim=-1).reshape(-1)
    return {
        "mean": float(magnitudes.mean()),
        "median": float(magnitudes.median()),
        "p95": float(torch.quantile(magnitudes, 0.95)),
        "maximum": float(magnitudes.max()),
    }


def _scalar_summary(values: Tensor) -> dict[str, float]:
    values = values.detach().double().reshape(-1)
    return {
        "mean": float(values.mean()),
        "median": float(values.median()),
        "p95": float(torch.quantile(values, 0.95)),
        "maximum": float(values.max()),
    }


def _fit_metrics(predicted: Tensor, target: Tensor) -> dict[str, Any]:
    metrics = displacement_fit_metrics(predicted, target)
    error = torch.linalg.vector_norm(predicted.detach() - target.detach(), dim=-1)
    target_magnitude = torch.linalg.vector_norm(target.detach(), dim=-1)
    predicted_magnitude = torch.linalg.vector_norm(predicted.detach(), dim=-1)
    return {
        **metrics,
        "registration_median_displacement_mm": float(target_magnitude.median().cpu()),
        "registration_maximum_displacement_mm": float(target_magnitude.max().cpu()),
        "predicted_median_displacement_mm": float(predicted_magnitude.median().cpu()),
        "predicted_maximum_displacement_mm": float(predicted_magnitude.max().cpu()),
        "endpoint_error_maximum_mm": float(error.max().cpu()),
    }


def _protocol_from_mapping(value: dict[str, Any]) -> PhaseProtocol:
    return PhaseProtocol(
        total_frames=int(value["total_frames"]),
        original_ed_index=int(value["original_ed_index"]),
        original_es_index=int(value["original_es_index"]),
        observed_normalized_indices=tuple(value["observed_normalized_indices"]),
        held_out_normalized_indices=tuple(value["held_out_normalized_indices"]),
        observed_original_indices=tuple(value["observed_original_indices"]),
        held_out_original_indices=tuple(value["held_out_original_indices"]),
        protocol_name=str(value["protocol_name"]),
        seed=value.get("seed"),
    )


def _load_run_contract(
    run_directory: Path, subject_id: str
) -> tuple[dict[str, Any], dict[str, Any], PhaseProtocol]:
    config_path = run_directory / "resolved_config.yaml"
    manifest_path = run_directory / "run_manifest.json"
    if not config_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Source run lacks resolved_config.yaml or run_manifest.json")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("configuration_hash") != _configuration_hash(config):
        raise ValueError("Source run configuration hash mismatch")
    if manifest.get("subject_id") != subject_id:
        raise ValueError("Source run subject mismatch")
    if config.get("governance", {}).get("role") != "development":
        raise PermissionError("Fourier fitting is development-only")
    if config.get("governance", {}).get("automatic_hyperparameter_selection") is not False:
        raise PermissionError("Automatic hyperparameter selection must be disabled")
    if config.get("runtime", {}).get("profile_is_paper_eligible") is not False:
        raise PermissionError("Source run must be paper_eligible=false")
    if config.get("runtime", {}).get("coordinate_contract") != COORDINATE_CONTRACT:
        raise ValueError("Source run physical coordinate contract mismatch")
    if int(config.get("experiment", {}).get("seed", -1)) != 2026:
        raise ValueError("Source run seed must be 2026")
    model = config["model"]
    if int(model["initial_gaussians"]) != EXPECTED_GAUSSIANS:
        raise ValueError("Source run must contain 8192 Gaussians")
    if int(model["control_nodes"]) != EXPECTED_NODES:
        raise ValueError("Source run must contain 1024 control nodes")
    if int(model["time_frequencies"]) != EXPECTED_HARMONICS:
        raise ValueError("Source run must use six Fourier harmonics")
    if int(model["node_neighbors"]) != 8:
        raise ValueError("Source run must use eight control-node neighbors")
    if model["motion"]["translation_mode"] != "node_fourier":
        raise ValueError("Source run must use node_fourier translation")
    if model["motion"]["scale_mode"] != "volume_preserving":
        raise ValueError("Source run must use volume_preserving dynamic scale")
    auxiliary = config["loss"]["reconstruction"]["translation_only_auxiliary"]
    if auxiliary != {"enabled": True, "weight": 0.5, "gradient_scope": "motion_only"}:
        raise ValueError("Source run translation-only auxiliary lineage mismatch")
    if float(config["loss"]["spatial_weight"]) != 1e-4:
        raise ValueError("Source run must use the validated spatial weight 1e-4")
    stages = config["optimization"]["stages"]
    if (
        int(stages["canonical_ed_iterations"]),
        int(stages["motion_iterations"]),
        int(stages["joint_iterations"]),
    ) != (200, 800, 800):
        raise ValueError("Source run must use the validated 200/800/800 diagnostic schedule")
    protocol = _protocol_from_mapping(manifest["protocol"])
    if protocol.observed_normalized_indices != EXPECTED_OBSERVED:
        raise ValueError("Source run observed-phase list mismatch")
    if protocol.total_frames != 30:
        raise ValueError("Validated patient001 diagnostic requires exactly 30 phases")
    if protocol.es_normalized_index in protocol.observed_normalized_indices:
        raise RuntimeError("Hidden end systole is forbidden in this diagnostic")
    return config, manifest, protocol


def identify_end_stage1_checkpoint(
    run_directory: str | Path,
    *,
    subject_id: str,
) -> tuple[Path, dict[str, Any], dict[str, Any], PhaseProtocol]:
    """Identify the unique pre-motion checkpoint entirely from saved metadata."""

    subject_id = _normalize_subject_id(subject_id)
    run_directory = Path(run_directory)
    config, manifest, protocol = _load_run_contract(run_directory, subject_id)
    stage1_iterations = int(config["optimization"]["stages"]["canonical_ed_iterations"])
    if stage1_iterations != 200:
        raise ValueError("Validated source run must end Stage 1 after 200 iterations")
    candidates: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted((run_directory / "checkpoints").glob("iteration_*.pt")):
        state = torch.load(path, map_location="cpu", weights_only=False)
        if (
            state.get("next_iteration") == stage1_iterations
            and state.get("stage") == OptimizationStage.CANONICAL_ED.value
        ):
            candidates.append((path, state))
    if len(candidates) != 1:
        raise RuntimeError(
            "Could not identify exactly one end-Stage-1 checkpoint from checkpoint metadata"
        )
    path, state = candidates[0]
    if state.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Stage-1 checkpoint schema is unsupported")
    if state.get("configuration_hash") != manifest["configuration_hash"]:
        raise ValueError("Stage-1 checkpoint configuration hash mismatch")
    if state.get("subject_id") != subject_id:
        raise ValueError("Stage-1 checkpoint subject mismatch")
    if state.get("protocol") != asdict(protocol):
        raise ValueError("Stage-1 checkpoint phase protocol mismatch")
    if state.get("translation_mode") != "node_fourier":
        raise ValueError("Stage-1 checkpoint translation mode mismatch")
    deformation = state.get("deformation", {})
    sine = deformation.get("fourier_sine_coefficients")
    cosine = deformation.get("fourier_cosine_coefficients")
    nodes = deformation.get("control_nodes")
    if nodes is None or tuple(nodes.shape) != (EXPECTED_NODES, 3):
        raise ValueError("Stage-1 control-node shape mismatch")
    if sine is None or cosine is None or tuple(sine.shape) != (EXPECTED_NODES, 6, 3):
        raise ValueError("Stage-1 Fourier coefficient shape mismatch")
    if torch.count_nonzero(sine).item() or torch.count_nonzero(cosine).item():
        raise ValueError("Stage-1 Fourier motion is nonzero; motion may already have started")
    edges = state.get("regularizer_edges")
    if edges is None:
        raise ValueError("Stage-1 checkpoint lacks the saved training regularizer graph")
    return path, state, config, protocol


def _registration_affine(directory: Path) -> np.ndarray:
    manifest = json.loads((directory / "registration_manifest.json").read_text(encoding="utf-8"))
    record = manifest.get("fields", {}).get("0")
    if not isinstance(record, dict):
        raise ValueError("Registration artifact lacks the ED field record")
    with np.load(directory / record["displacement_file"], allow_pickle=False) as values:
        return np.asarray(values["processed_affine"], dtype=np.float64)


def _validate_all_registration_file_hashes(directory: Path, manifest: dict[str, Any]) -> None:
    for phase, record in manifest.get("fields", {}).items():
        if not isinstance(record, dict):
            raise ValueError(f"Registration field record is invalid for phase {phase}")
        for key, filename in record.items():
            if not key.endswith("_file"):
                continue
            hash_key = f"{key[:-5]}_sha256"
            expected = record.get(hash_key)
            path = directory / str(filename)
            if not path.is_file() or expected is None or _sha256_file(path) != expected:
                raise ValueError(
                    f"Registration artifact file hash mismatch for phase {phase}: {key}"
                )


def load_validated_registration(
    directory: str | Path,
    *,
    subject_id: str,
    protocol: PhaseProtocol,
) -> FrozenRegistrationFields:
    """Validate manifest/config/file hashes and load only frozen displacement fields."""

    directory = Path(directory)
    manifest = json.loads((directory / "registration_manifest.json").read_text(encoding="utf-8"))
    registration_config_path = directory / "resolved_config.yaml"
    if not registration_config_path.is_file():
        raise FileNotFoundError("Registration artifact lacks resolved_config.yaml")
    registration_config = yaml.safe_load(registration_config_path.read_text(encoding="utf-8"))
    if manifest.get("configuration_hash") != _configuration_hash(registration_config):
        raise ValueError("Registration artifact configuration hash mismatch")
    _validate_all_registration_file_hashes(directory, manifest)
    affine = _registration_affine(directory)
    return load_registration_artifact(
        directory,
        device=torch.device("cpu"),
        dtype=torch.float32,
        expected_subject_id=subject_id,
        expected_observed_indices=protocol.observed_normalized_indices,
        expected_processed_affine=affine,
    )


def sample_registration_targets(
    fields: FrozenRegistrationFields,
    control_nodes_mm: Tensor,
    phases: tuple[int, ...] = EXPECTED_TARGETS,
) -> Tensor:
    """Reuse FrozenRegistrationFields physical-affine sampling for Stage-1 nodes."""

    if phases != EXPECTED_TARGETS:
        raise ValueError("Registration target phases must be exactly 5,10,15,20,25")
    return torch.stack(
        [fields.target_for_nodes(phase, control_nodes_mm.detach()) for phase in phases], dim=1
    )


def _coefficient_diagnostics(sine: Tensor, cosine: Tensor) -> dict[str, Any]:
    sine_energy = sine.double().square().sum()
    cosine_energy = cosine.double().square().sum()
    per_harmonic = []
    for index in range(EXPECTED_HARMONICS):
        sine_vectors = sine[:, index]
        cosine_vectors = cosine[:, index]
        per_harmonic.append(
            {
                "harmonic": index + 1,
                "sine_vector_magnitude_mm": _magnitude_summary(sine_vectors),
                "cosine_vector_magnitude_mm": _magnitude_summary(cosine_vectors),
                "joint_squared_energy_mm2": float(
                    sine_vectors.double().square().sum() + cosine_vectors.double().square().sum()
                ),
            }
        )
    total = sine_energy + cosine_energy
    high = sum(item["joint_squared_energy_mm2"] for item in per_harmonic[3:])
    return {
        "total_sine_coefficient_l2_mm": float(sine_energy.sqrt()),
        "total_cosine_coefficient_l2_mm": float(cosine_energy.sqrt()),
        "combined_coefficient_l2_mm": float(total.sqrt()),
        "total_squared_coefficient_energy_mm2": float(total),
        "high_frequency_squared_energy_mm2": high,
        "high_frequency_energy_fraction": high / max(float(total), 1e-30),
        "high_frequency_harmonics": [4, 5, 6],
        "per_harmonic": per_harmonic,
    }


def _spatial_diagnostics(
    nodes: Tensor,
    edges: Tensor,
    sigma_mm: float,
    observed_targets: Tensor,
    observed_fit: Tensor,
    dense_fit: Tensor,
) -> dict[str, Any]:
    def values(sequence: Tensor) -> Tensor:
        return torch.stack(
            [spatial_motion_smoothness_loss(nodes, item, edges, sigma_mm) for item in sequence]
        )

    target_values = values(observed_targets.permute(1, 0, 2))
    fitted_observed_values = values(observed_fit)
    dense_values = values(dense_fit)
    return {
        "graph_source": "saved_end_stage1_training_regularizer_edges",
        "edge_count": int(edges.shape[0]),
        "sigma_mm": sigma_mm,
        "registration_targets_observed_times": _scalar_summary(target_values),
        "minimum_norm_fit_observed_times": _scalar_summary(fitted_observed_values),
        "minimum_norm_fit_dense_times": _scalar_summary(dense_values),
        "observed_fit_minus_registration_per_phase": (
            fitted_observed_values - target_values
        ).tolist(),
    }


def _trajectory_diagnostics(
    sine: Tensor,
    cosine: Tensor,
    observed_targets: Tensor,
    total_frames: int,
    temporal_step: float,
) -> tuple[dict[str, Any], Tensor, Tensor]:
    dense_times = torch.linspace(0.0, 1.0, 121, dtype=torch.float32)
    dense = evaluate_coefficients(dense_times, sine, cosine)
    magnitudes = torch.linalg.vector_norm(dense.double(), dim=-1)
    per_time = [
        {"normalized_time": float(time), **_scalar_summary(magnitude)}
        for time, magnitude in zip(dense_times, magnitudes, strict=True)
    ]
    node_maximum = magnitudes.max(dim=0).values
    observed_maximum = torch.linalg.vector_norm(observed_targets.double(), dim=-1).max(dim=1).values
    overshoot = node_maximum / (observed_maximum + 1e-8)
    first = dense[1:] - dense[:-1]
    second = dense[2:] - 2 * dense[1:-1] + dense[:-2]
    midpoint_phase_values = (2.5, 7.5, 12.5, 17.5, 22.5, 27.5)
    midpoint_times = torch.tensor(midpoint_phase_values, dtype=torch.float32) / total_frames
    midpoint = evaluate_coefficients(midpoint_times, sine, cosine)

    def displacement(time: Tensor) -> Tensor:
        return evaluate_coefficients(time, sine, cosine)

    temporal_value = temporal_acceleration_loss(displacement, dense_times, temporal_step)
    return (
        {
            "dense_time_samples": 121,
            "normalized_time_spacing": 1 / 120,
            "per_time_displacement_mm": per_time,
            "overall_displacement_mm": _scalar_summary(magnitudes),
            "per_node_maximum_displacement_mm": _scalar_summary(node_maximum),
            "anchor_error_t0_maximum_mm": float(
                torch.linalg.vector_norm(dense[0].double(), dim=-1).max()
            ),
            "cycle_closure_error_t1_maximum_mm": float(
                torch.linalg.vector_norm(dense[-1].double(), dim=-1).max()
            ),
            "overshoot": {
                "epsilon_mm": 1e-8,
                **_scalar_summary(overshoot),
                "fraction_above_1_25": float((overshoot > 1.25).double().mean()),
                "fraction_above_1_5": float((overshoot > 1.5).double().mean()),
                "fraction_above_2_0": float((overshoot > 2.0).double().mean()),
            },
            "between_observation_midpoints": [
                {
                    "interval": interval,
                    "normalized_time": float(time),
                    **_magnitude_summary(vectors),
                }
                for interval, time, vectors in zip(
                    ("0_to_5", "5_to_10", "10_to_15", "15_to_20", "20_to_25", "25_to_0"),
                    midpoint_times,
                    midpoint,
                    strict=True,
                )
            ],
            "normalized_time_first_difference_mm": _magnitude_summary(first),
            "normalized_time_second_difference_mm": _magnitude_summary(second),
            "existing_temporal_regularization_functional": float(temporal_value),
            "temporal_regularization_step": temporal_step,
        },
        dense_times,
        dense,
    )


def _learned_run_comparison(
    run_directory: Path,
    fields: FrozenRegistrationFields,
    *,
    subject_id: str,
    label: str,
) -> dict[str, Any]:
    config, manifest, protocol = _load_run_contract(run_directory, subject_id)
    checkpoint = run_directory / "checkpoints" / "final.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Comparison run lacks final checkpoint: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"{label} final checkpoint schema is unsupported")
    if state.get("configuration_hash") != manifest["configuration_hash"]:
        raise ValueError(f"{label} final checkpoint configuration hash mismatch")
    if state.get("subject_id") != subject_id or state.get("protocol") != asdict(protocol):
        raise ValueError(f"{label} final checkpoint subject/protocol mismatch")
    if state.get("translation_mode") != "node_fourier":
        raise ValueError(f"{label} final checkpoint must use node_fourier translation")
    expected_registration_hash = (
        fields.manifest_hash if label == "registration_supervised_short" else None
    )
    if state.get("registration_manifest_hash") != expected_registration_hash:
        raise ValueError(f"{label} registration manifest lineage mismatch")
    deformation = state["deformation"]
    nodes = deformation["control_nodes"].detach().float()
    sine = deformation["fourier_sine_coefficients"].detach().float()
    cosine = deformation["fourier_cosine_coefficients"].detach().float()
    targets = sample_registration_targets(fields, nodes)
    predicted = evaluate_coefficients(
        phase_times(EXPECTED_TARGETS, protocol.total_frames), sine, cosine
    )
    per_phase = [
        {"normalized_phase_index": phase, **_fit_metrics(prediction, targets[:, index])}
        for index, (phase, prediction) in enumerate(zip(EXPECTED_TARGETS, predicted, strict=True))
    ]
    return {
        "label": label,
        "run_directory": str(run_directory),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256_file(checkpoint),
        "per_phase": per_phase,
        "aggregate": {
            "mean_endpoint_error_mm": sum(item["endpoint_error_mean_mm"] for item in per_phase)
            / len(per_phase),
            "mean_vector_cosine": sum(item["vector_cosine_mean"] for item in per_phase)
            / len(per_phase),
            "mean_magnitude_ratio": sum(item["magnitude_ratio"] for item in per_phase)
            / len(per_phase),
            "mean_predicted_displacement_mm": sum(
                item["predicted_mean_displacement_mm"] for item in per_phase
            )
            / len(per_phase),
        },
        "held_out_targets_accessed": False,
        "configuration_hash": manifest["configuration_hash"],
        "registration_manifest_hash_expected_by_checkpoint": state.get(
            "registration_manifest_hash"
        ),
        "source_config": config["experiment"]["name"],
    }


def _markdown(diagnostic: dict[str, Any]) -> str:
    design = diagnostic["design_matrix"]
    fit = diagnostic["observed_phase_fit"]
    trajectory = diagnostic["continuous_trajectory"]
    lines = [
        "# Minimum-Norm Registration Fourier Diagnostic",
        "",
        "Development-only analytical diagnostic. Registration displacement is frozen "
        "pseudo-correspondence, not ground-truth cardiac motion. No cine image, hidden phase, "
        "optimizer, backward pass, or training step was used.",
        "",
        "## Design matrix",
        "",
        f"- Shape: `{design['shape']}`",
        f"- Rank: `{design['rank']}`; null-space dimension: `{design['null_space_dimension']}`",
        f"- Nonzero-singular-value condition number: `{design['condition_number_nonzero']:.8g}`",
        f"- Rows linearly independent: `{design['rows_linearly_independent']}`",
        "- The underdetermined coefficients are not uniquely identifiable; the stored solution "
        "is the unique Moore-Penrose minimum-L2-norm solution.",
        "",
        "## Observed registration fit",
        "",
        "| Phase | Target mean (mm) | Fit mean (mm) | Endpoint mean (mm) | Cosine | Ratio |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in fit["per_phase"]:
        lines.append(
            f"| {item['normalized_phase_index']} | "
            f"{item['registration_mean_displacement_mm']:.6g} | "
            f"{item['predicted_mean_displacement_mm']:.6g} | "
            f"{item['endpoint_error_mean_mm']:.6g} | "
            f"{item['vector_cosine_mean']:.6g} | {item['magnitude_ratio']:.6g} |"
        )
    lines.extend(
        [
            "",
            "## Continuous normalized-cycle behavior",
            "",
            f"- Anchor error at t=0: `{trajectory['anchor_error_t0_maximum_mm']:.8g}` mm",
            f"- Closure error at t=1: `{trajectory['cycle_closure_error_t1_maximum_mm']:.8g}` mm",
            f"- Overall maximum displacement: "
            f"`{trajectory['overall_displacement_mm']['maximum']:.8g}` mm",
            f"- Overshoot ratio p95/max: `{trajectory['overshoot']['p95']:.8g}` / "
            f"`{trajectory['overshoot']['maximum']:.8g}`",
            "",
            "## Interpretation boundary",
            "",
            "No automatic success threshold or scientific success classification is encoded. "
            "Observed interpolation accuracy must be interpreted jointly with coefficient "
            "magnitude, between-observation behavior, temporal roughness, and spatial smoothness.",
            "",
        ]
    )
    return "\n".join(lines)


def run_fourier_initialization_diagnostic(
    *,
    diagnostic_config_path: str | Path,
    source_run_directory: str | Path,
    registration_run_directory: str | Path,
    registration_artifact_directory: str | Path,
    subject_id: str,
    output_directory: str | Path,
) -> dict[str, Any]:
    """Create one immutable observed-only analytical fitting artifact."""

    subject_id = _normalize_subject_id(subject_id)
    settings = load_config(diagnostic_config_path)
    diagnostic_config = settings["fourier_initialization_diagnostic"]
    if settings.get("governance", {}).get("role") != "development":
        raise PermissionError("Minimum-norm Fourier fitting is development-only")
    if settings.get("governance", {}).get("automatic_hyperparameter_selection") is not False:
        raise PermissionError("Automatic hyperparameter selection must be disabled")
    if settings.get("runtime", {}).get("profile_is_paper_eligible") is not False:
        raise PermissionError("Diagnostic must be paper_eligible=false")
    expected = {
        "harmonics": 6,
        "fit_method": "moore_penrose_minimum_norm",
        "dense_time_samples": 121,
        "overshoot_epsilon_mm": 1e-8,
        "control_node_checkpoint_scope": "end_stage1",
        "observed_phases": [5, 10, 15, 20, 25],
        "source_phase": 0,
        "pseudoinverse_rcond": 1e-12,
    }
    for key, value in expected.items():
        if diagnostic_config.get(key) != value:
            raise ValueError(f"Diagnostic configuration mismatch for {key}")
    if settings["runtime"].get("result_classification") != (
        "development_fourier_initialization_diagnostic"
    ):
        raise ValueError("Diagnostic classification scope mismatch")
    output_directory = Path(output_directory)
    if output_directory.exists():
        raise FileExistsError(f"Refusing to overwrite Fourier diagnostic: {output_directory}")
    checkpoint_path, stage1_state, source_config, protocol = identify_end_stage1_checkpoint(
        source_run_directory, subject_id=subject_id
    )
    nodes = stage1_state["deformation"]["control_nodes"].detach().cpu().float()
    edges = stage1_state["regularizer_edges"].detach().cpu().long()
    registration = load_validated_registration(
        registration_artifact_directory, subject_id=subject_id, protocol=protocol
    )
    targets = sample_registration_targets(registration, nodes)
    times = phase_times(EXPECTED_TARGETS, protocol.total_frames)
    matrix = fourier_design_matrix(times)
    sine, cosine = minimum_norm_coefficients(
        matrix, targets, rcond=float(diagnostic_config["pseudoinverse_rcond"])
    )
    fitted = evaluate_coefficients(times, sine, cosine)
    matrix_fitted = torch.einsum(
        "ku,juc->kjc", matrix, torch.cat((sine, cosine), dim=1).double()
    ).float()
    equivalence_error = float((fitted - matrix_fitted).abs().max())
    if not torch.allclose(fitted, matrix_fitted, atol=2e-5, rtol=2e-5):
        raise RuntimeError("Diagnostic and actual model Fourier evaluations disagree")
    per_phase = [
        {
            "normalized_phase_index": phase,
            "normalized_time": float(times[index]),
            **_fit_metrics(prediction, targets[:, index]),
        }
        for index, (phase, prediction) in enumerate(zip(EXPECTED_TARGETS, fitted, strict=True))
    ]
    aggregate_error = torch.linalg.vector_norm(
        fitted.permute(1, 0, 2).double() - targets.double(), dim=-1
    )
    aggregate_target = torch.linalg.vector_norm(targets.double(), dim=-1)
    aggregate_fit = torch.linalg.vector_norm(fitted.permute(1, 0, 2).double(), dim=-1)
    trajectory, dense_times, dense = _trajectory_diagnostics(
        sine,
        cosine,
        targets,
        protocol.total_frames,
        float(source_config["loss"]["temporal_step"]),
    )
    spatial = _spatial_diagnostics(
        nodes,
        edges,
        float(source_config["loss"]["spatial_sigma_mm"]),
        targets,
        fitted,
        dense,
    )
    comparisons = {
        "translation_only_auxiliary_short": _learned_run_comparison(
            Path(source_run_directory),
            registration,
            subject_id=subject_id,
            label="translation_only_auxiliary_short",
        ),
        "registration_supervised_short": _learned_run_comparison(
            Path(registration_run_directory),
            registration,
            subject_id=subject_id,
            label="registration_supervised_short",
        ),
    }
    registration_manifest = registration.manifest
    field_hashes = {
        phase: registration_manifest["fields"][str(phase)]["displacement_sha256"]
        for phase in EXPECTED_OBSERVED
    }
    checkpoint_hash = _sha256_file(checkpoint_path)
    coefficient_core = {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "subject_id": subject_id,
        "sine_shape": list(sine.shape),
        "cosine_shape": list(cosine.shape),
        "sine_tensor_hash": _tensor_hash(sine),
        "cosine_tensor_hash": _tensor_hash(cosine),
        "units": "physical_mm",
        "harmonics": EXPECTED_HARMONICS,
        "source": "minimum_norm_pseudoinverse_fit_to_observed_registration_pseudocorrespondence",
        "observed_phases": list(EXPECTED_TARGETS),
        "source_phase": 0,
        "stage1_checkpoint_hash": checkpoint_hash,
        "registration_manifest_hash": registration.manifest_hash,
        "registration_field_hashes": field_hashes,
        "processed_affine_fingerprint": affine_fingerprint(
            registration.processed_affine.cpu().numpy()
        ),
        "coordinate_contract": COORDINATE_CONTRACT,
        "time_normalization": "normalized_phase_index / total_frames",
        "total_frames": protocol.total_frames,
        "git_commit": environment_report()["git_commit"],
        "paper_eligible": False,
        "trained_model": False,
    }
    coefficient_artifact_hash = _stable_hash(coefficient_core)
    coefficient_payload = {
        **coefficient_core,
        "artifact_hash": coefficient_artifact_hash,
        "sine_coefficients": sine,
        "cosine_coefficients": cosine,
    }
    diagnostic = {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "status": "complete",
        "classification_scope": "development_fourier_initialization_diagnostic",
        "paper_eligible": False,
        "pseudo_correspondence_not_ground_truth": True,
        "subject_id": subject_id,
        "source_run_directory": str(source_run_directory),
        "end_stage1_checkpoint": str(checkpoint_path),
        "end_stage1_checkpoint_sha256": checkpoint_hash,
        "end_stage1_identification": {
            "method": "unique checkpoint metadata match",
            "next_iteration": 200,
            "stage": OptimizationStage.CANONICAL_ED.value,
            "motion_stage_started": False,
        },
        "control_nodes": {
            "shape": list(nodes.shape),
            "units": "physical_mm",
            "coordinate_contract": COORDINATE_CONTRACT,
        },
        "time_normalization": {
            "formula": "normalized_phase_index / total_frames",
            "total_frames": protocol.total_frames,
            "phase_times": {
                str(phase): float(value)
                for phase, value in zip(
                    EXPECTED_OBSERVED,
                    phase_times(EXPECTED_OBSERVED, protocol.total_frames),
                    strict=True,
                )
            },
        },
        "design_matrix": design_matrix_diagnostics(matrix),
        "pseudoinverse": {
            "implementation": "torch.linalg.pinv",
            "method": "Moore-Penrose minimum-L2-norm",
            "rcond": float(diagnostic_config["pseudoinverse_rcond"]),
            "ridge_regularization": False,
            "gradient_descent": False,
        },
        "coefficient_artifact_hash": coefficient_artifact_hash,
        "coefficient_diagnostics": _coefficient_diagnostics(sine, cosine),
        "model_equivalence": {
            "actual_function": "evaluate_node_fourier_translation",
            "maximum_absolute_error_mm": equivalence_error,
            "within_tolerance": True,
            "absolute_tolerance": 2e-5,
            "relative_tolerance": 2e-5,
        },
        "observed_phase_fit": {
            "per_phase": per_phase,
            "aggregate": {
                **_fit_metrics(fitted.permute(1, 0, 2).reshape(-1, 3), targets.reshape(-1, 3)),
                "registration_displacement_mm": _scalar_summary(aggregate_target),
                "fitted_displacement_mm": _scalar_summary(aggregate_fit),
                "endpoint_error_mm": _scalar_summary(aggregate_error),
            },
        },
        "continuous_trajectory": trajectory,
        "spatial_smoothness": spatial,
        "learned_short_model_comparison": comparisons,
        "registration_artifact": {
            "directory": str(registration_artifact_directory),
            "manifest_hash": registration.manifest_hash,
            "field_hashes": field_hashes,
            "observed_phases": list(EXPECTED_OBSERVED),
        },
        "governance": {
            "target_access_scope": "frozen_observed_registration_pseudocorrespondence_only",
            "held_out_targets_accessed": False,
            "hidden_es_accessed": False,
            "cine_images_loaded": False,
            "optimizer_constructed": False,
            "backward_called": False,
            "optimizer_step_performed": False,
            "automatic_success_threshold": False,
        },
        "environment": environment_report(),
    }
    logical_hash_core = {
        "coefficient_artifact_hash": coefficient_artifact_hash,
        "sampled_targets_hash": _tensor_hash(targets),
        "dense_times_hash": _tensor_hash(dense_times),
        "dense_trajectory_hash": _tensor_hash(dense),
        "stage1_checkpoint_hash": checkpoint_hash,
        "registration_manifest_hash": registration.manifest_hash,
    }
    diagnostic["artifact_hash"] = _stable_hash(logical_hash_core)

    output_directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_directory.name}-", dir=output_directory.parent)
    )
    try:
        torch.save(coefficient_payload, temporary / "minimum_norm_fourier_coefficients.pt")
        np.savez_compressed(
            temporary / "sampled_registration_targets.npz",
            control_nodes_mm=nodes.numpy(),
            observed_phases=np.asarray(EXPECTED_TARGETS, dtype=np.int64),
            normalized_times=times.numpy(),
            displacement_targets_mm=targets.numpy(),
        )
        np.savez_compressed(
            temporary / "dense_trajectory_summary.npz",
            normalized_times=dense_times.numpy(),
            displacement_mm=dense.numpy(),
            mean_magnitude_mm=np.linalg.norm(dense.numpy(), axis=-1).mean(axis=1),
            p95_magnitude_mm=np.quantile(np.linalg.norm(dense.numpy(), axis=-1), 0.95, axis=1),
            maximum_magnitude_mm=np.linalg.norm(dense.numpy(), axis=-1).max(axis=1),
        )
        resolved = {
            **settings,
            "resolved_inputs": {
                "source_run_directory": str(source_run_directory),
                "registration_run_directory": str(registration_run_directory),
                "registration_artifact_directory": str(registration_artifact_directory),
                "subject_id": subject_id,
                "output_directory": str(output_directory),
            },
        }
        (temporary / "resolved_config.yaml").write_text(
            yaml.safe_dump(resolved, sort_keys=True), encoding="utf-8"
        )
        (temporary / "diagnostic.json").write_text(
            json.dumps(diagnostic, indent=2, sort_keys=True), encoding="utf-8"
        )
        (temporary / "diagnostic.md").write_text(_markdown(diagnostic), encoding="utf-8")
        os.replace(temporary, output_directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {"output_directory": str(output_directory), **diagnostic}
