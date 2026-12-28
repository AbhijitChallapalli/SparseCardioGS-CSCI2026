"""Authentication and scientific compatibility checks for reused canonical Stage 1 state."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import Tensor

from sparsecardiogs.data import ObservedPhaseDataset, PhaseProtocol
from sparsecardiogs.feature_pretraining import observed_data_hash, preprocessing_fingerprint
from sparsecardiogs.optimization import (
    CHECKPOINT_SCHEMA_VERSION,
    OptimizationStage,
    configuration_hash,
)
from sparsecardiogs.registration import affine_fingerprint


def sha256_file(path: str | Path) -> str:
    """Hash one immutable artifact without loading it into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _motion_without_initialization(config: dict[str, Any]) -> dict[str, Any]:
    motion = dict(config["model"].get("motion", {}))
    motion.pop("fourier_initialization", None)
    return motion


def _stage1_reconstruction(config: dict[str, Any]) -> dict[str, Any]:
    reconstruction = dict(config["loss"]["reconstruction"])
    reconstruction.pop("translation_only_auxiliary", None)
    reconstruction.pop("motion_weighting", None)
    return reconstruction


def stage1_active_contract(config: dict[str, Any]) -> dict[str, Any]:
    """Project a resolved configuration onto values that can influence canonical Stage 1."""

    model = config["model"]
    optimization = config["optimization"]
    rates = optimization["learning_rates"]
    return {
        "seed": config["experiment"]["seed"],
        "dataset": config["dataset"],
        "preprocessing": config["preprocessing"],
        "data": {
            key: config["data"].get(key)
            for key in (
                "dataset",
                "observed_phases",
                "always_include_ed",
                "phase_protocol",
                "target_shape",
            )
        },
        "model": {
            key: model.get(key)
            for key in (
                "canonical_phase",
                "coordinate_system",
                "initial_gaussians",
                "control_nodes",
                "node_neighbors",
                "time_frequencies",
                "motion_mlp",
            )
        }
        | {"motion": _motion_without_initialization(config)},
        "render": config["render"],
        "reconstruction": _stage1_reconstruction(config),
        "optimization": {
            "optimizer": optimization["optimizer"],
            "deterministic": optimization["deterministic"],
            "canonical_ed_iterations": optimization["stages"][
                "canonical_ed_iterations"
            ],
            "canonical_learning_rates": {
                key: rates[key]
                for key in ("gaussian_means", "intensity", "scale_rotation")
            },
            "canonical_trainable_parameter_groups": [
                "means",
                "intensity",
                "scale",
                "rotation",
            ],
        },
        "runtime": {
            "dtype": config["runtime"]["dtype"],
            "coordinate_contract": config["runtime"].get("coordinate_contract"),
        },
    }


STAGE1_INACTIVE_JUSTIFICATION = {
    "motion_stage_iterations": "Only define iterations after canonical Stage 1.",
    "joint_stage_iterations": "Only define iterations after canonical Stage 1.",
    "stage2_train_canonical": "Only controls trainability in Stage 2.",
    "control_node_and_motion_learning_rates": (
        "Control nodes, radii, and all motion parameters are frozen during Stage 1."
    ),
    "translation_only_auxiliary": (
        "PatientSpecificTrainer evaluates this branch only when stage is not canonical Stage 1."
    ),
    "registration_displacement": (
        "RegistrationDisplacementConfig rejects canonical Stage 1 as an eligible phase."
    ),
    "motion_regularizers": (
        "Temporal, spatial, incompressibility, and scale losses are exact zeros outside Stage 3."
    ),
    "spatial_reduction": "Spatial regularization is not evaluated during Stage 1.",
    "fourier_initialization": (
        "Authenticated coefficients are copied only after restored Stage 1 completion."
    ),
    "correspondence_and_feature_terms": (
        "These terms are disabled and are ineligible during canonical Stage 1."
    ),
}


def stage1_configuration_compatibility(
    source_config: dict[str, Any], target_config: dict[str, Any]
) -> dict[str, Any]:
    """Require exact equality of every configuration value active during Stage 1."""

    source = stage1_active_contract(source_config)
    target = stage1_active_contract(target_config)
    if source != target:
        differences = _mapping_differences(source, target)
        raise ValueError(f"Stage-1-active configuration mismatch: {differences}")
    return {
        "compatible": True,
        "active_contract": target,
        "active_contract_sha256": hashlib.sha256(
            yaml.safe_dump(target, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "excluded_later_stage_fields": STAGE1_INACTIVE_JUSTIFICATION,
    }


def _mapping_differences(
    source: Any, target: Any, prefix: str = ""
) -> list[dict[str, Any]]:
    if isinstance(source, dict) and isinstance(target, dict):
        records: list[dict[str, Any]] = []
        for key in sorted(set(source) | set(target)):
            name = f"{prefix}.{key}" if prefix else str(key)
            records.extend(_mapping_differences(source.get(key), target.get(key), name))
        return records
    return [] if source == target else [{"field": prefix, "source": source, "target": target}]


def _phase_protocol(value: dict[str, Any]) -> PhaseProtocol:
    tuple_fields = {
        "observed_normalized_indices",
        "held_out_normalized_indices",
        "observed_original_indices",
        "held_out_original_indices",
    }
    return PhaseProtocol(
        **{
            key: tuple(item) if key in tuple_fields else item
            for key, item in value.items()
        }
    )


def identify_canonical_stage1_checkpoint(
    run_directory: str | Path,
    *,
    subject_id: str,
    expected_iterations: int,
) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any], PhaseProtocol]:
    """Find exactly one canonical transition checkpoint solely from authenticated metadata."""

    run = Path(run_directory)
    config_path = run / "resolved_config.yaml"
    manifest_path = run / "run_manifest.json"
    if not config_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Stage-1 source lacks resolved_config.yaml or run_manifest.json")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("configuration_hash") != configuration_hash(config):
        raise ValueError("Stage-1 source configuration hash mismatch")
    normalized_subject = str(subject_id).removeprefix("patient").zfill(3)
    if manifest.get("subject_id") != normalized_subject:
        raise ValueError("Stage-1 source subject mismatch")
    configured_iterations = int(
        config["optimization"]["stages"]["canonical_ed_iterations"]
    )
    if configured_iterations != expected_iterations:
        raise ValueError(
            "Stage-1 source canonical iteration count mismatch: "
            f"expected {expected_iterations}, got {configured_iterations}"
        )
    protocol = _phase_protocol(manifest["protocol"])
    candidates = []
    for path in sorted((run / "checkpoints").glob("iteration_*.pt")):
        state = torch.load(path, map_location="cpu", weights_only=False)
        if (
            state.get("next_iteration") == expected_iterations
            and state.get("stage") == OptimizationStage.CANONICAL_ED.value
        ):
            candidates.append((path, state))
    if len(candidates) != 1:
        raise RuntimeError(
            "Could not identify exactly one checkpoint at the requested canonical Stage-1 "
            f"transition ({expected_iterations} completed iterations)"
        )
    checkpoint, state = candidates[0]
    if state.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Stage-1 checkpoint schema is unsupported")
    if state.get("configuration_hash") != manifest["configuration_hash"]:
        raise ValueError("Stage-1 checkpoint configuration hash mismatch")
    if state.get("subject_id") != normalized_subject:
        raise ValueError("Stage-1 checkpoint subject mismatch")
    if state.get("protocol") != asdict(protocol):
        raise ValueError("Stage-1 checkpoint phase protocol mismatch")
    if state.get("translation_mode") != "node_fourier":
        raise ValueError("Stage-1 checkpoint must use node_fourier translation")
    deformation = state.get("deformation", {})
    nodes = deformation.get("control_nodes")
    sine = deformation.get("fourier_sine_coefficients")
    cosine = deformation.get("fourier_cosine_coefficients")
    expected_nodes = int(config["model"]["control_nodes"])
    harmonics = int(config["model"]["time_frequencies"])
    if nodes is None or tuple(nodes.shape) != (expected_nodes, 3):
        raise ValueError("Stage-1 checkpoint control-node shape mismatch")
    expected_shape = (expected_nodes, harmonics, 3)
    if sine is None or cosine is None or tuple(sine.shape) != expected_shape:
        raise ValueError("Stage-1 checkpoint Fourier coefficient shape mismatch")
    if tuple(cosine.shape) != expected_shape:
        raise ValueError("Stage-1 checkpoint Fourier cosine shape mismatch")
    if torch.count_nonzero(sine).item() or torch.count_nonzero(cosine).item():
        raise ValueError("Stage-1 checkpoint Fourier coefficients are not exactly zero")
    if state.get("regularizer_edges") is None:
        raise ValueError("Stage-1 checkpoint lacks its saved training graph")
    return checkpoint, state, config, manifest, protocol


def control_node_equality(candidate: Tensor, artifact: Tensor) -> dict[str, Any]:
    """Require exact node ordering while reporting physical-coordinate differences."""

    candidate_cpu = candidate.detach().cpu()
    artifact_cpu = artifact.detach().cpu().to(candidate_cpu.dtype)
    same_shape = candidate_cpu.shape == artifact_cpu.shape
    if not same_shape:
        raise ValueError(
            "Full Stage-1 and Fourier artifact control-node shapes differ: "
            f"{tuple(candidate_cpu.shape)} != {tuple(artifact_cpu.shape)}"
        )
    difference = candidate_cpu.double() - artifact_cpu.double()
    result = {
        "same_shape": True,
        "same_ordering_and_exact_values": torch.equal(candidate_cpu, artifact_cpu),
        "maximum_absolute_coordinate_difference_mm": float(difference.abs().max()),
        "mean_absolute_coordinate_difference_mm": float(difference.abs().mean()),
        "root_mean_squared_coordinate_difference_mm": float(
            difference.square().mean().sqrt()
        ),
    }
    if not result["same_ordering_and_exact_values"]:
        raise ValueError(
            f"Full Stage-1 control nodes do not exactly match artifact nodes: {result}"
        )
    return result


def current_subject_fingerprints(
    config: dict[str, Any], subject: Any, observed: ObservedPhaseDataset
) -> dict[str, str]:
    """Fingerprint current validated input, preprocessing, and physical affine."""

    return {
        "input_data_fingerprint": observed_data_hash(observed),
        "preprocessing_fingerprint": preprocessing_fingerprint(
            config,
            processed_affine=subject.processed_affine,
            processed_shape=tuple(subject.volume.shape[:3]),
        ),
        "processed_affine_fingerprint": affine_fingerprint(subject.processed_affine),
    }


def source_subject_evidence(
    run_directory: str | Path, subject: Any
) -> dict[str, Any]:
    """Check all subject/affine evidence saved by legacy production runs."""

    run = Path(run_directory)
    metadata_path = run / "metadata.json"
    segmentation_path = run / "segmentation_audit.json"
    if not metadata_path.is_file() or not segmentation_path.is_file():
        raise FileNotFoundError("Stage-1 source lacks metadata or segmentation audit")
    saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    current_metadata = json.loads(json.dumps(asdict(subject.metadata)))
    if saved_metadata != current_metadata:
        raise ValueError("Stage-1 source processed-subject metadata mismatch")
    saved_segmentation = json.loads(segmentation_path.read_text(encoding="utf-8"))
    current_segmentation = json.loads(
        json.dumps({key: dict(value) for key, value in subject.segmentation_audits.items()})
    )
    if saved_segmentation != current_segmentation:
        raise ValueError("Stage-1 source processed segmentation/affine audit mismatch")
    affine = saved_segmentation.get("case_temporal_reindex", {}).get("affine")
    if affine is None:
        raise ValueError("Stage-1 source segmentation audit lacks processed affine")
    saved_affine_hash = affine_fingerprint(np.asarray(affine, dtype=np.float64))
    current_affine_hash = affine_fingerprint(subject.processed_affine)
    if saved_affine_hash != current_affine_hash:
        raise ValueError("Stage-1 source processed affine fingerprint mismatch")
    return {
        "metadata_exactly_equal": True,
        "segmentation_audit_exactly_equal": True,
        "processed_affine_fingerprint": current_affine_hash,
        "legacy_input_fingerprint_note": (
            "The legacy source run did not store a cine byte hash. Equality is established by "
            "its resolved data/preprocessing contract, exact saved subject metadata and affine "
            "audit, the cache's raw-source validation, and the current observed-data hash."
        ),
    }
