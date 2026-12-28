"""Subject-isolated, observed-only Fourier initialization for the diagnosis gate."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from sparsecardiogs.config import load_config
from sparsecardiogs.data.authorization import authorize_execution_role
from sparsecardiogs.environment import environment_report
from sparsecardiogs.fourier_initialization_diagnostic import (
    DIAGNOSTIC_SCHEMA_VERSION,
    _fit_metrics,
    _sha256_file,
    _stable_hash,
    _tensor_hash,
    design_matrix_diagnostics,
    evaluate_coefficients,
    fourier_design_matrix,
    load_validated_registration,
    minimum_norm_coefficients,
    phase_times,
)
from sparsecardiogs.registration import COORDINATE_CONTRACT, affine_fingerprint
from sparsecardiogs.stage1_compatibility import identify_canonical_stage1_checkpoint


def _observed_non_ed_phases_for_sparse_fit(protocol: Any) -> tuple[int, ...]:
    """Validate the frozen K={3,4,6} unseen-ES contract for Fourier fitting."""

    phases = tuple(protocol.observed_normalized_indices[1:])
    if (
        protocol.observed_count not in {3, 4, 6}
        or len(phases) != protocol.observed_count - 1
        or protocol.observed_normalized_indices[0] != 0
        or protocol.es_normalized_index in protocol.observed_normalized_indices
    ):
        raise RuntimeError("Fourier fitting requires K in {3,4,6}, observed ED, and hidden ES")
    return phases


def fit_subject_fourier_initialization(
    config_path: str | Path,
    *,
    stage1_run_directory: str | Path,
    registration_artifact_directory: str | Path,
    subject_id: str,
    output_directory: str | Path,
) -> dict[str, Any]:
    """Fit the fixed six-harmonic basis to the observed registration targets only."""

    subject_id = str(subject_id).removeprefix("patient").zfill(3)
    config = load_config(config_path)
    settings = config["fourier_initialization_diagnostic"]
    expected = {
        "harmonics": 6,
        "fit_method": "moore_penrose_minimum_norm",
        "pseudoinverse_rcond": 1e-12,
        "dense_time_samples": 121,
        "source_phase": 0,
    }
    if any(settings.get(key) != value for key, value in expected.items()):
        raise ValueError("Frozen Fourier diagnostic configuration mismatch")
    authorize_execution_role(
        config, operation="Fourier initialization", require_dataset_manifest=False
    )
    if config["governance"].get("automatic_hyperparameter_selection") is not False:
        raise PermissionError("Automatic hyperparameter selection must remain disabled")
    checkpoint, state, source_config, _, protocol = identify_canonical_stage1_checkpoint(
        stage1_run_directory, subject_id=subject_id, expected_iterations=2000
    )
    phases = _observed_non_ed_phases_for_sparse_fit(protocol)
    nodes = state["deformation"]["control_nodes"].detach().cpu().float()
    registration = load_validated_registration(
        registration_artifact_directory, subject_id=subject_id, protocol=protocol
    )
    targets = torch.stack(
        [registration.target_for_nodes(phase, nodes) for phase in phases], dim=1
    ).cpu()
    times = phase_times(phases, protocol.total_frames)
    matrix = fourier_design_matrix(times)
    sine, cosine = minimum_norm_coefficients(
        matrix, targets, rcond=float(settings["pseudoinverse_rcond"])
    )
    fitted = evaluate_coefficients(times, sine, cosine).permute(1, 0, 2)
    dense_times = torch.linspace(0.0, 1.0, int(settings["dense_time_samples"]))
    dense = evaluate_coefficients(dense_times, sine, cosine).cpu()
    checkpoint_hash = _sha256_file(checkpoint)
    field_hashes = {
        str(phase): registration.manifest["fields"][str(phase)]["displacement_sha256"]
        for phase in protocol.observed_normalized_indices
    }
    core = {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "subject_id": subject_id,
        "sine_shape": list(sine.shape),
        "cosine_shape": list(cosine.shape),
        "sine_tensor_hash": _tensor_hash(sine),
        "cosine_tensor_hash": _tensor_hash(cosine),
        "units": "physical_mm",
        "harmonics": 6,
        "source": "minimum_norm_pseudoinverse_fit_to_observed_registration_pseudocorrespondence",
        "observed_phases": list(phases),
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
    coefficient_hash = _stable_hash(core)
    payload = {
        **core,
        "artifact_hash": coefficient_hash,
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
        "source_run_directory": str(stage1_run_directory),
        "end_stage1_checkpoint": str(checkpoint),
        "end_stage1_checkpoint_sha256": checkpoint_hash,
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
                    protocol.observed_normalized_indices,
                    phase_times(protocol.observed_normalized_indices, protocol.total_frames),
                    strict=True,
                )
            },
        },
        "design_matrix": design_matrix_diagnostics(matrix),
        "coefficient_artifact_hash": coefficient_hash,
        "observed_phase_fit": {
            "aggregate": _fit_metrics(fitted.reshape(-1, 3), targets.reshape(-1, 3))
        },
        "registration_artifact": {
            "directory": str(registration_artifact_directory),
            "manifest_hash": registration.manifest_hash,
            "field_hashes": field_hashes,
            "observed_phases": list(protocol.observed_normalized_indices),
        },
        "governance": {
            "target_access_scope": "frozen_observed_registration_pseudocorrespondence_only",
            "held_out_targets_accessed": False,
            "hidden_es_accessed": False,
            "cine_images_loaded": False,
            "optimizer_constructed": False,
            "automatic_success_threshold": False,
        },
        "environment": environment_report(),
    }
    logical = {
        "coefficient_artifact_hash": coefficient_hash,
        "sampled_targets_hash": _tensor_hash(targets),
        "dense_times_hash": _tensor_hash(dense_times),
        "dense_trajectory_hash": _tensor_hash(dense),
        "stage1_checkpoint_hash": checkpoint_hash,
        "registration_manifest_hash": registration.manifest_hash,
    }
    diagnostic["artifact_hash"] = _stable_hash(logical)
    output = Path(output_directory)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite Fourier initialization: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        torch.save(payload, temporary / "minimum_norm_fourier_coefficients.pt")
        np.savez_compressed(
            temporary / "sampled_registration_targets.npz",
            control_nodes_mm=nodes.numpy(),
            observed_phases=np.asarray(phases, dtype=np.int64),
            normalized_times=times.numpy(),
            displacement_targets_mm=targets.numpy(),
        )
        magnitudes = torch.linalg.vector_norm(dense, dim=-1).numpy()
        np.savez_compressed(
            temporary / "dense_trajectory_summary.npz",
            normalized_times=dense_times.numpy(),
            displacement_mm=dense.numpy(),
            mean_magnitude_mm=magnitudes.mean(axis=1),
            p95_magnitude_mm=np.quantile(magnitudes, 0.95, axis=1),
            maximum_magnitude_mm=magnitudes.max(axis=1),
        )
        resolved = {
            **config,
            "resolved_inputs": {
                "source_run_directory": str(stage1_run_directory),
                "registration_artifact_directory": str(registration_artifact_directory),
                "subject_id": subject_id,
                "output_directory": str(output),
            },
        }
        (temporary / "resolved_config.yaml").write_text(
            yaml.safe_dump(resolved, sort_keys=True), encoding="utf-8"
        )
        (temporary / "diagnostic.json").write_text(
            json.dumps(diagnostic, indent=2, sort_keys=True), encoding="utf-8"
        )
        (temporary / "diagnostic.md").write_text(
            "# Observed-only Fourier initialization\n\n"
            f"Subject: patient{subject_id}\n\n"
            "Registration is a pseudo-correspondence, not ground-truth motion. "
            "Held-out phases were not accessed.\n",
            encoding="utf-8",
        )
        os.replace(temporary, output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {"output_directory": str(output), **diagnostic}
