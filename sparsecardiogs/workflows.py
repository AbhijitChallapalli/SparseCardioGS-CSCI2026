"""Production subject preprocessing, training, restoration, and artifact workflows."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from sparsecardiogs.config import load_config
from sparsecardiogs.data import ObservedPhaseDataset, PhaseProtocol, create_phase_protocol
from sparsecardiogs.data.acdc import CACHE_SCHEMA_VERSION, ACDCDataset, ACDCSubject
from sparsecardiogs.data.audit import audit_record, dataset_from_mapping
from sparsecardiogs.data.authorization import authorize_execution_role
from sparsecardiogs.environment import environment_report
from sparsecardiogs.feature_pretraining import (
    feature_pretraining_config_from_mapping,
    load_feature_encoder_artifact,
    observed_data_hash,
    preprocessing_fingerprint,
    pretrain_observed_feature_encoder,
)
from sparsecardiogs.losses import (
    FeatureCorrespondenceConfig,
    FrozenFeatureCorrespondence,
    LossWeights,
    ObservedTemporalVariationWeights,
    build_observed_temporal_variation_weights,
)
from sparsecardiogs.models import (
    CanonicalGaussians,
    PeriodicGaussianDeformation,
    PeriodicTimeEncoding,
    evaluate_node_fourier_translation,
)
from sparsecardiogs.optimization import (
    CHECKPOINT_SCHEMA_VERSION,
    CorrespondenceConfig,
    ExperimentRun,
    FourierInitializationConfig,
    LearningRates,
    PatientSpecificTrainer,
    RegularizerConfig,
    StageSchedule,
    TranslationOnlyAuxiliaryConfig,
    configuration_hash,
    configure_determinism,
)
from sparsecardiogs.registration import (
    FrozenRegistrationFields,
    RegistrationDisplacementConfig,
    affine_fingerprint,
    displacement_fit_metrics,
    generate_observed_registration_artifact,
    load_registration_artifact,
    registration_config_from_mapping,
)
from sparsecardiogs.render import CoverageAwareVolumeRenderer
from sparsecardiogs.smoke_validation import SmokeBackend, select_smoke_backend
from sparsecardiogs.stage1_compatibility import (
    control_node_equality,
    current_subject_fingerprints,
    identify_canonical_stage1_checkpoint,
    sha256_file,
    source_subject_evidence,
    stage1_configuration_compatibility,
)

PHYSICAL_COORDINATE_CONTRACT = "processed_affine_physical_mm_v1"
FOURIER_PREFLIGHT_ABSOLUTE_TOLERANCE_MM = 2e-5
FOURIER_FLOAT32_REPLAY_ROUNDOFF_FACTOR = 32


def fourier_float32_replay_roundoff_mm(maximum_displacement_mm: float) -> float:
    """Bound float32 CPU/CUDA replay roundoff for the fixed 12-term Fourier sum.

    The factor is two operations per sine/cosine term plus eight operations of allowance for
    argument reduction, subtraction of the ED cosine anchor, and device-specific transcendental
    rounding. This is a numerical compatibility bound, not a scientific motion tolerance.
    """

    if not np.isfinite(maximum_displacement_mm) or maximum_displacement_mm < 0:
        raise ValueError("Maximum Fourier displacement must be finite and nonnegative")
    scale_mm = max(1.0, float(maximum_displacement_mm))
    return (
        FOURIER_FLOAT32_REPLAY_ROUNDOFF_FACTOR
        * torch.finfo(torch.float32).eps
        * scale_mm
    )


def fourier_initialization_from_config(config: dict[str, Any]) -> FourierInitializationConfig:
    """Resolve the optional Stage-2 Fourier initialization without changing legacy defaults."""

    settings = config.get("model", {}).get("motion", {}).get("fourier_initialization")
    if settings is None:
        return FourierInitializationConfig()
    return FourierInitializationConfig(
        mode=str(settings.get("mode", "zero")),
        artifact=settings.get("artifact"),
        stage1_source_run=settings.get("stage1_source_run"),
        source_checkpoint_sha256=settings.get("source_checkpoint_sha256"),
        artifact_source_checkpoint_sha256=settings.get(
            "artifact_source_checkpoint_sha256"
        ),
        artifact_hash=settings.get("artifact_hash"),
        coefficient_artifact_hash=settings.get("coefficient_artifact_hash"),
    )


def _prepare_authenticated_fourier_initialization(
    config: dict[str, Any],
    components: SubjectComponents,
    subject_id: str,
    *,
    authenticate_subject_segmentation: bool = True,
) -> dict[str, Any]:
    """Authenticate exact Stage-1 geometry and the immutable observed-only artifact."""

    from sparsecardiogs.spatial_initialization_audit import (
        _cross_device_target_comparison,
        load_fourier_initialization_artifact,
    )

    initialization = fourier_initialization_from_config(config)
    if initialization.mode != "observed_registration_minimum_norm":
        raise ValueError("Authenticated initialization preparation requires the enabled mode")
    if components.registration_fields is None:
        raise ValueError("Fourier initialization requires authenticated registration fields")
    source_run = Path(initialization.stage1_source_run or "")
    stage1_iterations = components.schedule.stage1_iterations
    checkpoint, state, source_config, source_manifest, protocol = (
        identify_canonical_stage1_checkpoint(
            source_run,
            subject_id=subject_id,
            expected_iterations=stage1_iterations,
        )
    )
    if protocol != components.protocol:
        raise ValueError("Fourier initialization source protocol mismatch")
    compatibility = stage1_configuration_compatibility(source_config, config)
    subject_evidence = (
        source_subject_evidence(source_run, components.subject)
        if authenticate_subject_segmentation
        else {
            "checked": False,
            "reason": (
                "Evaluation-only initialization baseline excludes full segmentation-audit "
                "authentication so hidden ES segmentation is not used during construction."
            ),
        }
    )
    fingerprints = current_subject_fingerprints(
        config, components.subject, components.observed
    )
    registration_manifest = components.registration_fields.manifest
    for key in (
        "input_data_fingerprint",
        "preprocessing_fingerprint",
        "processed_affine_fingerprint",
    ):
        if registration_manifest.get(key) != fingerprints[key]:
            raise ValueError(f"Registration artifact {key} mismatch")
    checkpoint_hash = sha256_file(checkpoint)
    if (
        initialization.source_checkpoint_sha256 is not None
        and checkpoint_hash != initialization.source_checkpoint_sha256
    ):
        raise ValueError("Authenticated Stage-1 source checkpoint SHA256 mismatch")
    artifact_source_hash = (
        initialization.artifact_source_checkpoint_sha256 or checkpoint_hash
    )
    target_phases = components.protocol.observed_normalized_indices[1:]
    artifact_affine_fingerprint = affine_fingerprint(
        components.registration_fields.processed_affine.detach().cpu().numpy()
    )
    sine, cosine, diagnostic = load_fourier_initialization_artifact(
        initialization.artifact or "",
        expected_subject_id=subject_id,
        expected_stage1_checkpoint_hash=artifact_source_hash,
        expected_registration_manifest_hash=components.registration_fields.manifest_hash,
        expected_artifact_hash=initialization.artifact_hash,
        expected_coefficient_artifact_hash=initialization.coefficient_artifact_hash,
        expected_processed_affine_fingerprint=artifact_affine_fingerprint,
        expected_observed_phases=target_phases,
    )
    if diagnostic.get("control_nodes", {}).get("coordinate_contract") != (
        PHYSICAL_COORDINATE_CONTRACT
    ):
        raise ValueError("Fourier artifact coordinate contract mismatch")
    if diagnostic.get("time_normalization", {}).get("total_frames") != (
        components.protocol.total_frames
    ):
        raise ValueError("Fourier artifact total-frame contract mismatch")
    if tuple(diagnostic.get("registration_artifact", {}).get("observed_phases", ())) != (
        components.protocol.observed_normalized_indices
    ):
        raise ValueError("Fourier artifact observed-phase contract mismatch")
    source_nodes = state["deformation"]["control_nodes"].detach().cpu()
    artifact_directory = Path(initialization.artifact or "")
    with np.load(
        artifact_directory / "sampled_registration_targets.npz", allow_pickle=False
    ) as data:
        artifact_nodes = torch.from_numpy(np.array(data["control_nodes_mm"], copy=True))
        artifact_targets = torch.from_numpy(
            np.array(data["displacement_targets_mm"], copy=True)
        )
    node_comparison = control_node_equality(source_nodes, artifact_nodes)
    runtime_targets = torch.stack(
        [
            components.registration_fields.target_for_nodes(phase, source_nodes)
            for phase in target_phases
        ],
        dim=1,
    )
    target_comparison = _cross_device_target_comparison(artifact_targets, runtime_targets)
    if not target_comparison["within_tolerance"]:
        raise ValueError(
            "Fourier artifact registration targets differ from authenticated runtime fields: "
            f"{target_comparison}"
        )
    expected_field_hashes = {
        str(phase): components.registration_fields.manifest["fields"][str(phase)][
            "displacement_sha256"
        ]
        for phase in components.protocol.observed_normalized_indices
    }
    recorded_field_hashes = {
        str(key): value
        for key, value in diagnostic.get("registration_artifact", {}).get(
            "field_hashes", {}
        ).items()
    }
    if recorded_field_hashes != expected_field_hashes:
        raise ValueError("Fourier artifact registration field hashes mismatch")
    return {
        "checkpoint": checkpoint,
        "checkpoint_state": state,
        "sine_coefficients": sine,
        "cosine_coefficients": cosine,
        "registration_targets": runtime_targets,
        "artifact_diagnostic": diagnostic,
        "provenance": {
            "mode": initialization.mode,
            "stage1_source_run": str(source_run),
            "stage1_checkpoint": str(checkpoint),
            "stage1_checkpoint_sha256": checkpoint_hash,
            "stage1_source_configuration_hash": source_manifest["configuration_hash"],
            "stage1_iterations_reused": stage1_iterations,
            "stage1_configuration_compatibility": compatibility,
            "stage1_subject_evidence": subject_evidence,
            "current_subject_fingerprints": fingerprints,
            "artifact_affine_authentication": {
                "current_float64_fingerprint": fingerprints[
                    "processed_affine_fingerprint"
                ],
                "artifact_legacy_float32_fingerprint": artifact_affine_fingerprint,
                "same_physical_affine": True,
                "representation_note": (
                    "The immutable Fourier artifact hashed the registration affine after "
                    "float32 tensor conversion. The registration manifest independently "
                    "authenticates the original float64 processed affine."
                ),
            },
            "artifact_directory": str(artifact_directory),
            "artifact_hash": diagnostic["artifact_hash"],
            "coefficient_artifact_hash": diagnostic["coefficient_artifact_hash"],
            "artifact_source_checkpoint_sha256": artifact_source_hash,
            "registration_manifest_hash": components.registration_fields.manifest_hash,
            "control_node_comparison": node_comparison,
            "control_nodes_exactly_equal": node_comparison[
                "same_ordering_and_exact_values"
            ],
            "registration_target_sampling": target_comparison,
            "observed_normalized_indices": list(components.protocol.observed_normalized_indices),
            "held_out_targets_accessed": False,
            "hidden_es_accessed": False,
        },
    }


def apply_physical_coordinate_contract(config: dict[str, Any]) -> None:
    """Record the physical-mm rendering contract in a new resolved configuration."""

    coordinate_system = config["model"].get("coordinate_system")
    if coordinate_system != "physical_mm":
        raise ValueError(
            "SparseCardioGS scientific workflows require coordinate_system=physical_mm"
        )
    runtime = config.setdefault("runtime", {})
    runtime["coordinate_contract"] = PHYSICAL_COORDINATE_CONTRACT
    runtime["scientific_geometry_valid"] = True
    runtime["retraining_required"] = False


def require_physical_coordinate_contract(config: dict[str, Any]) -> None:
    """Reject checkpoints trained before affine-aware scientific rendering."""

    if config.get("runtime", {}).get("coordinate_contract") != PHYSICAL_COORDINATE_CONTRACT:
        raise ValueError(
            "This run predates affine-aware physical-mm rendering and is scientifically "
            "geometry-invalid (scientific_geometry_invalid=true, retraining_required=true). "
            "Do not resume or evaluate its checkpoint as a scientific result; start a new run."
        )


def normalize_subject_id(value: str) -> str:
    """Normalize ``001``/``patient001`` while rejecting non-ACDC training IDs."""

    normalized = str(value).removeprefix("patient")
    if not normalized.isdigit() or not 1 <= int(normalized) <= 100:
        raise ValueError("subject must identify patient001 through patient100")
    return normalized.zfill(3)


def protocol_from_config(config: dict[str, Any], subject: ACDCSubject) -> PhaseProtocol:
    phase = config["data"]["phase_protocol"]
    protocol = create_phase_protocol(
        subject.metadata.frame_count,
        subject.metadata.ed_original_index,
        subject.metadata.es_original_index,
        int(config["data"]["observed_phases"]),
        unseen_es=bool(phase["unseen_es"]),
        seed=int(phase["seed"]),
    )
    if 0 not in protocol.observed_normalized_indices:
        raise RuntimeError("Configured sparse protocol does not observe ED")
    if bool(phase["unseen_es"]) and protocol.es_normalized_index in (
        protocol.observed_normalized_indices
    ):
        raise RuntimeError("Configured unseen-ES protocol exposes ES to training")
    return protocol


def phase_protocol_from_dict(values: dict[str, Any]) -> PhaseProtocol:
    """Restore tuple-valued phase protocol fields from JSON artifacts."""

    tuple_fields = {
        "observed_normalized_indices",
        "held_out_normalized_indices",
        "observed_original_indices",
        "held_out_original_indices",
    }
    restored = {
        key: tuple(value) if key in tuple_fields else value for key, value in values.items()
    }
    return PhaseProtocol(**restored)


def _device(config: dict[str, Any], backend_name: str, override: str | None) -> torch.device:
    requested = override or str(config["runtime"]["device"])
    device = torch.device(requested)
    if backend_name == "cuda" and device.type != "cuda":
        raise RuntimeError(
            "The custom volumetric CUDA backend requires a CUDA device; "
            "no reference fallback was attempted."
        )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The resolved runtime requires CUDA, but PyTorch cannot access it")
    return device


@dataclass(frozen=True)
class SubjectComponents:
    subject: ACDCSubject
    protocol: PhaseProtocol
    observed: ObservedPhaseDataset
    deformation: PeriodicGaussianDeformation
    renderer: CoverageAwareVolumeRenderer
    backend: SmokeBackend
    device: torch.device
    schedule: StageSchedule
    learning_rates: LearningRates
    regularizers: RegularizerConfig
    roi_mask: torch.Tensor
    render_affine: torch.Tensor
    reconstruction_weighting: ObservedTemporalVariationWeights | None
    translation_only_auxiliary: TranslationOnlyAuxiliaryConfig
    correspondence: CorrespondenceConfig
    feature_correspondence_config: FeatureCorrespondenceConfig
    feature_correspondence: FrozenFeatureCorrespondence | None
    registration_displacement_config: RegistrationDisplacementConfig
    registration_fields: FrozenRegistrationFields | None


def reconstruction_weighting_from_config(
    config: dict[str, Any],
    observed: ObservedPhaseDataset,
    roi_mask: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> ObservedTemporalVariationWeights | None:
    """Resolve the opt-in observed-only motion weighting without a fallback mode."""

    settings = config.get("loss", {}).get("reconstruction", {}).get("motion_weighting")
    if settings is None or not bool(settings.get("enabled", False)):
        return None
    missing = {"mode", "alpha", "percentile"} - settings.keys()
    if missing:
        raise ValueError(
            f"Enabled reconstruction.motion_weighting is missing fields: {sorted(missing)}"
        )
    mode = str(settings.get("mode", ""))
    if mode != "observed_temporal_variance":
        raise ValueError(
            "Enabled reconstruction.motion_weighting.mode must be "
            "observed_temporal_variance"
        )
    return build_observed_temporal_variation_weights(
        observed,
        roi_mask,
        alpha=float(settings["alpha"]),
        percentile=float(settings["percentile"]),
        epsilon=float(config["render"]["epsilon"]),
        device=roi_mask.device,
        dtype=dtype,
    )


def translation_only_auxiliary_from_config(
    config: dict[str, Any],
) -> TranslationOnlyAuxiliaryConfig:
    """Resolve the opt-in auxiliary branch and reject confounded combinations."""

    reconstruction = config.get("loss", {}).get("reconstruction", {})
    settings = reconstruction.get("translation_only_auxiliary")
    if settings is None or not bool(settings.get("enabled", False)):
        return TranslationOnlyAuxiliaryConfig()
    missing = {"weight", "gradient_scope"} - settings.keys()
    if missing:
        raise ValueError(
            "Enabled reconstruction.translation_only_auxiliary is missing fields: "
            f"{sorted(missing)}"
        )
    motion_weighting = reconstruction.get("motion_weighting")
    if motion_weighting is not None and bool(motion_weighting.get("enabled", False)):
        raise ValueError(
            "Translation-only auxiliary reconstruction cannot be combined with observed "
            "temporal-variation weighting in this controlled experiment"
        )
    auxiliary = TranslationOnlyAuxiliaryConfig(
        enabled=True,
        weight=float(settings["weight"]),
        gradient_scope=str(settings["gradient_scope"]),
    )
    motion = config.get("model", {}).get("motion", {})
    if motion.get("translation_mode") != "node_fourier":
        raise ValueError("Translation-only auxiliary reconstruction requires node_fourier")
    if motion.get("scale_mode") != "volume_preserving":
        raise ValueError(
            "The controlled translation-only auxiliary experiment requires volume_preserving"
        )
    return auxiliary


def correspondence_from_config(
    config: dict[str, Any],
    auxiliary: TranslationOnlyAuxiliaryConfig | None = None,
) -> CorrespondenceConfig:
    """Resolve the controlled observed-only LNCC correspondence term."""

    settings = config.get("loss", {}).get("correspondence")
    if settings is None or not bool(settings.get("enabled", False)):
        return CorrespondenceConfig()
    required = {
        "mode",
        "weight",
        "window_size",
        "epsilon",
        "gradient_scope",
        "exclude_ed",
        "render_source",
    }
    missing = required - settings.keys()
    if missing:
        raise ValueError(f"Enabled correspondence is missing fields: {sorted(missing)}")
    reconstruction = config.get("loss", {}).get("reconstruction", {})
    motion_weighting = reconstruction.get("motion_weighting")
    if motion_weighting is not None and bool(motion_weighting.get("enabled", False)):
        raise ValueError(
            "LNCC correspondence cannot be combined with observed temporal-variation weighting"
        )
    resolved_auxiliary = auxiliary or translation_only_auxiliary_from_config(config)
    if not resolved_auxiliary.enabled:
        raise ValueError(
            "LNCC correspondence requires enabled translation-only auxiliary reconstruction"
        )
    motion = config.get("model", {}).get("motion", {})
    if motion.get("translation_mode") != "node_fourier":
        raise ValueError("LNCC correspondence requires node_fourier motion")
    if motion.get("scale_mode") != "volume_preserving":
        raise ValueError("The controlled LNCC experiment requires volume_preserving scale")
    return CorrespondenceConfig(
        enabled=True,
        mode=str(settings["mode"]),
        weight=float(settings["weight"]),
        window_size=tuple(int(value) for value in settings["window_size"]),
        epsilon=float(settings["epsilon"]),
        gradient_scope=str(settings["gradient_scope"]),
        exclude_ed=bool(settings["exclude_ed"]),
        render_source=str(settings["render_source"]),
    )


def feature_correspondence_from_config(
    config: dict[str, Any],
    observed: ObservedPhaseDataset,
    subject: ACDCSubject,
    device: torch.device,
    auxiliary: TranslationOnlyAuxiliaryConfig | None = None,
    correspondence: CorrespondenceConfig | None = None,
) -> tuple[FeatureCorrespondenceConfig, FrozenFeatureCorrespondence | None]:
    """Resolve and verify the frozen observed-only feature artifact."""

    settings = config.get("loss", {}).get("feature_correspondence")
    if settings is None or not bool(settings.get("enabled", False)):
        return FeatureCorrespondenceConfig(), None
    required = {
        "mode",
        "weight",
        "encoder_artifact",
        "levels",
        "level_weights",
        "epsilon",
        "gradient_scope",
        "render_source",
        "exclude_ed",
    }
    missing = required - settings.keys()
    if missing:
        raise ValueError(
            f"Enabled feature_correspondence is missing fields: {sorted(missing)}"
        )
    resolved_auxiliary = auxiliary or translation_only_auxiliary_from_config(config)
    if not resolved_auxiliary.enabled:
        raise ValueError("Feature correspondence requires translation-only auxiliary")
    resolved_correspondence = correspondence or correspondence_from_config(
        config, resolved_auxiliary
    )
    if resolved_correspondence.enabled:
        raise ValueError("Feature correspondence cannot be combined with LNCC correspondence")
    reconstruction = config.get("loss", {}).get("reconstruction", {})
    motion_weighting = reconstruction.get("motion_weighting")
    if motion_weighting is not None and bool(motion_weighting.get("enabled", False)):
        raise ValueError("Feature correspondence cannot use temporal-variance weighting")
    motion = config.get("model", {}).get("motion", {})
    if motion.get("translation_mode") != "node_fourier":
        raise ValueError("Feature correspondence requires node_fourier motion")
    if motion.get("scale_mode") != "volume_preserving":
        raise ValueError("Feature correspondence requires volume_preserving scale")
    feature_config = FeatureCorrespondenceConfig(
        enabled=True,
        mode=str(settings["mode"]),
        weight=float(settings["weight"]),
        encoder_artifact=str(settings["encoder_artifact"]),
        levels=tuple(str(value) for value in settings["levels"]),
        level_weights=tuple(float(value) for value in settings["level_weights"]),
        epsilon=float(settings["epsilon"]),
        gradient_scope=str(settings["gradient_scope"]),
        render_source=str(settings["render_source"]),
        exclude_ed=bool(settings["exclude_ed"]),
    )
    preprocessing_hash = preprocessing_fingerprint(
        config,
        processed_affine=subject.processed_affine,
        processed_shape=tuple(subject.volume.shape[:3]),
    )
    encoder, manifest = load_feature_encoder_artifact(
        feature_config.encoder_artifact,
        device=device,
        expected_subject_id=subject.metadata.subject_id,
        expected_observed_indices=observed.normalized_indices,
        expected_seed=int(config["experiment"]["seed"]),
        expected_observed_data_hash=observed_data_hash(observed),
        expected_preprocessing_fingerprint=preprocessing_hash,
    )
    return feature_config, FrozenFeatureCorrespondence(
        encoder, feature_config, manifest
    )


def registration_displacement_from_config(
    config: dict[str, Any],
    observed: ObservedPhaseDataset,
    subject: ACDCSubject,
    device: torch.device,
    dtype: torch.dtype,
    auxiliary: TranslationOnlyAuxiliaryConfig | None = None,
    correspondence: CorrespondenceConfig | None = None,
    feature_config: FeatureCorrespondenceConfig | None = None,
) -> tuple[RegistrationDisplacementConfig, FrozenRegistrationFields | None]:
    """Resolve and authenticate frozen observed-phase registration pseudo-correspondence."""

    settings = config.get("loss", {}).get("registration_displacement")
    if settings is None or not bool(settings.get("enabled", False)):
        return RegistrationDisplacementConfig(), None
    required = {
        "mode",
        "weight",
        "beta_mm",
        "artifact",
        "gradient_scope",
        "exclude_ed",
        "target_space",
        "target_parameterization",
        "detach_sampling_coordinates",
    }
    missing = required - settings.keys()
    if missing:
        raise ValueError(
            f"Enabled registration_displacement is missing fields: {sorted(missing)}"
        )
    resolved_auxiliary = auxiliary or translation_only_auxiliary_from_config(config)
    if not resolved_auxiliary.enabled:
        raise ValueError("Registration displacement requires translation-only auxiliary")
    resolved_correspondence = correspondence or correspondence_from_config(
        config, resolved_auxiliary
    )
    if resolved_correspondence.enabled:
        raise ValueError("Registration displacement cannot be combined with LNCC")
    resolved_feature = feature_config or FeatureCorrespondenceConfig()
    if resolved_feature.enabled:
        raise ValueError("Registration displacement cannot be combined with frozen features")
    reconstruction = config.get("loss", {}).get("reconstruction", {})
    motion_weighting = reconstruction.get("motion_weighting")
    if motion_weighting is not None and bool(motion_weighting.get("enabled", False)):
        raise ValueError("Registration displacement cannot use temporal-variance weighting")
    motion = config.get("model", {}).get("motion", {})
    if motion.get("translation_mode") != "node_fourier":
        raise ValueError("Registration displacement requires node_fourier motion")
    if motion.get("scale_mode") != "volume_preserving":
        raise ValueError("Registration displacement requires volume_preserving scale")
    resolved = RegistrationDisplacementConfig(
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
    artifact = load_registration_artifact(
        resolved.artifact or "",
        device=device,
        dtype=dtype,
        expected_subject_id=subject.metadata.subject_id,
        expected_observed_indices=observed.normalized_indices,
        expected_processed_affine=subject.processed_affine,
        expected_input_data_fingerprint=observed_data_hash(observed),
    )
    return resolved, artifact


def build_subject_components(
    config: dict[str, Any],
    subject: ACDCSubject,
    backend_name: str,
    project_root: str | Path,
    *,
    device_override: str | None = None,
    backend_selection: SmokeBackend | None = None,
) -> SubjectComponents:
    """Construct the existing version-1 subject model and optimizer inputs."""

    selected = backend_selection or select_smoke_backend(backend_name, project_root)
    device = _device(config, backend_name, device_override)
    if config["model"].get("coordinate_system") != "physical_mm":
        raise ValueError("Scientific ACDC components require model.coordinate_system=physical_mm")
    protocol = protocol_from_config(config, subject)
    observed = ObservedPhaseDataset(subject.volume, protocol)
    canonical = CanonicalGaussians.from_ed(
        torch.from_numpy(subject.volume[..., 0]),
        torch.from_numpy(subject.ed_mask.astype(np.int64)),
        torch.from_numpy(subject.processed_affine),
        count=int(config["model"]["initial_gaussians"]),
        seed=int(config["experiment"]["seed"]),
    ).to(device)
    motion = config["model"]["motion_mlp"]
    if int(motion["hidden_layers"]) != 4:
        raise ValueError("Version-1 motion network requires four hidden layers")
    deformation = PeriodicGaussianDeformation(
        canonical,
        node_count=int(config["model"]["control_nodes"]),
        neighbors=int(config["model"]["node_neighbors"]),
        time_frequencies=int(config["model"]["time_frequencies"]),
        hidden_dimension=int(motion["hidden_dimension"]),
        scale_mode=str(config["model"].get("motion", {}).get("scale_mode", "unconstrained")),
        translation_mode=str(
            config["model"].get("motion", {}).get("translation_mode", "shared_mlp")
        ),
        node_embedding_dim=int(config["model"].get("motion", {}).get("node_embedding_dim", 8)),
        node_embedding_seed=int(config["experiment"]["seed"]),
    ).to(device)
    render = config["render"]
    renderer = CoverageAwareVolumeRenderer(
        selected.module,
        output_shape=tuple(int(value) for value in render["output_shape"]),
        epsilon=float(render["epsilon"]),
        beta=float(render["beta"]),
        mode=str(render["mode"]),
        support_sigma=float(render.get("support_sigma", 3.0)),
    ).to(device)
    stages = config["optimization"]["stages"]
    schedule = StageSchedule(
        int(stages["canonical_ed_iterations"]),
        int(stages["motion_iterations"]),
        int(stages["joint_iterations"]),
    )
    rates = config["optimization"]["learning_rates"]
    learning_rates = LearningRates(
        gaussian_means=float(rates["gaussian_means"]),
        intensity=float(rates["intensity"]),
        scale_rotation=float(rates["scale_rotation"]),
        control_nodes=float(rates["control_nodes"]),
        motion_mlp=float(rates["motion_mlp"]),
    )
    loss = config["loss"]
    regularizers = RegularizerConfig(
        temporal_step=float(loss["temporal_step"]),
        spatial_sigma=float(loss["spatial_sigma_mm"]),
        graph_neighbors=int(config["model"]["node_neighbors"]),
        spatial_reduction=str(loss.get("spatial", {}).get("reduction", "weighted_sum")),
        spatial_epsilon=float(loss.get("spatial", {}).get("epsilon", 1e-8)),
        weights=LossWeights(
            temporal=float(loss["temporal_weight"]),
            spatial=float(loss["spatial_weight"]),
            incompressibility=float(loss["incompressibility_weight"]),
            scale=float(loss["scale_weight"]),
        ),
    )
    roi = torch.from_numpy((subject.ed_mask > 0).astype(np.float32)).to(device)
    render_affine = torch.as_tensor(
        subject.processed_affine,
        device=device,
        dtype=deformation.control_nodes.dtype,
    )
    reconstruction_weighting = reconstruction_weighting_from_config(
        config,
        observed,
        roi,
        dtype=deformation.control_nodes.dtype,
    )
    translation_only_auxiliary = translation_only_auxiliary_from_config(config)
    correspondence = correspondence_from_config(config, translation_only_auxiliary)
    feature_config, feature_correspondence = feature_correspondence_from_config(
        config,
        observed,
        subject,
        device,
        translation_only_auxiliary,
        correspondence,
    )
    registration_config, registration_fields = registration_displacement_from_config(
        config,
        observed,
        subject,
        device,
        deformation.control_nodes.dtype,
        translation_only_auxiliary,
        correspondence,
        feature_config,
    )
    return SubjectComponents(
        subject,
        protocol,
        observed,
        deformation,
        renderer,
        selected,
        device,
        schedule,
        learning_rates,
        regularizers,
        roi,
        render_affine,
        reconstruction_weighting,
        translation_only_auxiliary,
        correspondence,
        feature_config,
        feature_correspondence,
        registration_config,
        registration_fields,
    )


def generate_observed_registration_fields(
    config_path: str | Path,
    *,
    subject_value: str,
    output_directory: str | Path | None = None,
) -> dict[str, Any]:
    """Generate one explicit observed-only registration artifact outside training."""

    config = load_config(config_path)
    apply_physical_coordinate_contract(config)
    authorize_execution_role(
        config, operation="Observed registration generation", require_dataset_manifest=True
    )
    if config.get("governance", {}).get("automatic_hyperparameter_selection") is not False:
        raise PermissionError("Registration generation requires automatic selection disabled")
    configured_output = Path(config["registration"]["artifact_output"]).expanduser()
    if output_directory is None:
        output_directory = configured_output
    else:
        requested_output = Path(output_directory).expanduser()
        if requested_output.resolve() != configured_output.resolve():
            raise ValueError(
                "--output-dir must equal registration.artifact_output; "
                f"requested={requested_output.resolve()!s}, "
                f"configured={configured_output.resolve()!s}. "
                "Omit --output-dir to use the resolved configuration value."
            )
        output_directory = requested_output
    subject_id = normalize_subject_id(subject_value)
    subject = dataset_from_mapping(config).load_subject(subject_id)
    protocol = protocol_from_config(config, subject)
    observed = ObservedPhaseDataset(subject.volume, protocol)
    if config["registration"].get("target_phases") == "protocol_observed_non_ed":
        config["registration"]["target_phases"] = list(
            protocol.observed_normalized_indices[1:]
        )
    registration = registration_config_from_mapping(config)
    return generate_observed_registration_artifact(
        observed,
        subject,
        config=registration,
        resolved_config=config,
        output_directory=output_directory,
    )


def pretrain_feature_encoder(
    config_path: str | Path,
    *,
    subject_value: str,
    device_name: str,
    output_directory: str | Path,
) -> dict[str, Any]:
    """Run explicit observed-only feature pretraining and write one immutable artifact."""

    config = load_config(config_path)
    apply_physical_coordinate_contract(config)
    if config.get("governance", {}).get("role") != "development":
        raise PermissionError("Feature pretraining is restricted to development")
    if config.get("governance", {}).get("automatic_hyperparameter_selection") is not False:
        raise PermissionError("Feature pretraining requires automatic selection disabled")
    if config.get("runtime", {}).get("profile_is_paper_eligible") is not False:
        raise PermissionError("Feature pretraining must be paper_eligible=false")
    configured_output = Path(config["feature_pretraining"]["artifact_output"])
    if Path(output_directory).resolve() != configured_output.resolve():
        raise ValueError("--output-dir must equal feature_pretraining.artifact_output")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Feature pretraining requested CUDA, but CUDA is unavailable")
    subject_id = normalize_subject_id(subject_value)
    subject = dataset_from_mapping(config).load_subject(subject_id)
    protocol = protocol_from_config(config, subject)
    observed = ObservedPhaseDataset(subject.volume, protocol)
    expected_indices = tuple(
        int(value)
        for value in config["feature_pretraining"]["observed_normalized_indices"]
    )
    if observed.normalized_indices != expected_indices:
        raise ValueError("Feature pretraining phase list differs from the sparse protocol")
    pretraining = feature_pretraining_config_from_mapping(config)
    return pretrain_observed_feature_encoder(
        observed,
        config=pretraining,
        resolved_config=config,
        subject_id=subject_id,
        processed_affine=subject.processed_affine,
        roi_mask=torch.from_numpy((subject.ed_mask > 0).astype(np.float32)),
        output_directory=output_directory,
        device=device,
    )


def preprocess_acdc_subjects(
    config_path: str | Path,
    *,
    subjects: list[str] | None = None,
    all_training: bool = False,
) -> list[dict[str, Any]]:
    """Populate validated external caches for explicitly selected ACDC subjects."""

    if all_training == bool(subjects):
        raise ValueError("Specify subjects or --all-training, but not both")
    config = load_config(config_path)
    dataset = dataset_from_mapping(config)
    identifiers = (
        list(dataset.subject_ids)
        if all_training
        else [normalize_subject_id(value) for value in subjects or []]
    )
    records = []
    for subject_id in identifiers:
        subject = dataset.load_subject(subject_id, use_cache=True)
        record = audit_record(subject)
        record.update(
            {
                "cache_schema_version": CACHE_SCHEMA_VERSION,
                "cache_path": str(dataset.cache_path_for_subject(subject_id)),
                "original_ed_index": subject.metadata.ed_original_index,
                "original_es_index": subject.metadata.es_original_index,
                "normalized_ed_index": 0,
                "normalized_es_index": subject.metadata.es_reindexed_index,
            }
        )
        records.append(record)
    return records


def _write_json_exclusive(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)


def _write_training_csv(run: ExperimentRun) -> Path:
    destination = run.directory / "training_history.csv"
    records = [json.loads(line) for line in run.log_path.read_text(encoding="utf-8").splitlines()]
    fieldnames = [
        "iteration",
        "stage",
        "phase_index",
        "regularizer_time",
        "reconstruction",
        "temporal",
        "spatial",
        "incompressibility",
        "scale",
        "total",
    ]
    if any("ordinary_reconstruction" in record for record in records):
        fieldnames.extend(["ordinary_reconstruction", "weighted_reconstruction"])
    if any("auxiliary_reconstruction" in record for record in records):
        fieldnames.extend(
            ["auxiliary_reconstruction", "weighted_auxiliary_reconstruction"]
        )
    if any("correspondence_eligible" in record for record in records):
        fieldnames.append("correspondence_eligible")
    if any("correspondence" in record for record in records):
        fieldnames.extend(["correspondence", "weighted_correspondence"])
    if any("feature_correspondence_eligible" in record for record in records):
        fieldnames.append("feature_correspondence_eligible")
    if any("feature_correspondence" in record for record in records):
        fieldnames.extend(
            [
                "feature_correspondence_f1",
                "feature_correspondence_f2",
                "feature_correspondence_f3",
                "feature_correspondence",
                "weighted_feature_correspondence",
            ]
        )
    if any("registration_displacement_eligible" in record for record in records):
        fieldnames.append("registration_displacement_eligible")
    if any("registration_displacement" in record for record in records):
        fieldnames.extend(
            ["registration_displacement", "weighted_registration_displacement"]
        )
    with destination.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    return destination


def _new_run_directory(config: dict[str, Any], subject_id: str, backend_name: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (
        Path(config["paths"]["output_root"])
        / f"patient{subject_id}"
        / f"{timestamp}_{backend_name}"
    )


def train_subject(
    config_path: str | Path,
    *,
    subject_value: str,
    backend_name: str,
    project_root: str | Path,
    run_directory: str | Path | None = None,
    resume_checkpoint: str | Path | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Run or explicitly resume one tracked patient-specific optimization."""

    started = time.perf_counter()
    config = load_config(config_path)
    apply_physical_coordinate_contract(config)
    selected = select_smoke_backend(backend_name, project_root)
    config["render"]["backend"] = selected.identifier
    config["runtime"]["result_classification"] = (
        "engineering_correctness_only"
        if backend_name == "reference"
        else "custom_cuda_scientific_candidate"
    )
    subject_id = normalize_subject_id(subject_value)
    dataset = dataset_from_mapping(config)
    subject = dataset.load_subject(subject_id)
    components = build_subject_components(
        config,
        subject,
        backend_name,
        project_root,
        device_override=device_override,
        backend_selection=selected,
    )
    fourier_initialization = fourier_initialization_from_config(config)
    initialization_inputs = (
        _prepare_authenticated_fourier_initialization(config, components, subject_id)
        if resume_checkpoint is None
        and fourier_initialization.mode == "observed_registration_minimum_norm"
        else None
    )
    if components.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(components.device)
    stages = config["optimization"]["stages"]
    if resume_checkpoint is None:
        directory = (
            Path(run_directory)
            if run_directory
            else _new_run_directory(config, subject_id, backend_name)
        )
        run = ExperimentRun.create(
            directory,
            config=config,
            subject_id=subject_id,
            protocol=components.protocol,
            seed=int(config["experiment"]["seed"]),
        )
        _write_json_exclusive(run.directory / "metadata.json", asdict(subject.metadata))
        _write_json_exclusive(run.directory / "phase_protocol.json", asdict(components.protocol))
        _write_json_exclusive(run.directory / "environment.json", environment_report())
        _write_json_exclusive(
            run.directory / "segmentation_audit.json",
            {key: dict(value) for key, value in subject.segmentation_audits.items()},
        )
        if components.reconstruction_weighting is not None:
            _write_json_exclusive(
                run.directory / "temporal_variation_weight_audit.json",
                components.reconstruction_weighting.audit,
            )
        if components.feature_correspondence is not None:
            _write_json_exclusive(
                run.directory / "feature_encoder_provenance.json",
                components.feature_correspondence.artifact_manifest,
            )
        if components.registration_fields is not None:
            _write_json_exclusive(
                run.directory / "registration_artifact_provenance.json",
                components.registration_fields.manifest,
            )
    else:
        if run_directory is None:
            raise ValueError("--resume requires the existing --run-dir")
        directory = Path(run_directory)
        saved_config = yaml.safe_load(
            (directory / "resolved_config.yaml").read_text(encoding="utf-8")
        )
        require_physical_coordinate_contract(saved_config)
        if configuration_hash(saved_config) != configuration_hash(config):
            raise ValueError("Resume configuration differs from the saved resolved configuration")
        run = ExperimentRun.open_for_resume(directory, config=config, subject_id=subject_id)
        if components.reconstruction_weighting is not None and not (
            run.directory / "temporal_variation_weight_audit.json"
        ).is_file():
            raise FileNotFoundError(
                "Enabled temporal-variation weighting resume is missing its fixed-map audit"
            )
        if components.feature_correspondence is not None:
            provenance_path = run.directory / "feature_encoder_provenance.json"
            if not provenance_path.is_file():
                raise FileNotFoundError("Feature run resume is missing encoder provenance")
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            expected_hash = components.feature_correspondence.artifact_manifest.get(
                "artifact_hash"
            )
            if provenance.get("artifact_hash") != expected_hash:
                raise ValueError("Feature run resume artifact hash mismatch")
        if components.registration_fields is not None:
            provenance_path = run.directory / "registration_artifact_provenance.json"
            if not provenance_path.is_file():
                raise FileNotFoundError("Registration run resume is missing artifact provenance")
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            if provenance.get("manifest_hash") != components.registration_fields.manifest_hash:
                raise ValueError("Registration run resume artifact hash mismatch")
    trainer = PatientSpecificTrainer(
        components.observed,
        components.deformation,
        components.renderer,
        schedule=components.schedule,
        learning_rates=components.learning_rates,
        regularizers=components.regularizers,
        roi_mask=components.roi_mask,
        reconstruction_l1_spatial_weight=(
            None
            if components.reconstruction_weighting is None
            else components.reconstruction_weighting.weight
        ),
        translation_only_auxiliary=components.translation_only_auxiliary,
        correspondence=components.correspondence,
        feature_correspondence_config=components.feature_correspondence_config,
        feature_correspondence=components.feature_correspondence,
        registration_displacement_config=components.registration_displacement_config,
        registration_fields=components.registration_fields,
        fourier_initialization=fourier_initialization,
        render_affine=components.render_affine,
        stage2_train_canonical=tuple(stages["stage2_train_canonical"]),
        seed=int(config["experiment"]["seed"]),
        deterministic=bool(config["optimization"]["deterministic"]),
        run=run,
    )
    if resume_checkpoint is not None:
        checkpoint = (
            run.checkpoint_directory / "latest.pt"
            if str(resume_checkpoint) == "latest"
            else Path(resume_checkpoint)
        )
        trainer.resume(checkpoint)
    elif initialization_inputs is not None:
        initialization_report = trainer.initialize_stage2_from_authenticated_fourier(
            initialization_inputs["checkpoint_state"],
            initialization_inputs["sine_coefficients"],
            initialization_inputs["cosine_coefficients"],
            provenance=initialization_inputs["provenance"],
        )
        _write_json_exclusive(
            run.directory / "fourier_initialization_provenance.json",
            {
                **initialization_inputs["provenance"],
                **initialization_report,
                "conceptual_stage1_iterations": components.schedule.stage1_iterations,
                "new_optimization_iterations": (
                    components.schedule.stage2_iterations + components.schedule.stage3_iterations
                ),
            },
        )
        trainer.save_checkpoint(components.schedule.stage1_iterations - 1)
    trainer.fit(checkpoint_interval=int(config["optimization"]["checkpoint_interval"]))
    final_checkpoint = run.save_final_checkpoint(trainer.checkpoint_state())
    history = _write_training_csv(run)
    elapsed = time.perf_counter() - started
    manifest = json.loads((run.directory / "run_manifest.json").read_text(encoding="utf-8"))
    summary = {
        "status": "complete",
        "subject_id": subject_id,
        "rasterizer_backend": selected.identifier,
        "result_classification": config["runtime"]["result_classification"],
        "scale_mode": components.deformation.scale_mode,
        "translation_mode": components.deformation.translation_mode,
        "fourier_initialization": {
            **asdict(fourier_initialization),
            "applied": trainer.fourier_initialization_applied,
            "provenance": trainer.fourier_initialization_provenance,
        },
        "conceptual_iterations": trainer.next_iteration,
        "new_optimization_iterations": (
            trainer.next_iteration - components.schedule.stage1_iterations
            if trainer.fourier_initialization_applied
            else trainer.next_iteration
        ),
        "coordinate_contract": PHYSICAL_COORDINATE_CONTRACT,
        "scientific_geometry_valid": True,
        "retraining_required": False,
        "configuration_hash": run.config_hash,
        "seed": int(config["experiment"]["seed"]),
        "git_commit": manifest["git_commit"],
        "iterations": trainer.next_iteration,
        "gaussian_count": int(components.deformation.canonical.mu.shape[0]),
        "node_count": int(components.deformation.control_nodes.shape[0]),
        "reconstruction_motion_weighting": (
            "disabled"
            if components.reconstruction_weighting is None
            else components.reconstruction_weighting.audit["mode"]
        ),
        "translation_only_auxiliary": asdict(components.translation_only_auxiliary),
        "correspondence": asdict(components.correspondence),
        "feature_correspondence": asdict(components.feature_correspondence_config),
        "feature_artifact_hash": (
            None
            if components.feature_correspondence is None
            else components.feature_correspondence.artifact_manifest["artifact_hash"]
        ),
        "registration_displacement": asdict(
            components.registration_displacement_config
        ),
        "registration_manifest_hash": (
            None
            if components.registration_fields is None
            else components.registration_fields.manifest_hash
        ),
        "wall_clock_seconds": elapsed,
        "stage_wall_time_seconds": trainer.stage_wall_time_seconds,
        "peak_gpu_memory_bytes": (
            int(torch.cuda.max_memory_allocated(components.device))
            if components.device.type == "cuda"
            else None
        ),
        "final_checkpoint": str(final_checkpoint),
        "training_history": str(history),
    }
    _write_json_exclusive(run.directory / "training_summary.json", summary)
    return {"run_directory": str(run.directory), **summary}


@dataclass(frozen=True)
class RestoredSubjectRun:
    run_directory: Path
    config: dict[str, Any]
    subject: ACDCSubject
    protocol: PhaseProtocol
    deformation: PeriodicGaussianDeformation
    renderer: CoverageAwareVolumeRenderer
    backend: SmokeBackend
    device: torch.device
    render_affine: torch.Tensor
    checkpoint: Path
    feature_correspondence: FrozenFeatureCorrespondence | None = None
    registration_fields: FrozenRegistrationFields | None = None


def preflight_correspondence(
    config_path: str | Path,
    *,
    subject_value: str,
    backend_name: str,
    project_root: str | Path,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Audit the initialized observed-only LNCC objective without training or artifacts."""

    config = load_config(config_path)
    apply_physical_coordinate_contract(config)
    selected = select_smoke_backend(backend_name, project_root)
    config["render"]["backend"] = selected.identifier
    config["runtime"]["result_classification"] = "development_correspondence_preflight"
    if config.get("governance", {}).get("role") != "development":
        raise PermissionError("Correspondence preflight is restricted to development runs")
    if config.get("governance", {}).get("automatic_hyperparameter_selection") is not False:
        raise PermissionError("Correspondence preflight requires automatic selection disabled")
    if config.get("runtime", {}).get("profile_is_paper_eligible") is not False:
        raise PermissionError("Correspondence preflight must be paper_eligible=false")
    subject_id = normalize_subject_id(subject_value)
    dataset = dataset_from_mapping(config)
    subject = dataset.load_subject(subject_id)
    components = build_subject_components(
        config,
        subject,
        backend_name,
        project_root,
        device_override=device_override,
        backend_selection=selected,
    )
    if not components.correspondence.enabled:
        raise ValueError("Correspondence preflight requires correspondence.enabled=true")
    if components.protocol.es_normalized_index in components.protocol.observed_normalized_indices:
        raise RuntimeError("Correspondence preflight requires hidden ES")
    from sparsecardiogs.motion_field_audit import gradient_and_regularizer_audit

    restored = RestoredSubjectRun(
        Path("<correspondence-preflight>"),
        config,
        subject,
        components.protocol,
        components.deformation,
        components.renderer,
        selected,
        components.device,
        components.render_affine,
        Path("<no-checkpoint-created>"),
    )
    audit = gradient_and_regularizer_audit(restored)
    auxiliary = audit["translation_only_auxiliary"]
    correspondence = audit["correspondence"]
    return {
        "status": "complete",
        "optimizer_constructed": False,
        "optimizer_step_performed": False,
        "artifacts_created": False,
        "subject_id": subject_id,
        "backend": selected.identifier,
        "observed_normalized_indices": list(
            components.protocol.observed_normalized_indices
        ),
        "held_out_targets_accessed": False,
        "es_observed": False,
        "primary": {
            "reconstruction_loss": auxiliary["primary_reconstruction"],
            "translation_gradient_l2": auxiliary["primary_translation_gradient_l2"],
            "scale_gradient_l2": auxiliary["primary_scale_gradient_l2"],
        },
        "translation_only_auxiliary": {
            "raw_loss": auxiliary["auxiliary_reconstruction"],
            "weighted_contribution": auxiliary[
                "weighted_auxiliary_reconstruction_contribution"
            ],
            "raw_translation_gradient_l2": auxiliary[
                "auxiliary_translation_gradient_l2_before_weight"
            ],
            "weighted_translation_gradient_l2": auxiliary[
                "weighted_auxiliary_translation_gradient_l2"
            ],
        },
        "correspondence": correspondence,
        "combined": {
            "translation_gradient_l2": correspondence[
                "combined_reconstruction_correspondence_translation_gradient_l2"
            ],
            "scale_gradient_l2": correspondence["combined_scale_gradient_l2"],
            "translation_to_scale_gradient_ratio": correspondence[
                "combined_translation_to_scale_gradient_ratio"
            ],
            "regularizer_to_translation_gradient_ratio": correspondence[
                "regularizer_to_combined_translation_gradient_ratio"
            ],
        },
    }


def preflight_feature_correspondence(
    config_path: str | Path,
    *,
    subject_value: str,
    backend_name: str,
    project_root: str | Path,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Audit one frozen feature artifact without constructing a training optimizer."""

    config = load_config(config_path)
    apply_physical_coordinate_contract(config)
    selected = select_smoke_backend(backend_name, project_root)
    config["render"]["backend"] = selected.identifier
    config["runtime"]["result_classification"] = (
        "development_feature_correspondence_preflight"
    )
    if config.get("governance", {}).get("role") != "development":
        raise PermissionError("Feature preflight is restricted to development")
    if config.get("governance", {}).get("automatic_hyperparameter_selection") is not False:
        raise PermissionError("Feature preflight requires automatic selection disabled")
    if config.get("runtime", {}).get("profile_is_paper_eligible") is not False:
        raise PermissionError("Feature preflight must be paper_eligible=false")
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
    if not components.feature_correspondence_config.enabled:
        raise ValueError("Feature preflight requires feature_correspondence.enabled=true")
    if components.feature_correspondence is None:
        raise RuntimeError("Feature preflight did not load the configured artifact")
    if components.protocol.es_normalized_index in components.protocol.observed_normalized_indices:
        raise RuntimeError("Feature preflight requires hidden ES")
    from sparsecardiogs.motion_field_audit import gradient_and_regularizer_audit

    restored = RestoredSubjectRun(
        Path("<feature-correspondence-preflight>"),
        config,
        subject,
        components.protocol,
        components.deformation,
        components.renderer,
        selected,
        components.device,
        components.render_affine,
        Path("<no-checkpoint-created>"),
        components.feature_correspondence,
    )
    audit = gradient_and_regularizer_audit(restored)
    auxiliary = audit["translation_only_auxiliary"]
    feature = audit["feature_correspondence"]
    return {
        "status": "complete",
        "optimizer_constructed": False,
        "optimizer_step_performed": False,
        "artifacts_created": False,
        "subject_id": subject_id,
        "backend": selected.identifier,
        "observed_normalized_indices": list(
            components.protocol.observed_normalized_indices
        ),
        "held_out_targets_accessed": False,
        "es_observed": False,
        "feature_artifact": {
            "path": components.feature_correspondence_config.encoder_artifact,
            "hash": components.feature_correspondence.artifact_manifest["artifact_hash"],
            "seed": components.feature_correspondence.artifact_manifest["seed"],
            "observed_normalized_indices": components.feature_correspondence.artifact_manifest[
                "observed_normalized_indices"
            ],
            "encoder_architecture": components.feature_correspondence.artifact_manifest[
                "encoder_architecture"
            ],
        },
        "primary": {
            "reconstruction_loss": auxiliary["primary_reconstruction"],
            "translation_gradient_l2": auxiliary["primary_translation_gradient_l2"],
            "scale_gradient_l2": auxiliary["primary_scale_gradient_l2"],
        },
        "translation_only_auxiliary": {
            "raw_loss": auxiliary["auxiliary_reconstruction"],
            "weighted_contribution": auxiliary[
                "weighted_auxiliary_reconstruction_contribution"
            ],
            "raw_translation_gradient_l2": auxiliary[
                "auxiliary_translation_gradient_l2_before_weight"
            ],
            "weighted_translation_gradient_l2": auxiliary[
                "weighted_auxiliary_translation_gradient_l2"
            ],
        },
        "feature_correspondence": feature,
        "combined": {
            "translation_gradient_l2": feature["combined_translation_gradient_l2"],
            "scale_gradient_l2": feature["combined_scale_gradient_l2"],
            "translation_to_scale_gradient_ratio": feature[
                "combined_translation_to_scale_gradient_ratio"
            ],
            "regularizer_to_translation_gradient_ratio": feature[
                "regularizer_to_combined_translation_gradient_ratio"
            ],
        },
    }


def preflight_registration_displacement(
    config_path: str | Path,
    *,
    subject_value: str,
    backend_name: str,
    project_root: str | Path,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Audit frozen observed registration supervision without optimization or field generation."""

    config = load_config(config_path)
    apply_physical_coordinate_contract(config)
    selected = select_smoke_backend(backend_name, project_root)
    config["render"]["backend"] = selected.identifier
    config["runtime"]["result_classification"] = (
        "development_registration_displacement_preflight"
    )
    if config.get("governance", {}).get("role") != "development":
        raise PermissionError("Registration preflight is restricted to development")
    if config.get("governance", {}).get("automatic_hyperparameter_selection") is not False:
        raise PermissionError("Registration preflight requires automatic selection disabled")
    if config.get("runtime", {}).get("profile_is_paper_eligible") is not False:
        raise PermissionError("Registration preflight must be paper_eligible=false")
    subject_id = normalize_subject_id(subject_value)
    subject = dataset_from_mapping(config).load_subject(subject_id)
    configure_determinism(int(config["experiment"]["seed"]), deterministic=True)
    components = build_subject_components(
        config,
        subject,
        backend_name,
        project_root,
        device_override=device_override,
        backend_selection=selected,
    )
    if not components.registration_displacement_config.enabled:
        raise ValueError("Preflight requires registration_displacement.enabled=true")
    if components.registration_fields is None:
        raise RuntimeError("Preflight did not load the configured registration artifact")
    if components.protocol.es_normalized_index in components.protocol.observed_normalized_indices:
        raise RuntimeError("Registration preflight requires hidden ES")
    from sparsecardiogs.motion_field_audit import gradient_and_regularizer_audit

    restored = RestoredSubjectRun(
        Path("<registration-displacement-preflight>"),
        config,
        subject,
        components.protocol,
        components.deformation,
        components.renderer,
        selected,
        components.device,
        components.render_affine,
        Path("<no-checkpoint-created>"),
        None,
        components.registration_fields,
    )
    audit = gradient_and_regularizer_audit(restored)
    registration = audit["registration_displacement"]
    auxiliary = audit["translation_only_auxiliary"]
    fit = registration["fit"]
    if fit is None:
        raise RuntimeError("Registration preflight failed to evaluate an observed target")
    target_phase = int(audit["observed_normalized_phase_index"])
    target = components.registration_fields.target_for_nodes(
        target_phase, components.deformation.control_nodes
    )
    spatial_variance = float(target.var(dim=0, unbiased=False).sum().detach().cpu())
    return {
        "status": "complete",
        "optimizer_constructed": False,
        "optimizer_step_performed": False,
        "registration_fields_generated": False,
        "artifacts_created": False,
        "subject_id": subject_id,
        "backend": selected.identifier,
        "observed_normalized_indices": list(components.observed.normalized_indices),
        "held_out_targets_accessed": False,
        "es_observed": False,
        "registration_artifact": {
            "path": str(components.registration_fields.directory),
            "manifest_hash": components.registration_fields.manifest_hash,
            "source_phase": components.registration_fields.manifest["source_phase"],
            "target_phases": components.registration_fields.manifest[
                "target_observed_phases"
            ],
            "coordinate_contract": components.registration_fields.manifest[
                "coordinate_contract"
            ],
            "field_hashes": registration["field_hashes"],
        },
        "selected_observed_phase": {
            "phase_index": target_phase,
            "registration_mean_displacement_mm": fit[
                "registration_mean_displacement_mm"
            ],
            "registration_p95_displacement_mm": fit[
                "registration_p95_displacement_mm"
            ],
            "registration_spatial_variance_mm2": spatial_variance,
        },
        "primary": {
            "reconstruction_loss": auxiliary["primary_reconstruction"],
            "translation_gradient_l2": auxiliary["primary_translation_gradient_l2"],
            "scale_gradient_l2": auxiliary["primary_scale_gradient_l2"],
        },
        "translation_only_auxiliary": {
            "raw_loss": auxiliary["auxiliary_reconstruction"],
            "weighted_contribution": auxiliary[
                "weighted_auxiliary_reconstruction_contribution"
            ],
            "raw_translation_gradient_l2": auxiliary[
                "auxiliary_translation_gradient_l2_before_weight"
            ],
            "weighted_translation_gradient_l2": auxiliary[
                "weighted_auxiliary_translation_gradient_l2"
            ],
        },
        "registration_displacement": registration,
        "combined": {
            "translation_gradient_l2": registration["combined_translation_gradient_l2"],
            "scale_gradient_l2": registration["combined_scale_gradient_l2"],
            "translation_to_scale_gradient_ratio": registration[
                "combined_translation_to_scale_gradient_ratio"
            ],
            "regularizer_to_translation_gradient_ratio": registration[
                "regularizer_to_combined_translation_gradient_ratio"
            ],
        },
        "quality_gate": {
            "automatic_threshold_encoded": False,
            "requires_human_review_before_training": True,
        },
    }


def preflight_fourier_initialization(
    config_path: str | Path,
    *,
    subject_value: str,
    backend_name: str,
    project_root: str | Path,
    stage1_source_run: str | Path | None = None,
    fourier_initialization: str | Path | None = None,
    registration_artifact: str | Path | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Verify the observed-only Stage-2 initialization without constructing an optimizer."""

    config = load_config(config_path)
    apply_physical_coordinate_contract(config)
    initialization = fourier_initialization_from_config(config)
    if initialization.mode != "observed_registration_minimum_norm":
        raise ValueError("Fourier initialization preflight requires the enabled initialization")
    supplied = {
        "stage1_source_run": stage1_source_run,
        "artifact": fourier_initialization,
    }
    configured = {
        "stage1_source_run": initialization.stage1_source_run,
        "artifact": initialization.artifact,
    }
    for key, value in supplied.items():
        if value is None or Path(value).resolve() == Path(configured[key] or "").resolve():
            continue
        configured_value = str(configured[key] or "")
        if "$" in configured_value:
            raise ValueError(
                f"Preflight {key} cannot be compared because the configuration still contains "
                f"an unresolved environment variable: {configured_value}. Export it before "
                "running Python or add it to .env.local, then reload .env.local."
            )
        raise ValueError(
            f"Preflight {key} differs from the resolved configuration: CLI={value}, "
            f"configuration={configured_value}"
        )
    configured_registration = config["loss"]["registration_displacement"]["artifact"]
    if registration_artifact is not None and Path(registration_artifact).resolve() != Path(
        configured_registration
    ).resolve():
        raise ValueError("Preflight registration artifact differs from resolved configuration")
    authorize_execution_role(
        config, operation="Fourier initialization preflight", require_dataset_manifest=True
    )
    if config.get("governance", {}).get("automatic_hyperparameter_selection") is not False:
        raise PermissionError("Automatic hyperparameter selection must remain disabled")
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
    prepared = _prepare_authenticated_fourier_initialization(config, components, subject_id)
    deformation = components.deformation
    source_state = prepared["checkpoint_state"]["deformation"]
    deformation.load_state_dict(source_state)
    sine = deformation.fourier_sine_coefficients
    cosine = deformation.fourier_cosine_coefficients
    if sine is None or cosine is None:
        raise RuntimeError("Preflight model lacks node-Fourier translation")
    pre_norm = float(
        torch.sqrt(sine.detach().double().square().sum() + cosine.detach().double().square().sum())
        .cpu()
    )
    if pre_norm != 0.0:
        raise ValueError("Authenticated Stage-1 Fourier coefficients are not exactly zero")
    non_fourier_before = {
        name: value.detach().clone()
        for name, value in deformation.state_dict().items()
        if name not in {"fourier_sine_coefficients", "fourier_cosine_coefficients"}
    }
    target_phases = components.protocol.observed_normalized_indices[1:]
    times = torch.tensor(
        [phase / components.protocol.total_frames for phase in target_phases],
        device=components.device,
        dtype=deformation.control_nodes.dtype,
    )
    dynamic_scale_before = torch.stack(
        [deformation(time).log_scale.detach().clone() for time in times]
    )
    with torch.no_grad():
        sine.copy_(prepared["sine_coefficients"].to(device=sine.device, dtype=sine.dtype))
        cosine.copy_(prepared["cosine_coefficients"].to(device=cosine.device, dtype=cosine.dtype))
    non_fourier_unchanged = all(
        torch.equal(deformation.state_dict()[name], value)
        for name, value in non_fourier_before.items()
    )
    dynamic_scale_after = torch.stack(
        [deformation(time).log_scale.detach().clone() for time in times]
    )
    dynamic_log_scale = dynamic_scale_after - deformation.canonical.log_scale.detach()
    dynamic_log_scale_magnitude = torch.linalg.vector_norm(dynamic_log_scale, dim=-1)
    post_norm = float(
        torch.sqrt(sine.detach().double().square().sum() + cosine.detach().double().square().sum())
        .cpu()
    )
    phase_records = []
    for position, (phase, phase_time) in enumerate(
        zip(target_phases, times, strict=True)
    ):
        predicted = deformation.node_fourier_translation(phase_time)
        target = prepared["registration_targets"][:, position].to(components.device)
        phase_records.append(
            {
                "normalized_phase_index": phase,
                **displacement_fit_metrics(predicted, target),
            }
        )
    reference_times = torch.tensor(
        [phase / components.protocol.total_frames for phase in target_phases],
        dtype=torch.float32,
    )
    reference_predictions = evaluate_node_fourier_translation(
        reference_times,
        PeriodicTimeEncoding(int(config["model"]["time_frequencies"])),
        prepared["sine_coefficients"].cpu(),
        prepared["cosine_coefficients"].cpu(),
    ).permute(1, 0, 2)
    reference_targets = prepared["registration_targets"].detach().cpu().to(torch.float32)
    reference_fit = displacement_fit_metrics(reference_predictions, reference_targets)
    reference_maximum_fit_error = float(reference_fit["endpoint_error_maximum_mm"])
    maximum_reference_displacement = float(
        torch.linalg.vector_norm(reference_predictions, dim=-1).max()
    )
    replay_roundoff_bound = fourier_float32_replay_roundoff_mm(
        maximum_reference_displacement
    )
    runtime_replay_tolerance = max(
        FOURIER_PREFLIGHT_ABSOLUTE_TOLERANCE_MM,
        reference_maximum_fit_error + replay_roundoff_bound,
    )
    anchor = deformation.node_fourier_translation(torch.tensor(0.0, device=components.device))
    closure = deformation.node_fourier_translation(torch.tensor(1.0, device=components.device))
    maximum_fit_error = max(
        record["endpoint_error_maximum_mm"] for record in phase_records
    )
    anchor_error = float(anchor.abs().max().detach().cpu())
    closure_error = float(closure.abs().max().detach().cpu())
    if not all(
        torch.isfinite(value).all().item()
        for value in (anchor, closure, sine, cosine)
    ):
        raise ValueError("Fourier initialization preflight produced non-finite values")
    artifact_fit_aggregate = prepared["artifact_diagnostic"].get(
        "observed_phase_fit", {}
    ).get("aggregate", {})
    artifact_fit_error = float(
        artifact_fit_aggregate.get("endpoint_error_maximum_mm", float("inf"))
    )
    if artifact_fit_error > FOURIER_PREFLIGHT_ABSOLUTE_TOLERANCE_MM:
        raise ValueError(
            "Authenticated Fourier artifact fit itself exceeds the strict artifact tolerance: "
            f"error={artifact_fit_error} mm, "
            f"tolerance={FOURIER_PREFLIGHT_ABSOLUTE_TOLERANCE_MM} mm"
        )
    if maximum_fit_error > runtime_replay_tolerance:
        artifact_diagnostic = prepared["artifact_diagnostic"]
        numerical_context = {
            "runtime_maximum_endpoint_error_mm": maximum_fit_error,
            "runtime_replay_tolerance_mm": runtime_replay_tolerance,
            "strict_artifact_fit_tolerance_mm": FOURIER_PREFLIGHT_ABSOLUTE_TOLERANCE_MM,
            "cpu_reference_maximum_endpoint_error_mm": reference_maximum_fit_error,
            "float32_replay_roundoff_bound_mm": replay_roundoff_bound,
            "maximum_reference_displacement_mm": maximum_reference_displacement,
            "runtime_per_phase": phase_records,
            "artifact_fit_aggregate": artifact_diagnostic.get(
                "observed_phase_fit", {}
            ).get("aggregate"),
            "design_matrix": artifact_diagnostic.get("design_matrix"),
            "total_frames": components.protocol.total_frames,
            "observed_target_phases": list(target_phases),
            "coefficient_dtype": str(sine.dtype),
            "runtime_device": str(components.device),
        }
        raise ValueError(
            "Authenticated Fourier coefficients do not reproduce observed registration "
            f"targets within the derived {runtime_replay_tolerance} mm replay bound. "
            f"Numerical context: {json.dumps(numerical_context, sort_keys=True)}"
        )
    if max(anchor_error, closure_error) > FOURIER_PREFLIGHT_ABSOLUTE_TOLERANCE_MM:
        raise ValueError(
            "Fourier initialization violates ED anchoring or periodic closure within "
            f"{FOURIER_PREFLIGHT_ABSOLUTE_TOLERANCE_MM} mm"
        )
    from sparsecardiogs.spatial_initialization_audit import _minimum_norm_gradient_audit

    restored = RestoredSubjectRun(
        Path("<fourier-initialization-preflight>"),
        config,
        subject,
        components.protocol,
        deformation,
        components.renderer,
        selected,
        components.device,
        components.render_affine,
        prepared["checkpoint"],
        components.feature_correspondence,
        components.registration_fields,
    )
    objective = _minimum_norm_gradient_audit(
        restored,
        components.registration_fields,
        prepared["registration_targets"],
        prepared["checkpoint_state"]["regularizer_edges"],
        config,
        config,
    )
    return {
        "status": "complete",
        "subject_id": subject_id,
        "backend": selected.identifier,
        "stage1_checkpoint": prepared["provenance"]["stage1_checkpoint"],
        "stage1_checkpoint_sha256": prepared["provenance"]["stage1_checkpoint_sha256"],
        "artifact_verification": prepared["provenance"],
        "pre_initialization_fourier_l2": pre_norm,
        "post_initialization_fourier_l2": post_norm,
        "fourier_tensors_exactly_equal_artifact": bool(
            torch.equal(sine.detach().cpu(), prepared["sine_coefficients"].to(sine.dtype))
            and torch.equal(cosine.detach().cpu(), prepared["cosine_coefficients"].to(cosine.dtype))
        ),
        "non_fourier_stage1_state_unchanged": non_fourier_unchanged,
        "canonical_gaussians_unchanged": non_fourier_unchanged,
        "dynamic_scale_unchanged": bool(torch.equal(dynamic_scale_before, dynamic_scale_after)),
        "dynamic_log_scale_magnitude": {
            "mean": float(dynamic_log_scale_magnitude.mean().cpu()),
            "p95": float(torch.quantile(dynamic_log_scale_magnitude, 0.95).cpu()),
            "maximum": float(dynamic_log_scale_magnitude.max().cpu()),
        },
        "post_initialization_registration_fit": phase_records,
        "observed_registration_fit_verification": {
            "approximately_exact": True,
            "maximum_endpoint_error_mm": maximum_fit_error,
            "runtime_replay_tolerance_mm": runtime_replay_tolerance,
            "strict_artifact_fit_tolerance_mm": FOURIER_PREFLIGHT_ABSOLUTE_TOLERANCE_MM,
            "artifact_maximum_endpoint_error_mm": artifact_fit_error,
            "cpu_reference_maximum_endpoint_error_mm": reference_maximum_fit_error,
            "float32_replay_roundoff_bound_mm": replay_roundoff_bound,
            "roundoff_factor": FOURIER_FLOAT32_REPLAY_ROUNDOFF_FACTOR,
            "tolerance_derivation": (
                "max(strict artifact tolerance, CPU reference fit error plus float32 "
                "12-term Fourier replay roundoff bound)"
            ),
        },
        "continuous_trajectory": {
            "anchor_t0_maximum_absolute_mm": anchor_error,
            "closure_t1_maximum_absolute_mm": closure_error,
            "within_absolute_tolerance": True,
            "absolute_tolerance_mm": FOURIER_PREFLIGHT_ABSOLUTE_TOLERANCE_MM,
        },
        "objective_and_gradient_audit": objective,
        "stage2_optimizer_plan": {
            "optimizer_class": str(config["optimization"]["optimizer"]),
            "parameter_groups": {
                "gaussian_means": components.learning_rates.gaussian_means,
                "intensity": components.learning_rates.intensity,
                "scale_rotation": components.learning_rates.scale_rotation,
                "control_nodes": components.learning_rates.control_nodes,
                "motion_mlp": components.learning_rates.motion_mlp,
            },
            "source_optimizer_state_loaded": False,
            "initial_optimizer_state_entry_count": 0,
            "constructed_during_preflight": False,
        },
        "optimizer_constructed": False,
        "optimizer_step_performed": False,
        "held_out_targets_accessed": False,
        "hidden_es_accessed": False,
        "requires_human_review_before_training": True,
        "automatic_success_threshold": False,
    }


def restore_subject_run(
    run_directory: str | Path,
    *,
    backend_name: str,
    project_root: str | Path,
    checkpoint: str | Path | None = None,
    device_override: str | None = None,
) -> RestoredSubjectRun:
    """Restore an exact trained run without constructing an optimizer."""

    run_path = Path(run_directory)
    config = yaml.safe_load((run_path / "resolved_config.yaml").read_text(encoding="utf-8"))
    require_physical_coordinate_contract(config)
    manifest = json.loads((run_path / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("configuration_hash") != configuration_hash(config):
        raise ValueError("Saved resolved configuration does not match the run manifest hash")
    selected = select_smoke_backend(backend_name, project_root)
    if config["render"].get("backend") != selected.identifier:
        raise ValueError("Requested evaluation backend differs from the backend saved by training")
    subject_id = normalize_subject_id(manifest["subject_id"])
    dataset: ACDCDataset = dataset_from_mapping(config)
    subject = dataset.load_subject(subject_id)
    protocol = phase_protocol_from_dict(manifest["protocol"])
    expected_protocol = protocol_from_config(config, subject)
    if protocol != expected_protocol:
        raise ValueError("Saved phase protocol does not match configuration and subject metadata")
    components = build_subject_components(
        config,
        subject,
        backend_name,
        project_root,
        device_override=device_override,
        backend_selection=selected,
    )
    checkpoint_path = Path(checkpoint) if checkpoint else run_path / "checkpoints" / "final.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Evaluation checkpoint not found: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location=components.device, weights_only=False)
    if state.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Evaluation checkpoint schema is unsupported")
    if state.get("configuration_hash") != configuration_hash(config):
        raise ValueError("Evaluation checkpoint configuration hash mismatch")
    if state.get("protocol") != asdict(protocol):
        raise ValueError("Evaluation checkpoint phase protocol mismatch")
    if state.get("subject_id") != subject_id:
        raise ValueError("Evaluation checkpoint subject mismatch")
    checkpoint_scale_mode = state.get("scale_mode", "unconstrained")
    if checkpoint_scale_mode != components.deformation.scale_mode:
        raise ValueError(
            "Evaluation checkpoint scale_mode does not match the resolved configuration"
        )
    checkpoint_translation_mode = state.get("translation_mode", "shared_mlp")
    if checkpoint_translation_mode != components.deformation.translation_mode:
        raise ValueError(
            "Evaluation checkpoint translation_mode does not match the resolved configuration"
        )
    if state.get("feature_correspondence", asdict(FeatureCorrespondenceConfig())) != asdict(
        components.feature_correspondence_config
    ):
        raise ValueError("Evaluation checkpoint feature correspondence mismatch")
    expected_feature_hash = (
        None
        if components.feature_correspondence is None
        else components.feature_correspondence.artifact_manifest["artifact_hash"]
    )
    if state.get("feature_artifact_hash") != expected_feature_hash:
        raise ValueError("Evaluation checkpoint feature artifact hash mismatch")
    if state.get(
        "registration_displacement", asdict(RegistrationDisplacementConfig())
    ) != asdict(components.registration_displacement_config):
        raise ValueError("Evaluation checkpoint registration displacement mismatch")
    expected_registration_hash = (
        None
        if components.registration_fields is None
        else components.registration_fields.manifest_hash
    )
    if state.get("registration_manifest_hash") != expected_registration_hash:
        raise ValueError("Evaluation checkpoint registration artifact hash mismatch")
    components.deformation.load_state_dict(state["deformation"])
    components.deformation.eval()
    components.renderer.eval()
    return RestoredSubjectRun(
        run_path,
        config,
        subject,
        protocol,
        components.deformation,
        components.renderer,
        selected,
        components.device,
        components.render_affine,
        checkpoint_path,
        components.feature_correspondence,
        components.registration_fields,
    )
