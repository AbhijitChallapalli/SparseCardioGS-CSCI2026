"""Three-stage, patient-specific SparseCardioGS optimization and run artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from enum import Enum
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import Tensor

from sparsecardiogs.data.phases import ObservedPhaseDataset, PhaseProtocol
from sparsecardiogs.environment import environment_report
from sparsecardiogs.governance import CohortRunGuard
from sparsecardiogs.losses import (
    FeatureCorrespondenceConfig,
    FrozenFeatureCorrespondence,
    LossComponents,
    LossWeights,
    control_node_edges,
    local_normalized_cross_correlation_loss,
    myocardial_incompressibility_loss,
    reconstruction_loss,
    registration_displacement_loss,
    scale_regularization_loss,
    spatial_motion_smoothness_loss,
    temporal_acceleration_loss,
    total_objective,
)
from sparsecardiogs.models.motion import PeriodicGaussianDeformation
from sparsecardiogs.registration import (
    FrozenRegistrationFields,
    RegistrationDisplacementConfig,
)
from sparsecardiogs.render import CoverageAwareVolumeRenderer
from sparsecardiogs.translation_auxiliary import translation_only_auxiliary_render

CHECKPOINT_SCHEMA_VERSION = 1


def configuration_hash(config: dict[str, Any]) -> str:
    """Return a deterministic SHA-256 fingerprint of a resolved configuration."""

    serialized = yaml.safe_dump(config, sort_keys=True).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


class OptimizationStage(str, Enum):
    CANONICAL_ED = "stage1_canonical_ed"
    MOTION = "stage2_motion"
    JOINT = "stage3_joint"


@dataclass(frozen=True)
class StageSchedule:
    stage1_iterations: int = 2000
    stage2_iterations: int = 4000
    stage3_iterations: int = 8000

    def __post_init__(self) -> None:
        if min(self.stage1_iterations, self.stage2_iterations, self.stage3_iterations) < 0:
            raise ValueError("Stage iteration counts must be non-negative")
        if self.total_iterations <= 0:
            raise ValueError("At least one optimization iteration is required")

    @property
    def total_iterations(self) -> int:
        return self.stage1_iterations + self.stage2_iterations + self.stage3_iterations

    def stage_at(self, iteration: int) -> OptimizationStage:
        if not 0 <= iteration < self.total_iterations:
            raise IndexError("Iteration is outside the configured stage schedule")
        if iteration < self.stage1_iterations:
            return OptimizationStage.CANONICAL_ED
        if iteration < self.stage1_iterations + self.stage2_iterations:
            return OptimizationStage.MOTION
        return OptimizationStage.JOINT


@dataclass(frozen=True)
class LearningRates:
    gaussian_means: float = 1e-4
    intensity: float = 5e-3
    scale_rotation: float = 1e-4
    control_nodes: float = 1e-4
    motion_mlp: float = 1e-5

    def __post_init__(self) -> None:
        if min(asdict(self).values()) < 0:
            raise ValueError("Learning rates must be non-negative")


@dataclass(frozen=True)
class RegularizerConfig:
    temporal_step: float = 0.02
    spatial_sigma: float = 10.0
    graph_neighbors: int = 8
    spatial_reduction: str = "weighted_sum"
    spatial_epsilon: float = 1e-8
    weights: LossWeights = LossWeights()

    def __post_init__(self) -> None:
        if self.spatial_reduction not in {"weighted_sum", "weighted_mean"}:
            raise ValueError("spatial_reduction must be weighted_sum or weighted_mean")
        if self.spatial_epsilon <= 0:
            raise ValueError("spatial_epsilon must be positive")


@dataclass(frozen=True)
class FourierInitializationConfig:
    """Optional authenticated Stage-2 initialization for node-Fourier translation."""

    mode: str = "zero"
    artifact: str | None = None
    stage1_source_run: str | None = None
    source_checkpoint_sha256: str | None = None
    artifact_source_checkpoint_sha256: str | None = None
    artifact_hash: str | None = None
    coefficient_artifact_hash: str | None = None

    def __post_init__(self) -> None:
        allowed = {"zero", "observed_registration_minimum_norm"}
        if self.mode not in allowed:
            raise ValueError(f"Fourier initialization mode must be one of {sorted(allowed)}")
        if self.mode == "zero":
            if any(
                value is not None
                for value in (
                    self.artifact,
                    self.stage1_source_run,
                    self.source_checkpoint_sha256,
                    self.artifact_source_checkpoint_sha256,
                    self.artifact_hash,
                    self.coefficient_artifact_hash,
                )
            ):
                raise ValueError("Zero Fourier initialization cannot specify source artifacts")
        elif not self.artifact or not self.stage1_source_run:
            raise ValueError(
                "Observed-registration Fourier initialization requires artifact and "
                "stage1_source_run"
            )


@dataclass(frozen=True)
class TranslationOnlyAuxiliaryConfig:
    """Opt-in motion-only observed reconstruction branch."""

    enabled: bool = False
    weight: float = 0.5
    gradient_scope: str = "motion_only"

    def __post_init__(self) -> None:
        if self.enabled and self.weight <= 0:
            raise ValueError("Enabled translation-only auxiliary weight must be positive")
        if self.gradient_scope != "motion_only":
            raise ValueError("translation-only auxiliary gradient_scope must be motion_only")


@dataclass(frozen=True)
class CorrespondenceConfig:
    """Opt-in observed-phase LNCC supervision on the translation-only render."""

    enabled: bool = False
    mode: str = "local_normalized_cross_correlation"
    weight: float = 0.1
    window_size: tuple[int, int, int] = (9, 9, 5)
    epsilon: float = 1e-5
    gradient_scope: str = "motion_only"
    exclude_ed: bool = True
    render_source: str = "translation_only_auxiliary"

    def __post_init__(self) -> None:
        if self.mode != "local_normalized_cross_correlation":
            raise ValueError("correspondence mode must be local_normalized_cross_correlation")
        if self.enabled and self.weight <= 0:
            raise ValueError("Enabled correspondence weight must be positive")
        if self.epsilon <= 0:
            raise ValueError("Correspondence epsilon must be positive")
        if len(self.window_size) != 3 or any(
            value <= 0 or value % 2 == 0 for value in self.window_size
        ):
            raise ValueError("Correspondence window_size must contain three positive odd values")
        if self.gradient_scope != "motion_only":
            raise ValueError("correspondence gradient_scope must be motion_only")
        if not self.exclude_ed:
            raise ValueError("The controlled correspondence experiment must exclude ED")
        if self.render_source != "translation_only_auxiliary":
            raise ValueError("Correspondence render_source must be translation_only_auxiliary")

    def is_phase_eligible(
        self,
        stage: OptimizationStage,
        normalized_index: int,
        observed_indices: tuple[int, ...],
    ) -> bool:
        """Return whether this observed training sample may receive correspondence loss."""

        return (
            self.enabled
            and stage is not OptimizationStage.CANONICAL_ED
            and normalized_index in observed_indices
            and (not self.exclude_ed or normalized_index != 0)
        )


@dataclass(frozen=True)
class StepResult:
    iteration: int
    stage: OptimizationStage
    phase_index: int
    regularizer_time: float | None
    losses: LossComponents
    ordinary_reconstruction: Tensor | None = None
    auxiliary_reconstruction: Tensor | None = None
    weighted_auxiliary_reconstruction: Tensor | None = None
    correspondence: Tensor | None = None
    weighted_correspondence: Tensor | None = None
    correspondence_enabled: bool = False
    correspondence_eligible: bool = False
    feature_correspondence: Tensor | None = None
    weighted_feature_correspondence: Tensor | None = None
    feature_level_losses: dict[str, Tensor] | None = None
    feature_correspondence_enabled: bool = False
    feature_correspondence_eligible: bool = False
    registration_displacement: Tensor | None = None
    weighted_registration_displacement: Tensor | None = None
    registration_displacement_enabled: bool = False
    registration_displacement_eligible: bool = False


def configure_determinism(seed: int, deterministic: bool = True) -> None:
    """Seed local libraries and request deterministic PyTorch algorithms where feasible."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in (
        "sparsecardiogs",
        "torch",
        "numpy",
        "scipy",
        "nibabel",
        "PyYAML",
        "SimpleITK",
    ):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


class ExperimentRun:
    """Exclusive experiment directory with immutable provenance and append-only logs."""

    def __init__(self, directory: Path, subject_id: str, config_hash: str) -> None:
        self.directory = directory
        self.subject_id = subject_id
        self.config_hash = config_hash
        self.checkpoint_directory = directory / "checkpoints"
        self.log_path = directory / "training.jsonl"

    @classmethod
    def create(
        cls,
        directory: str | Path,
        *,
        config: dict[str, Any],
        subject_id: str,
        protocol: PhaseProtocol,
        seed: int,
    ) -> ExperimentRun:
        CohortRunGuard.from_config(config)
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=False)
        config_digest = configuration_hash(config)
        run = cls(path, subject_id, config_digest)
        run.checkpoint_directory.mkdir()
        with (path / "resolved_config.yaml").open("x", encoding="utf-8") as stream:
            yaml.safe_dump(config, stream, sort_keys=True)
        runtime = environment_report()
        manifest = {
            "subject_id": subject_id,
            "seed": seed,
            "protocol": asdict(protocol),
            "observed_indices": list(protocol.observed_normalized_indices),
            "held_out_indices": list(protocol.held_out_normalized_indices),
            "environment": runtime,
            "git_commit": runtime["git_commit"],
            "package_versions": _package_versions(),
            "configuration_hash": config_digest,
            "rasterizer_backend": config.get("render", {}).get("backend"),
            "scale_mode": config.get("model", {})
            .get("motion", {})
            .get("scale_mode", "unconstrained"),
            "translation_mode": config.get("model", {})
            .get("motion", {})
            .get("translation_mode", "shared_mlp"),
            "fourier_initialization": config.get("model", {})
            .get("motion", {})
            .get("fourier_initialization", {"mode": "zero"}),
            "translation_only_auxiliary": config.get("loss", {})
            .get("reconstruction", {})
            .get("translation_only_auxiliary", {"enabled": False}),
            "correspondence": config.get("loss", {}).get(
                "correspondence", {"enabled": False}
            ),
            "feature_correspondence": config.get("loss", {}).get(
                "feature_correspondence", {"enabled": False}
            ),
            "registration_displacement": config.get("loss", {}).get(
                "registration_displacement", {"enabled": False}
            ),
            "coordinate_contract": config.get("runtime", {}).get("coordinate_contract"),
            "scientific_geometry_valid": config.get("runtime", {}).get("scientific_geometry_valid"),
            "retraining_required": config.get("runtime", {}).get("retraining_required"),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        }
        with (path / "run_manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
        run.log_path.touch(exist_ok=False)
        return run

    @classmethod
    def open_for_resume(
        cls,
        directory: str | Path,
        *,
        config: dict[str, Any],
        subject_id: str,
    ) -> ExperimentRun:
        """Open an explicitly requested existing run without replacing any artifact."""

        path = Path(directory)
        manifest_path = path / "run_manifest.json"
        resolved_path = path / "resolved_config.yaml"
        if not manifest_path.is_file() or not resolved_path.is_file():
            raise FileNotFoundError(f"Existing run is incomplete and cannot resume: {path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_hash = configuration_hash(config)
        if manifest.get("subject_id") != subject_id:
            raise ValueError("Resume run subject does not match the requested subject")
        if manifest.get("configuration_hash") != expected_hash:
            raise ValueError("Resume run configuration hash does not match the resolved config")
        run = cls(path, subject_id, expected_hash)
        if not run.checkpoint_directory.is_dir() or not run.log_path.is_file():
            raise FileNotFoundError(f"Existing run artifacts are incomplete: {path}")
        return run

    def append_step(self, result: StepResult) -> None:
        loss_values = {
            "reconstruction": result.losses.reconstruction,
            "temporal": result.losses.temporal,
            "spatial": result.losses.spatial,
            "incompressibility": result.losses.incompressibility,
            "scale": result.losses.scale,
            "total": result.losses.total,
        }
        record = {
            "iteration": result.iteration,
            "stage": result.stage.value,
            "phase_index": result.phase_index,
            "regularizer_time": result.regularizer_time,
            **{name: float(value.detach().cpu()) for name, value in loss_values.items()},
        }
        if result.ordinary_reconstruction is not None:
            record["ordinary_reconstruction"] = float(
                result.ordinary_reconstruction.detach().cpu()
            )
            record["weighted_reconstruction"] = float(
                result.losses.reconstruction.detach().cpu()
            )
        if result.auxiliary_reconstruction is not None:
            record["auxiliary_reconstruction"] = float(
                result.auxiliary_reconstruction.detach().cpu()
            )
            record["weighted_auxiliary_reconstruction"] = float(
                result.weighted_auxiliary_reconstruction.detach().cpu()
            )
        if result.correspondence_enabled:
            record["correspondence_eligible"] = result.correspondence_eligible
        if result.correspondence is not None:
            record["correspondence"] = float(result.correspondence.detach().cpu())
            record["weighted_correspondence"] = float(
                result.weighted_correspondence.detach().cpu()
            )
        if result.feature_correspondence_enabled:
            record["feature_correspondence_eligible"] = (
                result.feature_correspondence_eligible
            )
        if result.feature_correspondence is not None:
            record["feature_correspondence"] = float(
                result.feature_correspondence.detach().cpu()
            )
            record["weighted_feature_correspondence"] = float(
                result.weighted_feature_correspondence.detach().cpu()
            )
            for level, value in (result.feature_level_losses or {}).items():
                record[f"feature_correspondence_{level.lower()}"] = float(
                    value.detach().cpu()
                )
        if result.registration_displacement_enabled:
            record["registration_displacement_eligible"] = (
                result.registration_displacement_eligible
            )
        if result.registration_displacement is not None:
            record["registration_displacement"] = float(
                result.registration_displacement.detach().cpu()
            )
            record["weighted_registration_displacement"] = float(
                result.weighted_registration_displacement.detach().cpu()
            )
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    def save_checkpoint(self, state: dict[str, Any], completed_iteration: int) -> Path:
        destination = self.checkpoint_directory / f"iteration_{completed_iteration:06d}.pt"
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite checkpoint: {destination}")
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.checkpoint_directory,
                prefix=f".{destination.stem}-",
                suffix=".pt",
                delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
            torch.save(state, temporary_path)
            os.replace(temporary_path, destination)
            latest_temporary = self.checkpoint_directory / ".latest.pt.tmp"
            shutil.copyfile(destination, latest_temporary)
            os.replace(latest_temporary, self.checkpoint_directory / "latest.pt")
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return destination

    def save_final_checkpoint(self, state: dict[str, Any]) -> Path:
        """Write one immutable final checkpoint and refresh the latest checkpoint alias."""

        destination = self.checkpoint_directory / "final.pt"
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite final checkpoint: {destination}")
        temporary = self.checkpoint_directory / ".final.pt.tmp"
        torch.save(state, temporary)
        os.replace(temporary, destination)
        latest_temporary = self.checkpoint_directory / ".latest.pt.tmp"
        shutil.copyfile(destination, latest_temporary)
        os.replace(latest_temporary, self.checkpoint_directory / "latest.pt")
        return destination


class PatientSpecificTrainer:
    """Optimize exactly one subject using authenticated observed images only."""

    _CANONICAL_NAMES = frozenset({"means", "intensity", "scale", "rotation"})

    def __init__(
        self,
        observed_dataset: ObservedPhaseDataset,
        deformation: PeriodicGaussianDeformation,
        renderer: CoverageAwareVolumeRenderer,
        *,
        schedule: StageSchedule | None = None,
        learning_rates: LearningRates | None = None,
        regularizers: RegularizerConfig | None = None,
        roi_mask: Tensor | None = None,
        reconstruction_l1_spatial_weight: Tensor | None = None,
        translation_only_auxiliary: TranslationOnlyAuxiliaryConfig | None = None,
        correspondence: CorrespondenceConfig | None = None,
        feature_correspondence_config: FeatureCorrespondenceConfig | None = None,
        feature_correspondence: FrozenFeatureCorrespondence | None = None,
        registration_displacement_config: RegistrationDisplacementConfig | None = None,
        registration_fields: FrozenRegistrationFields | None = None,
        fourier_initialization: FourierInitializationConfig | None = None,
        render_affine: Tensor | None = None,
        stage2_train_canonical: tuple[str, ...] = (),
        seed: int = 2026,
        deterministic: bool = True,
        run: ExperimentRun | None = None,
        synthetic_test_mode: bool = False,
    ) -> None:
        if not isinstance(observed_dataset, ObservedPhaseDataset):
            raise TypeError("PatientSpecificTrainer accepts ObservedPhaseDataset only")
        unknown = set(stage2_train_canonical) - self._CANONICAL_NAMES
        if unknown:
            raise ValueError(f"Unknown stage-2 canonical parameter groups: {sorted(unknown)}")
        if run is None and not synthetic_test_mode:
            raise ValueError(
                "A tracked ExperimentRun is required outside explicit synthetic_test_mode"
            )
        configure_determinism(seed, deterministic)
        self.observed_dataset = observed_dataset
        self.deformation = deformation
        self.renderer = renderer
        self.schedule = schedule or StageSchedule()
        self.learning_rates = learning_rates or LearningRates()
        self.regularizers = regularizers or RegularizerConfig()
        self.roi_mask = roi_mask
        self.translation_only_auxiliary = (
            translation_only_auxiliary or TranslationOnlyAuxiliaryConfig()
        )
        self.correspondence = correspondence or CorrespondenceConfig()
        self.feature_correspondence_config = (
            feature_correspondence_config or FeatureCorrespondenceConfig()
        )
        self.feature_correspondence = feature_correspondence
        self.registration_displacement_config = (
            registration_displacement_config or RegistrationDisplacementConfig()
        )
        self.registration_fields = registration_fields
        self.fourier_initialization = fourier_initialization or FourierInitializationConfig()
        self.fourier_initialization_applied = False
        self.fourier_initialization_provenance: dict[str, Any] | None = None
        if (
            self.translation_only_auxiliary.enabled
            and deformation.translation_mode != "node_fourier"
        ):
            raise ValueError(
                "Translation-only auxiliary reconstruction requires node_fourier motion"
            )
        if self.correspondence.enabled and not self.translation_only_auxiliary.enabled:
            raise ValueError(
                "Correspondence requires enabled translation-only auxiliary reconstruction"
            )
        if self.correspondence.enabled and deformation.translation_mode != "node_fourier":
            raise ValueError("Correspondence requires node_fourier motion")
        if self.feature_correspondence_config.enabled:
            if not self.translation_only_auxiliary.enabled:
                raise ValueError(
                    "Feature correspondence requires translation-only auxiliary reconstruction"
                )
            if self.correspondence.enabled:
                raise ValueError("Feature correspondence cannot be combined with LNCC")
            if deformation.translation_mode != "node_fourier":
                raise ValueError("Feature correspondence requires node_fourier motion")
            if self.feature_correspondence is None:
                raise ValueError("Enabled feature correspondence requires a loaded artifact")
        elif self.feature_correspondence is not None:
            raise ValueError("A feature encoder was supplied while feature correspondence is off")
        if self.registration_displacement_config.enabled:
            if not self.translation_only_auxiliary.enabled:
                raise ValueError("Registration displacement requires translation-only auxiliary")
            if self.correspondence.enabled or self.feature_correspondence_config.enabled:
                raise ValueError(
                    "Registration displacement cannot be combined with LNCC or features"
                )
            if deformation.translation_mode != "node_fourier":
                raise ValueError("Registration displacement requires node_fourier motion")
            if self.registration_fields is None:
                raise ValueError("Enabled registration displacement requires frozen fields")
        elif self.registration_fields is not None:
            raise ValueError("Registration fields were supplied while supervision is disabled")
        if reconstruction_l1_spatial_weight is None:
            self.reconstruction_l1_spatial_weight = None
        else:
            spatial_weight = torch.as_tensor(
                reconstruction_l1_spatial_weight,
                device=deformation.control_nodes.device,
                dtype=deformation.control_nodes.dtype,
            )
            if spatial_weight.requires_grad:
                raise ValueError("Reconstruction spatial weights must be fixed and detached")
            if not torch.isfinite(spatial_weight).all().item():
                raise ValueError("Reconstruction spatial weights must be finite")
            self.reconstruction_l1_spatial_weight = spatial_weight.detach().clone()
        if render_affine is None:
            if not synthetic_test_mode:
                raise ValueError(
                    "A processed physical affine is required outside explicit synthetic_test_mode"
                )
            self.render_affine = None
        else:
            self.render_affine = torch.as_tensor(
                render_affine,
                device=deformation.control_nodes.device,
                dtype=deformation.control_nodes.dtype,
            )
            if self.render_affine.shape != (4, 4):
                raise ValueError("render_affine must have shape [4, 4]")
            if not torch.isfinite(self.render_affine).all().item():
                raise ValueError("render_affine must contain only finite values")
            if torch.linalg.det(self.render_affine[:3, :3]).abs().item() <= 1e-10:
                raise ValueError("render_affine must have an invertible spatial transform")
        self.stage2_train_canonical = frozenset(stage2_train_canonical)
        self.seed = seed
        self.run = run
        self.next_iteration = 0
        self.stage_wall_time_seconds = {
            stage.value: 0.0 for stage in OptimizationStage
        }
        self._image_generator = torch.Generator(device="cpu").manual_seed(seed)
        self._regularizer_generator = torch.Generator(device="cpu").manual_seed(seed + 1)
        self.edges = control_node_edges(
            deformation.control_nodes.detach(), self.regularizers.graph_neighbors
        )
        self.optimizer = self._build_optimizer()

    def _build_optimizer(self) -> torch.optim.Adam:
        canonical = self.deformation.canonical
        return torch.optim.Adam(
            [
                {
                    "params": [canonical.mu],
                    "lr": self.learning_rates.gaussian_means,
                    "name": "gaussian_means",
                },
                {
                    "params": [canonical.intensity],
                    "lr": self.learning_rates.intensity,
                    "name": "intensity",
                },
                {
                    "params": [canonical.log_scale, canonical.quaternion],
                    "lr": self.learning_rates.scale_rotation,
                    "name": "scale_rotation",
                },
                {
                    "params": [self.deformation.control_nodes, self.deformation.log_radius],
                    "lr": self.learning_rates.control_nodes,
                    "name": "control_nodes",
                },
                {
                    "params": list(self.deformation.motion_parameters()),
                    "lr": self.learning_rates.motion_mlp,
                    "name": "motion_mlp",
                },
            ]
        )

    def initialize_stage2_from_authenticated_fourier(
        self,
        stage1_state: dict[str, Any],
        sine_coefficients: Tensor,
        cosine_coefficients: Tensor,
        *,
        provenance: dict[str, Any],
    ) -> dict[str, Any]:
        """Continue from exact Stage 1, apply coefficients once, and create fresh Adam state."""

        if self.fourier_initialization.mode != "observed_registration_minimum_norm":
            raise RuntimeError("Authenticated Fourier initialization is not enabled")
        if self.fourier_initialization_applied or self.next_iteration != 0:
            raise RuntimeError("Fourier initialization may be applied exactly once")
        if int(stage1_state.get("next_iteration", -1)) != self.schedule.stage1_iterations:
            raise ValueError("Source checkpoint is not the exact end-Stage-1 transition")
        if stage1_state.get("stage") != OptimizationStage.CANONICAL_ED.value:
            raise ValueError("Source checkpoint was not saved at the end of Stage 1")
        if stage1_state.get("protocol") != asdict(self.observed_dataset.protocol):
            raise ValueError("Source Stage-1 checkpoint phase protocol mismatch")
        source_deformation = stage1_state["deformation"]
        source_sine = source_deformation.get("fourier_sine_coefficients")
        source_cosine = source_deformation.get("fourier_cosine_coefficients")
        if source_sine is None or source_cosine is None:
            raise ValueError("Source Stage-1 checkpoint lacks node-Fourier parameters")
        if torch.count_nonzero(source_sine).item() or torch.count_nonzero(source_cosine).item():
            raise ValueError("Source Stage-1 Fourier coefficients must be exactly zero")
        sine = self.deformation.fourier_sine_coefficients
        cosine = self.deformation.fourier_cosine_coefficients
        if sine is None or cosine is None:
            raise ValueError("Training model is not using node-Fourier translation")
        if sine_coefficients.shape != sine.shape or cosine_coefficients.shape != cosine.shape:
            raise ValueError("Fourier initialization tensor shape mismatch")
        self.deformation.load_state_dict(source_deformation)
        saved_edges = stage1_state.get("regularizer_edges")
        if saved_edges is None:
            raise ValueError("Source Stage-1 checkpoint lacks the authenticated graph")
        saved_edges = saved_edges.to(self.deformation.control_nodes.device)
        expected_edges = control_node_edges(
            self.deformation.control_nodes.detach(), self.regularizers.graph_neighbors
        )
        if not torch.equal(saved_edges, expected_edges):
            raise ValueError("Source Stage-1 graph does not match its control-node geometry")
        self.edges = saved_edges
        before = {
            name: value.detach().clone()
            for name, value in self.deformation.state_dict().items()
            if name not in {"fourier_sine_coefficients", "fourier_cosine_coefficients"}
        }
        with torch.no_grad():
            sine.copy_(sine_coefficients.to(device=sine.device, dtype=sine.dtype))
            cosine.copy_(cosine_coefficients.to(device=cosine.device, dtype=cosine.dtype))
        for name, expected in before.items():
            if not torch.equal(self.deformation.state_dict()[name], expected):
                raise RuntimeError(f"Fourier initialization modified non-Fourier state: {name}")
        if not torch.equal(sine.detach().cpu(), sine_coefficients.detach().cpu().to(sine.dtype)):
            raise RuntimeError("Sine coefficients were not copied exactly")
        if not torch.equal(
            cosine.detach().cpu(), cosine_coefficients.detach().cpu().to(cosine.dtype)
        ):
            raise RuntimeError("Cosine coefficients were not copied exactly")
        self.next_iteration = self.schedule.stage1_iterations
        self.optimizer = self._build_optimizer()
        if self.optimizer.state:
            raise RuntimeError("Fresh Stage-2 optimizer unexpectedly contains state")
        self.fourier_initialization_applied = True
        self.fourier_initialization_provenance = dict(provenance)
        return {
            "applied": True,
            "applied_at_next_iteration": self.next_iteration,
            "pre_initialization_fourier_l2": 0.0,
            "post_initialization_fourier_l2": float(
                torch.sqrt(
                    sine.detach().double().square().sum()
                    + cosine.detach().double().square().sum()
                )
                .cpu()
            ),
            "non_fourier_state_unchanged": True,
            "optimizer_class": type(self.optimizer).__name__,
            "optimizer_parameter_groups": [
                {"name": group["name"], "learning_rate": group["lr"]}
                for group in self.optimizer.param_groups
            ],
            "source_optimizer_state_loaded": False,
            "optimizer_state_entry_count": len(self.optimizer.state),
        }

    def _set_stage_trainability(self, stage: OptimizationStage) -> None:
        canonical = self.deformation.canonical
        groups = {
            "means": (canonical.mu,),
            "intensity": (canonical.intensity,),
            "scale": (canonical.log_scale,),
            "rotation": (canonical.quaternion,),
        }
        for parameters in groups.values():
            for parameter in parameters:
                parameter.requires_grad_(False)
        for parameter in (
            self.deformation.control_nodes,
            self.deformation.log_radius,
            *self.deformation.motion_parameters(),
        ):
            parameter.requires_grad_(False)

        if stage is OptimizationStage.CANONICAL_ED:
            selected = self._CANONICAL_NAMES
        elif stage is OptimizationStage.MOTION:
            selected = self.stage2_train_canonical
            self.deformation.control_nodes.requires_grad_(True)
            self.deformation.log_radius.requires_grad_(True)
            for parameter in self.deformation.motion_parameters():
                parameter.requires_grad_(True)
        else:
            selected = self._CANONICAL_NAMES
            self.deformation.control_nodes.requires_grad_(True)
            self.deformation.log_radius.requires_grad_(True)
            for parameter in self.deformation.motion_parameters():
                parameter.requires_grad_(True)
        for name in selected:
            for parameter in groups[name]:
                parameter.requires_grad_(True)

    def _sample_target(self, stage: OptimizationStage):
        if stage is OptimizationStage.CANONICAL_ED:
            return self.observed_dataset[0]
        position = int(
            torch.randint(len(self.observed_dataset), (1,), generator=self._image_generator).item()
        )
        return self.observed_dataset.at_position(position)

    def train_step(self, iteration: int) -> StepResult:
        stage = self.schedule.stage_at(iteration)
        self._set_stage_trainability(stage)
        sample = self._sample_target(stage)
        device = self.deformation.control_nodes.device
        dtype = self.deformation.control_nodes.dtype
        time = torch.tensor(
            sample.normalized_index / self.observed_dataset.protocol.total_frames,
            device=device,
            dtype=dtype,
        )
        dynamic = self.deformation(time)
        rendered = self.renderer(
            dynamic.mu,
            dynamic.scale,
            dynamic.quaternion,
            dynamic.intensity,
            affine=self.render_affine,
        ).volume
        reconstruction_metrics = reconstruction_loss(
            rendered,
            sample,
            self.observed_dataset,
            roi_mask=self.roi_mask,
            l1_spatial_weight=self.reconstruction_l1_spatial_weight,
        )
        reconstruction = reconstruction_metrics.total
        zero = reconstruction.new_zeros(())
        auxiliary_reconstruction: Tensor | None = None
        weighted_auxiliary_reconstruction: Tensor | None = None
        correspondence: Tensor | None = None
        weighted_correspondence: Tensor | None = None
        feature_correspondence: Tensor | None = None
        weighted_feature_correspondence: Tensor | None = None
        feature_level_losses: dict[str, Tensor] | None = None
        registration_displacement: Tensor | None = None
        weighted_registration_displacement: Tensor | None = None
        correspondence_eligible = self.correspondence.is_phase_eligible(
            stage,
            sample.normalized_index,
            self.observed_dataset.normalized_indices,
        )
        feature_correspondence_eligible = (
            self.feature_correspondence_config.is_phase_eligible(
                stage.value,
                sample.normalized_index,
                self.observed_dataset.normalized_indices,
            )
        )
        registration_displacement_eligible = (
            self.registration_displacement_config.is_phase_eligible(
                stage.value,
                sample.normalized_index,
                self.observed_dataset.normalized_indices,
            )
        )
        if (
            self.translation_only_auxiliary.enabled
            and stage is not OptimizationStage.CANONICAL_ED
        ):
            auxiliary_prediction = translation_only_auxiliary_render(
                self.deformation,
                self.renderer,
                time,
                render_affine=self.render_affine,
            )
            auxiliary_reconstruction = reconstruction_loss(
                auxiliary_prediction,
                sample,
                self.observed_dataset,
                roi_mask=self.roi_mask,
            ).total
            weighted_auxiliary_reconstruction = (
                self.translation_only_auxiliary.weight * auxiliary_reconstruction
            )
            if correspondence_eligible:
                correspondence = local_normalized_cross_correlation_loss(
                    auxiliary_prediction,
                    sample,
                    self.observed_dataset,
                    roi_mask=self.roi_mask,
                    window_size=self.correspondence.window_size,
                    epsilon=self.correspondence.epsilon,
                ).total
                weighted_correspondence = self.correspondence.weight * correspondence
            if feature_correspondence_eligible:
                if self.feature_correspondence is None:
                    raise RuntimeError("Feature correspondence artifact unexpectedly unavailable")
                feature_metrics = self.feature_correspondence.loss(
                    auxiliary_prediction,
                    sample,
                    self.observed_dataset,
                    roi_mask=self.roi_mask,
                )
                feature_correspondence = feature_metrics.total
                feature_level_losses = feature_metrics.level_losses
                weighted_feature_correspondence = (
                    self.feature_correspondence_config.weight * feature_correspondence
                )
        if registration_displacement_eligible:
            if self.registration_fields is None:
                raise RuntimeError("Registration fields unexpectedly unavailable")
            predicted_node_displacement = self.deformation.node_fourier_translation(time)
            target_node_displacement = self.registration_fields.target_for_nodes(
                sample.normalized_index, self.deformation.control_nodes
            )
            registration_displacement = registration_displacement_loss(
                predicted_node_displacement,
                target_node_displacement,
                beta_mm=self.registration_displacement_config.beta_mm,
            )
            weighted_registration_displacement = (
                self.registration_displacement_config.weight * registration_displacement
            )
        regularizer_time: float | None = None
        if stage is OptimizationStage.JOINT:
            continuous_time = torch.rand((), generator=self._regularizer_generator).to(
                device=device, dtype=dtype
            )
            regularizer_time = float(continuous_time.detach().cpu())
            temporal = temporal_acceleration_loss(
                self.deformation.node_delta,
                continuous_time,
                self.regularizers.temporal_step,
            )
            node_motion = self.deformation.node_delta(continuous_time)[..., :3]
            spatial = spatial_motion_smoothness_loss(
                self.deformation.control_nodes,
                node_motion,
                self.edges,
                self.regularizers.spatial_sigma,
                reduction=self.regularizers.spatial_reduction,
                epsilon=self.regularizers.spatial_epsilon,
            )
            regularized = self.deformation(continuous_time)
            delta_log_scale = regularized.log_scale - self.deformation.canonical.log_scale
            incompressibility = myocardial_incompressibility_loss(
                delta_log_scale, self.deformation.canonical.semantic_label
            )
            scale = scale_regularization_loss(delta_log_scale)
        else:
            temporal = spatial = incompressibility = scale = zero
        losses = total_objective(
            reconstruction,
            temporal,
            spatial,
            incompressibility,
            scale,
            self.regularizers.weights,
        )
        if weighted_auxiliary_reconstruction is not None:
            losses = replace(
                losses,
                total=losses.total + weighted_auxiliary_reconstruction,
            )
        if weighted_correspondence is not None:
            losses = replace(losses, total=losses.total + weighted_correspondence)
        if weighted_feature_correspondence is not None:
            losses = replace(
                losses, total=losses.total + weighted_feature_correspondence
            )
        if weighted_registration_displacement is not None:
            losses = replace(
                losses, total=losses.total + weighted_registration_displacement
            )
        self.optimizer.zero_grad(set_to_none=True)
        losses.total.backward()
        self.optimizer.step()
        result = StepResult(
            iteration=iteration,
            stage=stage,
            phase_index=sample.normalized_index,
            regularizer_time=regularizer_time,
            losses=losses,
            ordinary_reconstruction=(
                reconstruction_metrics.ordinary_total
                if self.reconstruction_l1_spatial_weight is not None
                else None
            ),
            auxiliary_reconstruction=auxiliary_reconstruction,
            weighted_auxiliary_reconstruction=weighted_auxiliary_reconstruction,
            correspondence=correspondence,
            weighted_correspondence=weighted_correspondence,
            correspondence_enabled=self.correspondence.enabled,
            correspondence_eligible=correspondence_eligible,
            feature_correspondence=feature_correspondence,
            weighted_feature_correspondence=weighted_feature_correspondence,
            feature_level_losses=feature_level_losses,
            feature_correspondence_enabled=self.feature_correspondence_config.enabled,
            feature_correspondence_eligible=feature_correspondence_eligible,
            registration_displacement=registration_displacement,
            weighted_registration_displacement=weighted_registration_displacement,
            registration_displacement_enabled=self.registration_displacement_config.enabled,
            registration_displacement_eligible=registration_displacement_eligible,
        )
        if self.run is not None:
            self.run.append_step(result)
        self.next_iteration = iteration + 1
        return result

    def checkpoint_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "configuration_hash": self.run.config_hash if self.run is not None else None,
            "deformation": self.deformation.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "next_iteration": self.next_iteration,
            "stage_wall_time_seconds": self.stage_wall_time_seconds,
            "image_generator": self._image_generator.get_state(),
            "regularizer_generator": self._regularizer_generator.get_state(),
            "torch_rng": torch.get_rng_state(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
            "protocol": asdict(self.observed_dataset.protocol),
            "seed": self.seed,
            "subject_id": self.run.subject_id if self.run is not None else None,
            "stage": (
                self.schedule.stage_at(self.next_iteration - 1).value
                if self.next_iteration > 0
                else None
            ),
            "scale_mode": self.deformation.scale_mode,
            "translation_mode": self.deformation.translation_mode,
            "regularizer_edges": self.edges.detach().cpu(),
            "translation_only_auxiliary": asdict(self.translation_only_auxiliary),
            "correspondence": asdict(self.correspondence),
            "feature_correspondence": asdict(self.feature_correspondence_config),
            "feature_artifact_hash": (
                None
                if self.feature_correspondence is None
                else self.feature_correspondence.artifact_manifest["artifact_hash"]
            ),
            "registration_displacement": asdict(self.registration_displacement_config),
            "registration_manifest_hash": (
                None if self.registration_fields is None else self.registration_fields.manifest_hash
            ),
            "fourier_initialization": {
                **asdict(self.fourier_initialization),
                "applied": self.fourier_initialization_applied,
                "provenance": self.fourier_initialization_provenance,
            },
        }
        if torch.cuda.is_available():
            state["cuda_rng"] = torch.cuda.get_rng_state_all()
        return state

    def save_checkpoint(self, completed_iteration: int) -> Path:
        if self.run is None:
            raise RuntimeError("Cannot save a checkpoint without an ExperimentRun")
        return self.run.save_checkpoint(self.checkpoint_state(), completed_iteration)

    def resume(self, checkpoint: str | Path) -> int:
        state = torch.load(
            checkpoint,
            map_location=self.deformation.control_nodes.device,
            weights_only=False,
        )
        if state["protocol"] != asdict(self.observed_dataset.protocol):
            raise ValueError("Checkpoint sparse protocol does not match this training dataset")
        if state.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError("Checkpoint schema version is unsupported")
        if state.get("scale_mode", "unconstrained") != self.deformation.scale_mode:
            raise ValueError("Checkpoint scale_mode does not match this trainer")
        if state.get("translation_mode", "shared_mlp") != self.deformation.translation_mode:
            raise ValueError("Checkpoint translation_mode does not match this trainer")
        checkpoint_auxiliary = state.get(
            "translation_only_auxiliary", asdict(TranslationOnlyAuxiliaryConfig())
        )
        if checkpoint_auxiliary != asdict(self.translation_only_auxiliary):
            raise ValueError(
                "Checkpoint translation-only auxiliary configuration does not match this trainer"
            )
        checkpoint_correspondence = state.get(
            "correspondence", asdict(CorrespondenceConfig())
        )
        if checkpoint_correspondence != asdict(self.correspondence):
            raise ValueError("Checkpoint correspondence configuration does not match this trainer")
        checkpoint_feature = state.get(
            "feature_correspondence", asdict(FeatureCorrespondenceConfig())
        )
        if checkpoint_feature != asdict(self.feature_correspondence_config):
            raise ValueError("Checkpoint feature correspondence does not match this trainer")
        expected_feature_hash = (
            None
            if self.feature_correspondence is None
            else self.feature_correspondence.artifact_manifest["artifact_hash"]
        )
        if state.get("feature_artifact_hash") != expected_feature_hash:
            raise ValueError("Checkpoint feature encoder artifact hash does not match")
        checkpoint_registration = state.get(
            "registration_displacement", asdict(RegistrationDisplacementConfig())
        )
        if checkpoint_registration != asdict(self.registration_displacement_config):
            raise ValueError("Checkpoint registration displacement configuration does not match")
        expected_registration_hash = (
            None if self.registration_fields is None else self.registration_fields.manifest_hash
        )
        if state.get("registration_manifest_hash") != expected_registration_hash:
            raise ValueError("Checkpoint registration artifact hash does not match")
        checkpoint_initialization = state.get(
            "fourier_initialization",
            {**asdict(FourierInitializationConfig()), "applied": False, "provenance": None},
        )
        expected_initialization = asdict(self.fourier_initialization)
        if {
            key: checkpoint_initialization.get(key) for key in expected_initialization
        } != expected_initialization:
            raise ValueError("Checkpoint Fourier initialization configuration does not match")
        if self.fourier_initialization.mode != "zero" and not checkpoint_initialization.get(
            "applied", False
        ):
            raise ValueError("Initialized run checkpoint predates its required initialization")
        if self.run is not None and state.get("configuration_hash") != self.run.config_hash:
            raise ValueError("Checkpoint configuration hash does not match this run")
        if (
            self.run is not None
            and state.get("subject_id") is not None
            and state["subject_id"] != self.run.subject_id
        ):
            raise ValueError("Checkpoint subject does not match this experiment run")
        self.deformation.load_state_dict(state["deformation"])
        self.optimizer.load_state_dict(state["optimizer"])
        self._image_generator.set_state(state["image_generator"])
        self._regularizer_generator.set_state(state["regularizer_generator"])
        torch.set_rng_state(state["torch_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        if torch.cuda.is_available() and "cuda_rng" in state:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        self.next_iteration = int(state["next_iteration"])
        saved_stage_times = state.get("stage_wall_time_seconds", {})
        self.stage_wall_time_seconds = {
            stage.value: float(saved_stage_times.get(stage.value, 0.0))
            for stage in OptimizationStage
        }
        self.fourier_initialization_applied = bool(
            checkpoint_initialization.get("applied", False)
        )
        self.fourier_initialization_provenance = checkpoint_initialization.get("provenance")
        return self.next_iteration

    def fit(
        self,
        *,
        stop_iteration: int | None = None,
        checkpoint_interval: int | None = None,
    ) -> list[StepResult]:
        stop = self.schedule.total_iterations if stop_iteration is None else stop_iteration
        if not self.next_iteration <= stop <= self.schedule.total_iterations:
            raise ValueError("stop_iteration is outside the remaining schedule")
        if checkpoint_interval is not None and checkpoint_interval <= 0:
            raise ValueError("checkpoint_interval must be positive")
        results = []
        last_saved: int | None = None
        for iteration in range(self.next_iteration, stop):
            stage = self.schedule.stage_at(iteration)
            started = time.perf_counter()
            results.append(self.train_step(iteration))
            self.stage_wall_time_seconds[stage.value] += time.perf_counter() - started
            if (
                self.run is not None
                and checkpoint_interval is not None
                and (iteration + 1) % checkpoint_interval == 0
            ):
                self.save_checkpoint(iteration)
                last_saved = iteration
        if self.run is not None and stop > 0 and last_saved != stop - 1:
            self.save_checkpoint(stop - 1)
        return results
