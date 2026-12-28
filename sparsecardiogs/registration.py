"""Observed-only classical registration artifacts and physical displacement sampling.

Registration fields are frozen pseudo-correspondences, never ground-truth motion.  SimpleITK is
imported lazily so ordinary SparseCardioGS imports and CPU tests do not require it.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn.functional as functional
import yaml
from numpy.typing import NDArray
from torch import Tensor

from sparsecardiogs.data.acdc import ACDCSubject
from sparsecardiogs.data.phases import ObservedPhaseDataset
from sparsecardiogs.environment import environment_report

COORDINATE_CONTRACT = "processed_affine_physical_mm_v1"
VECTOR_SEMANTICS = "end_diastolic_point_to_target_phase_physical_displacement"
FIELD_AXIS_ORDER = "x_y_z_vector_xyz"
REGISTRATION_ARTIFACT_SCHEMA_VERSION = 1


class _PointTransform(Protocol):
    def TransformPoint(self, point: tuple[float, float, float]) -> tuple[float, float, float]: ...


@dataclass(frozen=True)
class RegistrationDisplacementConfig:
    """Disabled-by-default direct node-Fourier pseudo-displacement supervision."""

    enabled: bool = False
    mode: str = "observed_registration_smooth_l1"
    weight: float = 0.01
    beta_mm: float = 1.0
    artifact: str | None = None
    gradient_scope: str = "motion_only"
    exclude_ed: bool = True
    target_space: str = "physical_mm"
    target_parameterization: str = "control_nodes"
    detach_sampling_coordinates: bool = True

    def __post_init__(self) -> None:
        if self.mode != "observed_registration_smooth_l1":
            raise ValueError(
                "Registration displacement mode must be observed_registration_smooth_l1"
            )
        if self.enabled and self.weight != 0.01:
            raise ValueError("Controlled registration displacement weight must be exactly 0.01")
        if self.beta_mm != 1.0:
            raise ValueError("Registration displacement Smooth L1 beta must be exactly 1.0 mm")
        if self.enabled and not self.artifact:
            raise ValueError("Enabled registration displacement requires an artifact path")
        if self.gradient_scope != "motion_only":
            raise ValueError("Registration displacement gradient_scope must be motion_only")
        if not self.exclude_ed or not self.detach_sampling_coordinates:
            raise ValueError(
                "Registration supervision must exclude ED and detach target coordinates"
            )
        if self.target_space != "physical_mm" or self.target_parameterization != "control_nodes":
            raise ValueError(
                "Registration targets must directly supervise control nodes in physical mm"
            )

    def is_phase_eligible(
        self, stage: str, normalized_index: int, observed_indices: tuple[int, ...]
    ) -> bool:
        return (
            self.enabled
            and stage != "stage1_canonical_ed"
            and normalized_index in observed_indices
            and normalized_index != 0
        )


@dataclass(frozen=True)
class ObservedBSplineRegistrationConfig:
    source_phase: int = 0
    target_phases: tuple[int, ...] = (5, 10, 15, 20, 25)
    method: str = "simpleitk_cubic_bspline"
    metric: str = "correlation"
    bspline_order: int = 3
    control_point_spacing_mm: float = 20.0
    shrink_factors: tuple[int, ...] = (4, 2, 1)
    smoothing_sigmas_mm: tuple[float, ...] = (2.0, 1.0, 0.0)
    optimizer: str = "LBFGSB"
    maximum_iterations: int = 100
    interpolation: str = "linear"
    coordinate_contract: str = COORDINATE_CONTRACT
    metric_mask: str = "ed_cardiac_foreground"
    output_units: str = "physical_mm"
    deterministic_threads: int = 1

    def __post_init__(self) -> None:
        if self.source_phase != 0:
            raise ValueError("Observed registration source_phase must be normalized ED phase 0")
        if (
            len(self.target_phases) not in {2, 3, 5}
            or tuple(sorted(set(self.target_phases))) != self.target_phases
            or any(phase <= 0 for phase in self.target_phases)
        ):
            raise ValueError(
                "Observed registration requires 2, 3, or 5 distinct ordered non-ED phases"
            )
        if self.method != "simpleitk_cubic_bspline" or self.bspline_order != 3:
            raise ValueError("Registration must use a cubic SimpleITK B-spline transform")
        if self.metric != "correlation" or self.interpolation != "linear":
            raise ValueError("Registration requires correlation and linear interpolation")
        if self.control_point_spacing_mm != 20.0:
            raise ValueError("Registration control-point spacing must be 20 mm")
        if self.shrink_factors != (4, 2, 1):
            raise ValueError("Registration shrink factors must be [4,2,1]")
        if self.smoothing_sigmas_mm != (2.0, 1.0, 0.0):
            raise ValueError("Registration smoothing sigmas must be [2,1,0] mm")
        if self.optimizer != "LBFGSB" or self.maximum_iterations != 100:
            raise ValueError("Registration requires LBFGSB with 100 maximum iterations")
        if self.coordinate_contract != COORDINATE_CONTRACT or self.output_units != "physical_mm":
            raise ValueError("Registration fields must use the processed physical-mm contract")
        if self.metric_mask != "ed_cardiac_foreground":
            raise ValueError("Registration metric mask must be the allowed ED cardiac foreground")
        if self.deterministic_threads != 1:
            raise ValueError("Deterministic registration uses one SimpleITK thread")


def registration_config_from_mapping(config: dict[str, Any]) -> ObservedBSplineRegistrationConfig:
    settings = config.get("registration")
    if not isinstance(settings, dict):
        raise ValueError("Registration configuration requires a registration mapping")
    return ObservedBSplineRegistrationConfig(
        source_phase=int(settings["source_phase"]),
        target_phases=tuple(int(value) for value in settings["target_phases"]),
        method=str(settings["method"]),
        metric=str(settings["metric"]),
        bspline_order=int(settings["bspline_order"]),
        control_point_spacing_mm=float(settings["control_point_spacing_mm"]),
        shrink_factors=tuple(int(value) for value in settings["shrink_factors"]),
        smoothing_sigmas_mm=tuple(float(value) for value in settings["smoothing_sigmas_mm"]),
        optimizer=str(settings["optimizer"]),
        maximum_iterations=int(settings["maximum_iterations"]),
        interpolation=str(settings["interpolation"]),
        coordinate_contract=str(settings["coordinate_contract"]),
        metric_mask=str(settings["metric_mask"]),
        output_units=str(settings["output_units"]),
        deterministic_threads=int(settings.get("deterministic_threads", 1)),
    )


def bspline_mesh_dimensions(
    shape_xyz: tuple[int, int, int],
    spacing_xyz_mm: tuple[float, float, float],
    approximate_spacing_mm: float = 20.0,
) -> tuple[int, int, int]:
    """Resolve mesh intervals from ``(size-1)*spacing`` without isotropic assumptions."""

    if len(shape_xyz) != 3 or len(spacing_xyz_mm) != 3:
        raise ValueError("B-spline mesh calculation requires three spatial dimensions")
    if approximate_spacing_mm <= 0 or any(value <= 0 for value in spacing_xyz_mm):
        raise ValueError("Physical spacings must be positive")
    extent = tuple(
        (size - 1) * spacing
        for size, spacing in zip(shape_xyz, spacing_xyz_mm, strict=True)
    )
    # One interval is the legal minimum for a cubic transform domain.
    return tuple(max(1, int(math.ceil(value / approximate_spacing_mm))) for value in extent)


def physical_points_from_affine(
    shape_xyz: tuple[int, int, int], affine: NDArray[np.floating]
) -> NDArray[np.float64]:
    indices = np.stack(
        np.meshgrid(*(np.arange(size, dtype=np.float64) for size in shape_xyz), indexing="ij"),
        axis=-1,
    )
    matrix = np.asarray(affine, dtype=np.float64)
    return np.einsum("...i,ji->...j", indices, matrix[:3, :3]) + matrix[:3, 3]


def forward_displacement_from_transform(
    transform: _PointTransform,
    shape_xyz: tuple[int, int, int],
    affine: NDArray[np.floating],
) -> NDArray[np.float32]:
    """Evaluate ``T(x)-x`` for a fixed-domain-to-moving-domain physical transform."""

    points = physical_points_from_affine(shape_xyz, affine)
    flat = points.reshape(-1, 3)
    transformed = np.asarray(
        [transform.TransformPoint(tuple(float(value) for value in point)) for point in flat],
        dtype=np.float64,
    )
    return (transformed - flat).reshape(*shape_xyz, 3).astype(np.float32)


def _affine_tensor(affine: Tensor | NDArray[np.floating], *, like: Tensor) -> Tensor:
    matrix = torch.as_tensor(affine, device=like.device, dtype=like.dtype)
    if matrix.shape != (4, 4):
        raise ValueError("processed affine must have shape [4,4]")
    if not torch.isfinite(matrix).all().item() or torch.linalg.det(matrix[:3, :3]).abs() <= 1e-10:
        raise ValueError("processed affine must be finite and invertible")
    return matrix


def sample_physical_displacement(
    displacement_mm: Tensor,
    processed_affine: Tensor | NDArray[np.floating],
    physical_points_xyz_mm: Tensor,
) -> Tensor:
    """Trilinearly sample an ``[X,Y,Z,3]`` field at arbitrary physical xyz points."""

    field = torch.as_tensor(displacement_mm)
    points = torch.as_tensor(
        physical_points_xyz_mm, device=field.device, dtype=field.dtype
    )
    if field.ndim != 4 or field.shape[-1] != 3:
        raise ValueError("displacement field must have shape [X,Y,Z,3]")
    if points.shape[-1] != 3:
        raise ValueError("physical sample points must end in xyz")
    matrix = _affine_tensor(processed_affine, like=field)
    inverse = torch.linalg.inv(matrix)
    voxel = points @ inverse[:3, :3].T + inverse[:3, 3]
    sizes = torch.as_tensor(field.shape[:3], device=field.device, dtype=field.dtype)
    denominator = (sizes - 1).clamp_min(1)
    normalized = torch.where(sizes > 1, 2 * voxel / denominator - 1, torch.zeros_like(voxel))
    grid = normalized.reshape(1, 1, 1, -1, 3)
    # grid_sample consumes [N,C,Z,Y,X] and grid vector order [x,y,z].
    values = functional.grid_sample(
        field.permute(3, 2, 1, 0).unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return values.reshape(3, -1).T.reshape(*points.shape[:-1], 3)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_npz_deterministic(path: Path, **arrays: Any) -> None:
    """Write a compressed NPZ with canonical order and timestamps for stable artifact hashes."""

    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(arrays):
            stream = io.BytesIO()
            np.lib.format.write_array(stream, np.asanyarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, stream.getvalue())


def _stable_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _configuration_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(yaml.safe_dump(config, sort_keys=True).encode("utf-8")).hexdigest()


def _observed_data_hash(observed: ObservedPhaseDataset) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(observed.normalized_indices, dtype=np.int64).tobytes())
    for sample in observed:
        frame = np.ascontiguousarray(sample.frame, dtype=np.float32)
        digest.update(np.asarray(frame.shape, dtype=np.int64).tobytes())
        digest.update(frame.tobytes())
    return digest.hexdigest()


def _preprocessing_fingerprint(
    config: dict[str, Any], affine: NDArray[np.floating], shape: tuple[int, ...]
) -> str:
    return _stable_hash(
        {
            "preprocessing": config["preprocessing"],
            "processed_affine": np.asarray(affine, dtype=np.float64).tolist(),
            "processed_shape": list(shape),
        }
    )


def affine_fingerprint(affine: NDArray[np.floating]) -> str:
    return hashlib.sha256(np.asarray(affine, dtype=np.float64).tobytes()).hexdigest()


def _similarity(
    fixed: NDArray[np.floating],
    moving: NDArray[np.floating],
    mask: NDArray[np.bool_],
) -> float:
    fixed_values = np.asarray(fixed, dtype=np.float64)[mask]
    moving_values = np.asarray(moving, dtype=np.float64)[mask]
    if fixed_values.size == 0:
        raise ValueError("Registration metric mask is empty")
    fixed_values -= fixed_values.mean()
    moving_values -= moving_values.mean()
    denominator = np.linalg.norm(fixed_values) * np.linalg.norm(moving_values)
    return float(np.dot(fixed_values, moving_values) / denominator) if denominator > 0 else 0.0


def displacement_statistics(field: NDArray[np.floating]) -> dict[str, Any]:
    values = np.asarray(field, dtype=np.float64).reshape(-1, 3)
    magnitude = np.linalg.norm(values, axis=1)
    centered = values - values.mean(axis=0, keepdims=True)
    return {
        "mean_displacement_mm": float(magnitude.mean()),
        "median_displacement_mm": float(np.median(magnitude)),
        "p95_displacement_mm": float(np.percentile(magnitude, 95)),
        "maximum_displacement_mm": float(magnitude.max()),
        "component_standard_deviation_mm": values.std(axis=0).tolist(),
        "mean_centered_displacement_rms_mm": float(np.sqrt(np.mean(np.sum(centered**2, axis=1)))),
    }


def jacobian_determinant_statistics(
    field: NDArray[np.floating], affine: NDArray[np.floating]
) -> dict[str, float]:
    """Compute det(I + du/dx) under the complete physical affine."""

    values = np.asarray(field, dtype=np.float64)
    gradients_index = np.empty((*values.shape[:3], 3, 3), dtype=np.float64)
    for component in range(3):
        component_gradients = np.gradient(values[..., component], edge_order=1)
        for axis, gradient in enumerate(component_gradients):
            gradients_index[..., component, axis] = gradient
    inverse_spatial = np.linalg.inv(np.asarray(affine, dtype=np.float64)[:3, :3])
    gradient_physical = np.einsum("...ci,ip->...cp", gradients_index, inverse_spatial)
    jacobian = gradient_physical + np.eye(3, dtype=np.float64)
    determinant = np.linalg.det(jacobian)
    return {
        "mean_determinant": float(determinant.mean()),
        "minimum_determinant": float(determinant.min()),
        "maximum_determinant": float(determinant.max()),
        "fraction_determinant_nonpositive": float(np.mean(determinant <= 0)),
    }


def boundary_outside_fraction(
    field: NDArray[np.floating], affine: NDArray[np.floating]
) -> float:
    points = physical_points_from_affine(tuple(field.shape[:3]), affine)
    transformed = points + np.asarray(field, dtype=np.float64)
    inverse = np.linalg.inv(np.asarray(affine, dtype=np.float64))
    voxel = np.einsum("...i,ji->...j", transformed, inverse[:3, :3]) + inverse[:3, 3]
    shape = np.asarray(field.shape[:3], dtype=np.float64)
    inside = np.all((voxel >= 0) & (voxel <= shape - 1), axis=-1)
    return float(np.mean(~inside))


def _simpleitk() -> Any:
    try:
        import SimpleITK as sitk
    except ImportError as error:
        raise RuntimeError(
            "Observed B-spline registration requires SimpleITK; install requirements/hpc.txt"
        ) from error
    return sitk


def _sitk_image(array_xyz: NDArray[np.floating], affine: NDArray[np.floating], sitk: Any) -> Any:
    matrix = np.asarray(affine, dtype=np.float64)
    spacing = np.linalg.norm(matrix[:3, :3], axis=0)
    direction = matrix[:3, :3] / spacing
    image = sitk.GetImageFromArray(np.transpose(np.asarray(array_xyz), (2, 1, 0)))
    image.SetSpacing(tuple(float(value) for value in spacing))
    image.SetOrigin(tuple(float(value) for value in matrix[:3, 3]))
    image.SetDirection(tuple(float(value) for value in direction.reshape(-1)))
    return image


def _run_one_registration(
    fixed_array: NDArray[np.float32],
    moving_array: NDArray[np.float32],
    roi: NDArray[np.bool_],
    affine: NDArray[np.float64],
    config: ObservedBSplineRegistrationConfig,
) -> tuple[Any, NDArray[np.float32], NDArray[np.float32], dict[str, Any]]:
    sitk = _simpleitk()
    fixed = _sitk_image(fixed_array, affine, sitk)
    moving = _sitk_image(moving_array, affine, sitk)
    fixed_mask = _sitk_image(roi.astype(np.uint8), affine, sitk)
    spacing = tuple(float(value) for value in fixed.GetSpacing())
    mesh = bspline_mesh_dimensions(
        tuple(fixed_array.shape), spacing, config.control_point_spacing_mm
    )
    initial = sitk.BSplineTransformInitializer(fixed, mesh, order=config.bspline_order)
    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsCorrelation()
    registration.SetMetricFixedMask(fixed_mask)
    registration.SetInterpolator(sitk.sitkLinear)
    registration.SetShrinkFactorsPerLevel(list(config.shrink_factors))
    registration.SetSmoothingSigmasPerLevel(list(config.smoothing_sigmas_mm))
    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    registration.SetOptimizerAsLBFGSB(numberOfIterations=config.maximum_iterations)
    registration.SetInitialTransform(initial, inPlace=False)
    previous_threads = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(config.deterministic_threads)
    try:
        transform = registration.Execute(fixed, moving)
    finally:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(previous_threads)
    displacement_filter = sitk.TransformToDisplacementFieldFilter()
    displacement_filter.SetReferenceImage(fixed)
    displacement_image = displacement_filter.Execute(transform)
    displacement = np.transpose(sitk.GetArrayFromImage(displacement_image), (2, 1, 0, 3)).astype(
        np.float32
    )
    warped_image = sitk.Resample(
        moving, fixed, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32
    )
    warped = np.transpose(sitk.GetArrayFromImage(warped_image), (2, 1, 0)).astype(np.float32)
    before = _similarity(fixed_array, moving_array, roi)
    after = _similarity(fixed_array, warped, roi)
    quality = {
        "identity_similarity": before,
        "registered_similarity": after,
        "similarity_improvement": after - before,
        "optimizer_stop_condition": registration.GetOptimizerStopConditionDescription(),
        "optimizer_iteration_count": int(registration.GetOptimizerIteration()),
        "final_metric_value": float(registration.GetMetricValue()),
        "resolved_mesh_dimensions": list(mesh),
        "displacement": displacement_statistics(displacement),
        "jacobian": jacobian_determinant_statistics(displacement, affine),
        "fraction_transformed_points_outside_target": boundary_outside_fraction(
            displacement, affine
        ),
    }
    return transform, displacement, warped, quality


def generate_observed_registration_artifact(
    observed: ObservedPhaseDataset,
    subject: ACDCSubject,
    *,
    config: ObservedBSplineRegistrationConfig,
    resolved_config: dict[str, Any],
    output_directory: str | Path,
) -> dict[str, Any]:
    """Generate one immutable observed-only registration artifact; never reads full cine."""

    directory = Path(output_directory)
    if directory.exists():
        raise FileExistsError(f"Refusing to overwrite registration artifact: {directory}")
    if len(observed.normalized_indices) not in {3, 4, 6} or observed.normalized_indices[0] != 0:
        raise ValueError("Registration generation requires K in {3,4,6} with observed ED")
    if observed.protocol.es_normalized_index in observed.normalized_indices:
        raise RuntimeError("Registration generation requires hidden end systole")
    if tuple(config.target_phases) != observed.normalized_indices[1:]:
        raise ValueError("Registration target list differs from ObservedPhaseDataset")
    affine = np.asarray(subject.processed_affine, dtype=np.float64)
    roi = np.asarray(subject.ed_mask > 0, dtype=bool)
    if not roi.any():
        raise ValueError("Allowed ED cardiac registration region is empty")
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{directory.name}-", dir=directory.parent))
    field_records: dict[str, Any] = {}
    try:
        zero = np.zeros((*roi.shape, 3), dtype=np.float32)
        zero_path = temporary / "phase_000_displacement.npz"
        _save_npz_deterministic(
            zero_path,
            displacement_mm=zero,
            processed_affine=affine,
            spacing_mm=np.asarray(subject.metadata.processed_spacing, dtype=np.float64),
            source_phase=np.int64(0),
            target_phase=np.int64(0),
            coordinate_contract=np.asarray(COORDINATE_CONTRACT),
            vector_semantics=np.asarray(VECTOR_SEMANTICS),
            axis_order=np.asarray(FIELD_AXIS_ORDER),
        )
        field_records["0"] = {
            "displacement_file": zero_path.name,
            "displacement_sha256": _sha256_file(zero_path),
            "quality": {
                "identity_similarity": 1.0,
                "registered_similarity": 1.0,
                "similarity_improvement": 0.0,
                "displacement": displacement_statistics(zero),
                "jacobian": jacobian_determinant_statistics(zero, affine),
                "fraction_transformed_points_outside_target": 0.0,
            },
        }
        fixed = observed[0].frame
        for phase in config.target_phases:
            transform, field, warped, quality = _run_one_registration(
                fixed, observed[phase].frame, roi, affine, config
            )
            transform_path = temporary / f"phase_{phase:03d}_transform.tfm"
            _simpleitk().WriteTransform(transform, str(transform_path))
            field_path = temporary / f"phase_{phase:03d}_displacement.npz"
            _save_npz_deterministic(
                field_path,
                displacement_mm=field,
                processed_affine=affine,
                spacing_mm=np.asarray(subject.metadata.processed_spacing, dtype=np.float64),
                source_phase=np.int64(0),
                target_phase=np.int64(phase),
                coordinate_contract=np.asarray(COORDINATE_CONTRACT),
                vector_semantics=np.asarray(VECTOR_SEMANTICS),
                axis_order=np.asarray(FIELD_AXIS_ORDER),
            )
            warped_path = temporary / f"phase_{phase:03d}_warped_target_to_ed.npz"
            _save_npz_deterministic(warped_path, warped_target_on_ed_grid=warped)
            quality_path = temporary / f"phase_{phase:03d}_quality.json"
            quality_path.write_text(json.dumps(quality, indent=2, sort_keys=True), encoding="utf-8")
            field_records[str(phase)] = {
                "displacement_file": field_path.name,
                "displacement_sha256": _sha256_file(field_path),
                "transform_file": transform_path.name,
                "transform_sha256": _sha256_file(transform_path),
                "warped_diagnostic_file": warped_path.name,
                "warped_diagnostic_sha256": _sha256_file(warped_path),
                "quality_file": quality_path.name,
                "quality_sha256": _sha256_file(quality_path),
                "quality": quality,
            }
        sitk = _simpleitk()
        runtime = environment_report()
        mesh = bspline_mesh_dimensions(
            tuple(roi.shape), subject.metadata.processed_spacing, config.control_point_spacing_mm
        )
        manifest_core = {
            "schema_version": REGISTRATION_ARTIFACT_SCHEMA_VERSION,
            "subject_id": subject.metadata.subject_id,
            "source_phase": 0,
            "target_observed_phases": list(config.target_phases),
            "observed_normalized_indices": list(observed.normalized_indices),
            "registration_implementation": config.method,
            "simpleitk_version": sitk.Version_VersionString(),
            "bspline_order": config.bspline_order,
            "resolved_mesh_dimensions": list(mesh),
            "approximate_control_point_spacing_mm": config.control_point_spacing_mm,
            "shrink_factors": list(config.shrink_factors),
            "smoothing_sigmas_mm": list(config.smoothing_sigmas_mm),
            "optimizer": config.optimizer,
            "maximum_iterations": config.maximum_iterations,
            "metric": config.metric,
            "interpolator": config.interpolation,
            "metric_mask": config.metric_mask,
            "coordinate_contract": config.coordinate_contract,
            "vector_semantics": VECTOR_SEMANTICS,
            "axis_order": FIELD_AXIS_ORDER,
            "output_units": config.output_units,
            "processed_affine_fingerprint": affine_fingerprint(affine),
            "preprocessing_fingerprint": _preprocessing_fingerprint(
                resolved_config, affine, tuple(subject.volume.shape[:3])
            ),
            "input_data_fingerprint": _observed_data_hash(observed),
            "configuration_hash": _configuration_hash(resolved_config),
            "determinism": {"simpleitk_threads": config.deterministic_threads},
            "seed": int(resolved_config["experiment"]["seed"]),
            "git_commit": runtime["git_commit"],
            "environment": runtime,
            "fields": field_records,
            "held_out_targets_accessed": False,
            "paper_eligible": False,
            "pseudo_correspondence_not_ground_truth": True,
        }
        manifest = {**manifest_core, "manifest_hash": _stable_hash(manifest_core)}
        (temporary / "resolved_config.yaml").write_text(
            yaml.safe_dump(resolved_config, sort_keys=True), encoding="utf-8"
        )
        (temporary / "registration_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        directory.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, directory)
        return {"artifact_directory": str(directory), **manifest}
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


@dataclass(frozen=True)
class FrozenRegistrationFields:
    directory: Path
    manifest: dict[str, Any]
    fields: dict[int, Tensor]
    processed_affine: Tensor

    @property
    def manifest_hash(self) -> str:
        return str(self.manifest["manifest_hash"])

    def target_for_nodes(self, phase: int, control_nodes_mm: Tensor) -> Tensor:
        if phase == 0:
            return torch.zeros_like(control_nodes_mm)
        try:
            field = self.fields[phase]
        except KeyError as error:
            raise KeyError(f"Registration artifact has no observed phase {phase}") from error
        # Both coordinates and sampled target are detached to prevent target-moving cheating.
        return sample_physical_displacement(
            field, self.processed_affine, control_nodes_mm.detach()
        ).detach()


def load_registration_artifact(
    directory: str | Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    expected_subject_id: str,
    expected_observed_indices: tuple[int, ...],
    expected_processed_affine: NDArray[np.floating],
    expected_input_data_fingerprint: str | None = None,
) -> FrozenRegistrationFields:
    artifact = Path(directory)
    manifest_path = artifact / "registration_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Registration manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != REGISTRATION_ARTIFACT_SCHEMA_VERSION:
        raise ValueError("Registration artifact schema is unsupported")
    manifest_hash = manifest.pop("manifest_hash", None)
    if manifest_hash != _stable_hash(manifest):
        raise ValueError("Registration manifest hash mismatch")
    manifest["manifest_hash"] = manifest_hash
    if manifest.get("subject_id") != expected_subject_id:
        raise ValueError("Registration artifact subject mismatch")
    if tuple(manifest.get("observed_normalized_indices", ())) != expected_observed_indices:
        raise ValueError("Registration artifact observed-phase list mismatch")
    if manifest.get("source_phase") != 0 or tuple(
        manifest.get("target_observed_phases", ())
    ) != expected_observed_indices[1:]:
        raise ValueError("Registration artifact source/target phases are invalid")
    if manifest.get("coordinate_contract") != COORDINATE_CONTRACT:
        raise ValueError("Registration artifact coordinate contract mismatch")
    expected_affine_hash = affine_fingerprint(np.asarray(expected_processed_affine))
    if manifest.get("processed_affine_fingerprint") != expected_affine_hash:
        raise ValueError("Registration artifact processed affine mismatch")
    if (
        expected_input_data_fingerprint is not None
        and manifest.get("input_data_fingerprint") != expected_input_data_fingerprint
    ):
        raise ValueError("Registration artifact observed input-data fingerprint mismatch")
    fields: dict[int, Tensor] = {}
    for phase in expected_observed_indices:
        record = manifest.get("fields", {}).get(str(phase))
        if not isinstance(record, dict):
            raise ValueError(f"Registration artifact is missing phase {phase}")
        field_path = artifact / str(record["displacement_file"])
        if not field_path.is_file() or _sha256_file(field_path) != record.get(
            "displacement_sha256"
        ):
            raise ValueError(f"Registration displacement hash mismatch for phase {phase}")
        with np.load(field_path, allow_pickle=False) as values:
            if int(values["source_phase"]) != 0 or int(values["target_phase"]) != phase:
                raise ValueError(f"Registration field metadata mismatch for phase {phase}")
            if str(values["coordinate_contract"]) != COORDINATE_CONTRACT:
                raise ValueError("Registration field coordinate contract mismatch")
            if str(values["vector_semantics"]) != VECTOR_SEMANTICS:
                raise ValueError("Registration field vector semantics mismatch")
            if str(values["axis_order"]) != FIELD_AXIS_ORDER:
                raise ValueError("Registration field axis ordering mismatch")
            if not np.allclose(values["processed_affine"], expected_processed_affine):
                raise ValueError(f"Registration field affine mismatch for phase {phase}")
            array = np.array(values["displacement_mm"], dtype=np.float32, copy=True)
        fields[phase] = torch.as_tensor(array, device=device, dtype=dtype).detach()
    if torch.count_nonzero(fields[0]).item() != 0:
        raise ValueError("Registration phase 0 field must be exactly zero")
    return FrozenRegistrationFields(
        artifact,
        manifest,
        fields,
        torch.as_tensor(expected_processed_affine, device=device, dtype=dtype).detach(),
    )


def displacement_fit_metrics(
    predicted: Tensor, target: Tensor, epsilon: float = 1e-8
) -> dict[str, float | None]:
    predicted_values = predicted.detach().reshape(-1, 3)
    target_values = target.detach().reshape(-1, 3)
    error = torch.linalg.vector_norm(predicted_values - target_values, dim=-1)
    predicted_magnitude = torch.linalg.vector_norm(predicted_values, dim=-1)
    target_magnitude = torch.linalg.vector_norm(target_values, dim=-1)
    valid = (predicted_magnitude > epsilon) & (target_magnitude > epsilon)
    cosine = functional.cosine_similarity(predicted_values[valid], target_values[valid], dim=-1)
    angles = torch.rad2deg(torch.acos(cosine.clamp(-1, 1)))
    return {
        "registration_mean_displacement_mm": float(target_magnitude.mean().cpu()),
        "registration_p95_displacement_mm": float(torch.quantile(target_magnitude, 0.95).cpu()),
        "predicted_mean_displacement_mm": float(predicted_magnitude.mean().cpu()),
        "predicted_p95_displacement_mm": float(torch.quantile(predicted_magnitude, 0.95).cpu()),
        "endpoint_error_mean_mm": float(error.mean().cpu()),
        "endpoint_error_median_mm": float(error.median().cpu()),
        "endpoint_error_p95_mm": float(torch.quantile(error, 0.95).cpu()),
        "endpoint_error_maximum_mm": float(error.max().cpu()),
        "vector_cosine_mean": float(cosine.mean().cpu()) if cosine.numel() else None,
        "vector_cosine_median": float(cosine.median().cpu()) if cosine.numel() else None,
        "magnitude_ratio": float(
            (predicted_magnitude.mean() / target_magnitude.mean().clamp_min(epsilon)).cpu()
        ),
        "angular_error_median_degrees": (
            float(angles.median().cpu()) if angles.numel() else None
        ),
        "angular_error_p95_degrees": (
            float(torch.quantile(angles, 0.95).cpu()) if angles.numel() else None
        ),
    }
