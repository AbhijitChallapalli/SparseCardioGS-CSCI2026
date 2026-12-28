"""Affine-aware spatial preprocessing for ACDC cine MRI and label maps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine, voxel_sizes
from nibabel.processing import resample_from_to
from numpy.typing import NDArray

Interpolation = Literal["continuous", "nearest"]


@dataclass(frozen=True)
class PreprocessingConfig:
    """Deterministic spatial and intensity preprocessing parameters."""

    target_spacing: tuple[float, float, float] = (1.5, 1.5, 3.15)
    target_shape: tuple[int, int, int] = (128, 128, 32)

    def __post_init__(self) -> None:
        if len(self.target_spacing) != 3 or any(value <= 0 for value in self.target_spacing):
            raise ValueError("target_spacing must contain three positive values")
        if len(self.target_shape) != 3 or any(value <= 0 for value in self.target_shape):
            raise ValueError("target_shape must contain three positive integers")


def centered_target_affine(
    source_affine: NDArray[np.floating],
    source_shape: tuple[int, int, int],
    config: PreprocessingConfig,
) -> NDArray[np.float64]:
    """Construct a target affine centered on the source physical field of view."""

    affine = np.asarray(source_affine, dtype=np.float64)
    if affine.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 affine, received {affine.shape}")

    source_spacing = voxel_sizes(affine)
    if np.any(source_spacing <= 0):
        raise ValueError(f"Invalid source voxel spacing: {source_spacing}")

    directions = affine[:3, :3] / source_spacing[np.newaxis, :]
    target_linear = directions * np.asarray(config.target_spacing)[np.newaxis, :]
    source_center_index = (np.asarray(source_shape, dtype=np.float64) - 1.0) / 2.0
    source_center_world = apply_affine(affine, source_center_index)
    target_center_index = (np.asarray(config.target_shape, dtype=np.float64) - 1.0) / 2.0

    target_affine = np.eye(4, dtype=np.float64)
    target_affine[:3, :3] = target_linear
    target_affine[:3, 3] = source_center_world - target_linear @ target_center_index
    return target_affine


def resample_spatial(
    array: NDArray[np.generic],
    source_affine: NDArray[np.floating],
    target_affine: NDArray[np.floating],
    target_shape: tuple[int, int, int],
    interpolation: Interpolation,
) -> NDArray[np.float32]:
    """Resample one 3D array with an explicit interpolation contract."""

    if array.ndim != 3:
        raise ValueError(f"Expected a 3D array, received shape {array.shape}")
    if interpolation not in {"continuous", "nearest"}:
        raise ValueError(f"Unsupported interpolation mode: {interpolation}")

    order = 1 if interpolation == "continuous" else 0
    source = nib.Nifti1Image(np.asarray(array, dtype=np.float32), source_affine)
    result = resample_from_to(
        source,
        (target_shape, target_affine),
        order=order,
        mode="constant",
        cval=0.0,
    )
    return np.asarray(result.dataobj, dtype=np.float32)


def resample_cine(
    volume: NDArray[np.floating],
    source_affine: NDArray[np.floating],
    target_affine: NDArray[np.floating],
    target_shape: tuple[int, int, int],
) -> NDArray[np.float32]:
    """Linearly resample every cine phase using one shared spatial transform."""

    if volume.ndim != 4:
        raise ValueError(f"Expected an X,Y,Z,T cine volume, received shape {volume.shape}")
    frames = [
        resample_spatial(
            volume[..., frame],
            source_affine,
            target_affine,
            target_shape,
            "continuous",
        )
        for frame in range(volume.shape[-1])
    ]
    return np.stack(frames, axis=-1).astype(np.float32, copy=False)


def normalize_intensity(volume: NDArray[np.floating]) -> NDArray[np.float32]:
    """Deterministically min-max normalize a finite cine volume to [0, 1]."""

    data = np.asarray(volume, dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("Cine volume contains non-finite intensity values")
    minimum = float(data.min())
    maximum = float(data.max())
    if maximum <= minimum:
        return np.zeros_like(data, dtype=np.float32)
    normalized = (data - minimum) / (maximum - minimum)
    return np.clip(normalized, 0.0, 1.0).astype(np.float32, copy=False)
