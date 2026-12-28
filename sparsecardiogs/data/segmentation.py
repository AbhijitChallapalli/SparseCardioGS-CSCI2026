"""Reusable diagnostics and invariants for ACDC categorical segmentations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from nibabel.affines import voxel_sizes
from numpy.typing import NDArray

ACDC_LABELS = frozenset({0, 1, 2, 3})


def _as_numpy(mask: Any) -> NDArray[np.generic]:
    """Convert a NumPy array or CPU/CUDA tensor to a detached host array."""

    value = mask
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def segmentation_audit(
    mask: Any,
    *,
    affine: NDArray[np.floating] | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """Return stable shape, label-count, and optional spatial-header diagnostics."""

    array = _as_numpy(mask)
    unique, counts = np.unique(array, return_counts=True)
    count_by_value = {float(value): int(count) for value, count in zip(unique, counts, strict=True)}
    result: dict[str, Any] = {
        "shape": [int(value) for value in array.shape],
        "dtype": str(array.dtype),
        "min": float(array.min()) if array.size else None,
        "max": float(array.max()) if array.size else None,
        "unique_labels": [
            int(value) if float(value).is_integer() else float(value) for value in unique
        ],
        "label_0_voxels": count_by_value.get(0.0, 0),
        "label_1_rv_voxels": count_by_value.get(1.0, 0),
        "label_2_myo_voxels": count_by_value.get(2.0, 0),
        "label_3_lv_voxels": count_by_value.get(3.0, 0),
        "foreground_voxels": int(np.count_nonzero(array)),
    }
    if affine is not None:
        matrix = np.asarray(affine, dtype=np.float64)
        if matrix.shape != (4, 4):
            raise ValueError("segmentation affine must have shape [4, 4]")
        result["affine"] = matrix.tolist()
        result["spacing"] = [float(value) for value in voxel_sizes(matrix)]
    if note is not None:
        result["note"] = note
    return result


def validate_acdc_segmentation(
    mask: Any,
    *,
    source: str,
    require_foreground_classes: bool = False,
) -> NDArray[np.uint8]:
    """Reject interpolated, unknown, or required-but-empty ACDC label maps."""

    array = _as_numpy(mask)
    rounded = np.rint(array)
    if not np.allclose(array, rounded, atol=1e-5):
        raise ValueError(f"Mask contains non-integer values: {source}")
    labels = set(np.unique(rounded).astype(int).tolist())
    unknown = labels - ACDC_LABELS
    if unknown:
        raise ValueError(f"Mask contains unknown ACDC labels {sorted(unknown)}: {source}")
    if require_foreground_classes:
        missing = sorted({1, 2, 3} - labels)
        if missing:
            raise ValueError(f"Mask is missing required ACDC foreground labels {missing}: {source}")
    return rounded.astype(np.uint8)


def audits_to_jsonable(
    audits: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Copy audit mappings into ordinary dictionaries for cache and JSON output."""

    return {stage: dict(values) for stage, values in audits.items()}
