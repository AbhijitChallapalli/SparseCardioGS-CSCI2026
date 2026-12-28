"""Deterministic evaluation-only metrics for reconstructed cardiac cine volumes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage
from torch import Tensor

from sparsecardiogs.losses import reconstruction_metrics

ACDC_STRUCTURES = {1: "rv", 2: "myo", 3: "lv"}


def _matched_volumes(prediction: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    prediction = torch.as_tensor(prediction)
    target = torch.as_tensor(target, device=prediction.device, dtype=prediction.dtype)
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("prediction and target must have the same three-dimensional shape")
    if not prediction.is_floating_point():
        prediction = prediction.float()
        target = target.float()
    return prediction, target


def _selected_values(values: Tensor, roi_mask: Tensor | None) -> Tensor:
    if roi_mask is None:
        return values.reshape(-1)
    mask = torch.as_tensor(roi_mask, device=values.device)
    if mask.shape != values.shape:
        raise ValueError("ROI mask must have the same shape as the evaluated volume")
    selected = values[mask > 0]
    if selected.numel() == 0:
        raise ValueError("ROI mask must contain at least one positive voxel")
    return selected


def image_reconstruction_metrics(
    prediction: Tensor,
    target: Tensor,
    *,
    roi_mask: Tensor | None,
    ssim_window_size: int,
    data_range: float = 1.0,
) -> dict[str, float]:
    """Return fixed image metrics while preserving the legacy reconstruction definition.

    ``data_range`` is fixed to one for the documented ACDC ``[0,1]`` preprocessing. All
    returned metrics use ``roi_mask`` when it is supplied. NMSE is stabilized only when the
    target energy is numerically zero.
    """

    if data_range <= 0:
        raise ValueError("data_range must be positive")
    prediction, target = _matched_volumes(prediction, target)
    difference = prediction - target
    selected_difference = _selected_values(difference, roi_mask)
    selected_target = _selected_values(target, roi_mask)
    mae = selected_difference.abs().mean()
    mse = selected_difference.square().mean()
    rmse = mse.sqrt()
    if mse.detach().item() == 0:
        psnr = float("inf")
    else:
        psnr = float(10.0 * torch.log10(mse.new_tensor(data_range**2) / mse).cpu())
    target_energy = selected_target.square().sum()
    squared_error = selected_difference.square().sum()
    denominator = target_energy.clamp_min(torch.finfo(target_energy.dtype).eps)
    nmse = squared_error / denominator
    legacy = reconstruction_metrics(
        prediction,
        target,
        roi_mask=roi_mask,
        ssim_window_size=ssim_window_size,
    )
    return {
        "reconstruction": float(legacy.total.cpu()),
        "mae": float(mae.cpu()),
        "l1": float(legacy.l1.cpu()),
        "mse": float(mse.cpu()),
        "rmse": float(rmse.cpu()),
        "psnr": psnr,
        "ssim": float((1 - legacy.ssim_loss).cpu()),
        "nmse": float(nmse.cpu()),
    }


def temporal_gradient_error(
    prediction_current: Tensor,
    prediction_next: Tensor,
    target_current: Tensor,
    target_next: Tensor,
    *,
    roi_mask: Tensor | None,
) -> float:
    """Mean absolute error between predicted and target forward temporal differences."""

    prediction_current, target_current = _matched_volumes(prediction_current, target_current)
    prediction_next, target_next = _matched_volumes(prediction_next, target_next)
    if prediction_next.shape != prediction_current.shape:
        raise ValueError("all temporal-gradient volumes must have the same shape")
    residual = (prediction_next - prediction_current) - (target_next - target_current)
    return float(_selected_values(residual.abs(), roi_mask).mean().cpu())


def temporal_interval_partition(
    current_index: int,
    next_index: int,
    observed_indices: set[int] | frozenset[int],
    total_frames: int,
) -> str:
    """Classify a periodic interval without altering its endpoint membership."""

    if next_index != (current_index + 1) % total_frames:
        raise ValueError("temporal intervals must join consecutive periodic phases")
    current_observed = current_index in observed_indices
    next_observed = next_index in observed_indices
    if current_observed and next_observed:
        return "observed_adjacent"
    if not current_observed and not next_observed:
        return "fully_held_out"
    return "mixed"


def dice_score(prediction: np.ndarray, target: np.ndarray, label: int) -> float:
    """Sørensen-Dice score for one ACDC label, with two empty masks scoring one."""

    predicted = np.asarray(prediction) == label
    reference = np.asarray(target) == label
    if predicted.shape != reference.shape:
        raise ValueError("prediction and target segmentations must have the same shape")
    denominator = int(predicted.sum()) + int(reference.sum())
    if denominator == 0:
        return 1.0
    return float(2 * np.logical_and(predicted, reference).sum() / denominator)


def _surface(mask: np.ndarray) -> np.ndarray:
    structure = ndimage.generate_binary_structure(mask.ndim, 1)
    return np.logical_and(mask, np.logical_not(ndimage.binary_erosion(mask, structure=structure)))


def hd95_mm(
    prediction: np.ndarray,
    target: np.ndarray,
    label: int,
    spacing_mm: Sequence[float],
) -> float:
    """Symmetric 95th-percentile Hausdorff surface distance in physical millimetres."""

    predicted = np.asarray(prediction) == label
    reference = np.asarray(target) == label
    if predicted.shape != reference.shape or predicted.ndim != 3:
        raise ValueError("prediction and target segmentations must be matching 3D arrays")
    spacing = tuple(float(value) for value in spacing_mm)
    if len(spacing) != 3 or any(value <= 0 for value in spacing):
        raise ValueError("spacing_mm must contain three positive values")
    if not predicted.any() and not reference.any():
        return 0.0
    if not predicted.any() or not reference.any():
        return float("inf")
    predicted_surface = _surface(predicted)
    reference_surface = _surface(reference)
    distance_to_reference = ndimage.distance_transform_edt(
        np.logical_not(reference_surface), sampling=spacing
    )
    distance_to_prediction = ndimage.distance_transform_edt(
        np.logical_not(predicted_surface), sampling=spacing
    )
    distances = np.concatenate(
        (distance_to_reference[predicted_surface], distance_to_prediction[reference_surface])
    )
    return float(np.percentile(distances, 95))


def structure_volume_ml(segmentation: np.ndarray, label: int, voxel_volume_mm3: float) -> float:
    """Convert a labeled-voxel count to millilitres using ``mm³ / 1000``."""

    if voxel_volume_mm3 <= 0:
        raise ValueError("voxel_volume_mm3 must be positive")
    return float(np.count_nonzero(np.asarray(segmentation) == label) * voxel_volume_mm3 / 1000.0)


def ejection_fraction(edv_ml: float, esv_ml: float) -> float:
    """Return ejection fraction in percent."""

    if edv_ml <= 0:
        raise ValueError("EDV must be positive")
    return float(100.0 * (edv_ml - esv_ml) / edv_ml)


@dataclass(frozen=True)
class VentricularFunction:
    edv_ml: float
    esv_ml: float
    ef_percent: float


def ventricular_function(
    ed_segmentation: np.ndarray,
    es_segmentation: np.ndarray,
    *,
    label: int,
    voxel_volume_mm3: float,
) -> VentricularFunction:
    """Compute EDV, ESV, and EF for one ventricular-cavity label."""

    edv = structure_volume_ml(ed_segmentation, label, voxel_volume_mm3)
    esv = structure_volume_ml(es_segmentation, label, voxel_volume_mm3)
    return VentricularFunction(edv, esv, ejection_fraction(edv, esv))


def finite_mean(values: Sequence[float]) -> float:
    """Mean helper that keeps non-finite scientific values visible rather than dropping them."""

    if not values:
        return float("nan")
    return float(sum(values) / len(values))


def json_metric(value: float) -> float | str:
    """Represent non-finite metrics explicitly in standards-compliant JSON."""

    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value
