"""Observed-only local image-correspondence losses."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor

from sparsecardiogs.data.phases import ObservedPhaseDataset, PhaseSample


def _as_volume_batch(volume: Tensor) -> Tensor:
    if volume.ndim == 3:
        return volume[None, None]
    if volume.ndim == 5:
        return volume
    raise ValueError("Image volumes must have shape [X,Y,Z] or [B,C,X,Y,Z]")


def _window_tuple(window_size: tuple[int, int, int]) -> tuple[int, int, int]:
    window = tuple(int(value) for value in window_size)
    if len(window) != 3 or any(value <= 0 or value % 2 == 0 for value in window):
        raise ValueError("LNCC window_size must contain three positive odd integers")
    return window


def _masked_mean(values: Tensor, roi_mask: Tensor | None) -> Tensor:
    if roi_mask is None:
        return values.mean()
    mask = _as_volume_batch(roi_mask).to(device=values.device, dtype=values.dtype)
    try:
        mask = torch.broadcast_to(mask, values.shape)
    except RuntimeError as error:
        raise ValueError("ROI mask is not broadcastable to the LNCC volume") from error
    denominator = mask.sum()
    if denominator.detach().item() <= 0:
        raise ValueError("ROI mask must contain at least one positive voxel")
    return (values * mask).sum() / denominator


@dataclass(frozen=True)
class LocalNormalizedCrossCorrelationLoss:
    """Signed local normalized cross-correlation and its scalar loss."""

    total: Tensor
    mean_correlation: Tensor
    local_correlation: Tensor


def local_normalized_cross_correlation_metrics(
    prediction: Tensor,
    target: Tensor,
    *,
    roi_mask: Tensor | None = None,
    window_size: tuple[int, int, int] = (9, 9, 5),
    epsilon: float = 1e-5,
) -> LocalNormalizedCrossCorrelationLoss:
    """Compute signed, boundary-aware three-dimensional local NCC."""

    if epsilon <= 0:
        raise ValueError("LNCC epsilon must be positive")
    window = _window_tuple(window_size)
    prediction = _as_volume_batch(prediction)
    target = _as_volume_batch(target.to(device=prediction.device, dtype=prediction.dtype))
    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction shape {tuple(prediction.shape)} does not match target {target.shape}"
        )
    channels = prediction.shape[1]
    kernel = prediction.new_ones((channels, 1, *window))
    padding = tuple(value // 2 for value in window)

    def local_sum(value: Tensor) -> Tensor:
        return functional.conv3d(
            value,
            kernel,
            stride=1,
            padding=padding,
            groups=channels,
        )

    count = local_sum(torch.ones_like(prediction))
    prediction_sum = local_sum(prediction)
    target_sum = local_sum(target)
    product_sum = local_sum(prediction * target)
    prediction_square_sum = local_sum(prediction.square())
    target_square_sum = local_sum(target.square())

    covariance = product_sum - prediction_sum * target_sum / count
    prediction_variance = (
        prediction_square_sum - prediction_sum.square() / count
    ).clamp_min(0)
    target_variance = (target_square_sum - target_sum.square() / count).clamp_min(0)
    denominator = torch.sqrt(
        (prediction_variance + epsilon) * (target_variance + epsilon)
    )
    correlation = (covariance / denominator).clamp(-1.0, 1.0)
    mean_correlation = _masked_mean(correlation, roi_mask)
    return LocalNormalizedCrossCorrelationLoss(
        total=1 - mean_correlation,
        mean_correlation=mean_correlation,
        local_correlation=correlation,
    )


def local_normalized_cross_correlation_loss(
    prediction: Tensor,
    target: PhaseSample,
    observed_dataset: ObservedPhaseDataset,
    *,
    roi_mask: Tensor | None = None,
    window_size: tuple[int, int, int] = (9, 9, 5),
    epsilon: float = 1e-5,
) -> LocalNormalizedCrossCorrelationLoss:
    """Compute LNCC only for a target authenticated by the observed training view."""

    if not isinstance(observed_dataset, ObservedPhaseDataset):
        raise TypeError("Correspondence loss requires ObservedPhaseDataset")
    if target.access_scope != "observed" or not observed_dataset.authenticates(target):
        raise PermissionError("Correspondence targets must be issued by ObservedPhaseDataset")
    if target.normalized_index not in observed_dataset.normalized_indices:
        raise PermissionError("Held-out phases are forbidden in correspondence loss")
    target_tensor = torch.tensor(target.frame, device=prediction.device, dtype=prediction.dtype)
    return local_normalized_cross_correlation_metrics(
        prediction,
        target_tensor,
        roi_mask=roi_mask,
        window_size=window_size,
        epsilon=epsilon,
    )
