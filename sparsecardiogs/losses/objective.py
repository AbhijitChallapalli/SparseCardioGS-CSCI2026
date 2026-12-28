"""Exact version-1 SparseCardioGS scientific objective components."""

from __future__ import annotations

from collections.abc import Callable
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


def _masked_mean(values: Tensor, roi_mask: Tensor | None) -> Tensor:
    if roi_mask is None:
        return values.mean()
    mask = _as_volume_batch(roi_mask).to(device=values.device, dtype=values.dtype)
    try:
        mask = torch.broadcast_to(mask, values.shape)
    except RuntimeError as error:
        raise ValueError("ROI mask is not broadcastable to the image volume") from error
    denominator = mask.sum()
    if denominator.detach().item() <= 0:
        raise ValueError("ROI mask must contain at least one positive voxel")
    return (values * mask).sum() / denominator


def _weighted_masked_mean(
    values: Tensor, roi_mask: Tensor | None, spatial_weight: Tensor
) -> Tensor:
    if spatial_weight.requires_grad:
        raise ValueError("Reconstruction spatial weights must be fixed and detached")
    weight = _as_volume_batch(spatial_weight).to(device=values.device, dtype=values.dtype)
    try:
        weight = torch.broadcast_to(weight, values.shape)
    except RuntimeError as error:
        raise ValueError("Reconstruction spatial weights are not broadcastable") from error
    if not torch.isfinite(weight).all().item() or (weight < 0).any().item():
        raise ValueError("Reconstruction spatial weights must be finite and non-negative")
    if roi_mask is not None:
        mask = _as_volume_batch(roi_mask).to(device=values.device, dtype=values.dtype)
        try:
            mask = torch.broadcast_to(mask, values.shape)
        except RuntimeError as error:
            raise ValueError("ROI mask is not broadcastable to the image volume") from error
        weight = weight * mask
    denominator = weight.sum()
    if denominator.detach().item() <= 0:
        raise ValueError("Weighted reconstruction support must contain a positive voxel")
    return (values * weight).sum() / denominator


def _ssim_map(prediction: Tensor, target: Tensor, window_size: int = 11) -> Tensor:
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("SSIM window_size must be a positive odd integer")
    window_size = min(window_size, *prediction.shape[-3:])
    if window_size % 2 == 0:
        window_size -= 1
    padding = window_size // 2
    average = lambda value: functional.avg_pool3d(  # noqa: E731
        value, window_size, stride=1, padding=padding
    )
    mean_prediction = average(prediction)
    mean_target = average(target)
    prediction_variance = average(prediction.square()) - mean_prediction.square()
    target_variance = average(target.square()) - mean_target.square()
    covariance = average(prediction * target) - mean_prediction * mean_target
    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2 * mean_prediction * mean_target + c1) * (2 * covariance + c2)
    denominator = (mean_prediction.square() + mean_target.square() + c1) * (
        prediction_variance + target_variance + c2
    )
    return numerator / denominator


@dataclass(frozen=True)
class ReconstructionLoss:
    total: Tensor
    l1: Tensor
    ssim_loss: Tensor
    ordinary_total: Tensor
    ordinary_l1: Tensor


def reconstruction_metrics(
    prediction: Tensor,
    target: Tensor,
    *,
    roi_mask: Tensor | None = None,
    ssim_window_size: int = 11,
    l1_spatial_weight: Tensor | None = None,
) -> ReconstructionLoss:
    """Compute implemented image metrics for already-authorized tensor pairs."""

    prediction = _as_volume_batch(prediction)
    target = _as_volume_batch(target.to(device=prediction.device, dtype=prediction.dtype))
    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction shape {tuple(prediction.shape)} does not match target {target.shape}"
        )
    absolute_error = (prediction - target).abs()
    ordinary_l1 = _masked_mean(absolute_error, roi_mask)
    l1 = (
        ordinary_l1
        if l1_spatial_weight is None
        else _weighted_masked_mean(absolute_error, roi_mask, l1_spatial_weight)
    )
    ssim = _masked_mean(_ssim_map(prediction, target, ssim_window_size), roi_mask)
    ssim_loss = 1 - ssim
    total = 0.8 * l1 + 0.2 * ssim_loss
    ordinary_total = 0.8 * ordinary_l1 + 0.2 * ssim_loss
    return ReconstructionLoss(total, l1, ssim_loss, ordinary_total, ordinary_l1)


def reconstruction_loss(
    prediction: Tensor,
    target: PhaseSample,
    observed_dataset: ObservedPhaseDataset,
    *,
    roi_mask: Tensor | None = None,
    ssim_window_size: int = 11,
    l1_spatial_weight: Tensor | None = None,
) -> ReconstructionLoss:
    """Compute 0.8 L1 + 0.2 (1-SSIM) for an authenticated observed target only."""

    if not isinstance(observed_dataset, ObservedPhaseDataset):
        raise TypeError("reconstruction_loss requires ObservedPhaseDataset")
    if target.access_scope != "observed" or not observed_dataset.authenticates(target):
        raise PermissionError("Reconstruction targets must be issued by ObservedPhaseDataset")
    if target.normalized_index not in observed_dataset.normalized_indices:
        raise PermissionError("Held-out phases are forbidden in reconstruction loss")
    target_tensor = torch.tensor(target.frame, device=prediction.device, dtype=prediction.dtype)
    return reconstruction_metrics(
        prediction,
        target_tensor,
        roi_mask=roi_mask,
        ssim_window_size=ssim_window_size,
        l1_spatial_weight=l1_spatial_weight,
    )


def temporal_acceleration_loss(
    node_displacement: Callable[[Tensor], Tensor], time: Tensor, step: float
) -> Tensor:
    """Squared periodic central difference of control-node translations."""

    if step <= 0:
        raise ValueError("temporal step must be positive")
    center = torch.remainder(time, 1.0)
    previous = torch.remainder(center - step, 1.0)
    following = torch.remainder(center + step, 1.0)
    acceleration = (
        node_displacement(following)[..., :3]
        - 2 * node_displacement(center)[..., :3]
        + node_displacement(previous)[..., :3]
    )
    return acceleration.square().sum(dim=-1).mean()


def control_node_edges(control_nodes: Tensor, neighbors: int = 8) -> Tensor:
    """Build deterministic unique undirected k-nearest control-node graph edges."""

    if control_nodes.ndim != 2 or control_nodes.shape[-1] != 3:
        raise ValueError("control_nodes must have shape [J, 3]")
    if not 1 <= neighbors < control_nodes.shape[0]:
        raise ValueError("neighbors must be smaller than the control-node count")
    with torch.no_grad():
        nearest = (
            torch.cdist(control_nodes, control_nodes)
            .topk(neighbors + 1, largest=False)
            .indices[:, 1:]
        )
        sources = torch.arange(control_nodes.shape[0], device=control_nodes.device)[:, None]
        sources = sources.expand_as(nearest)
        pairs = torch.stack((torch.minimum(sources, nearest), torch.maximum(sources, nearest)), -1)
        return torch.unique(pairs.reshape(-1, 2), dim=0)


def spatial_motion_smoothness_loss(
    control_nodes: Tensor,
    displacement: Tensor,
    edges: Tensor,
    sigma: float,
    *,
    reduction: str = "weighted_sum",
    epsilon: float = 1e-8,
) -> Tensor:
    """Distance-weighted neighboring translation differences.

    ``weighted_sum`` is the original version-1 behavior. ``weighted_mean`` divides
    that same numerator by the sum of the unchanged edge weights, making the graph
    energy invariant to duplicating the full edge list.
    """

    if sigma <= 0:
        raise ValueError("spatial sigma must be positive")
    if reduction not in {"weighted_sum", "weighted_mean"}:
        raise ValueError("spatial reduction must be weighted_sum or weighted_mean")
    if epsilon <= 0:
        raise ValueError("spatial reduction epsilon must be positive")
    if edges.ndim != 2 or edges.shape[-1] != 2:
        raise ValueError("edges must have shape [E, 2]")
    first, second = edges[:, 0], edges[:, 1]
    squared_distance = (control_nodes[first] - control_nodes[second]).square().sum(-1)
    weights = torch.exp(-squared_distance / (2 * sigma**2))
    difference = displacement[..., first, :3] - displacement[..., second, :3]
    numerator = (difference.square().sum(-1) * weights).sum()
    if reduction == "weighted_mean":
        return numerator / (weights.sum() + epsilon)
    return numerator


def myocardial_incompressibility_loss(delta_log_scale: Tensor, labels: Tensor) -> Tensor:
    """Penalize squared log-volume change for fixed myocardium label 2."""

    myocardium = labels == 2
    if not myocardium.any().item():
        raise ValueError("At least one myocardium Gaussian is required")
    log_volume_change = delta_log_scale[..., myocardium, :].sum(dim=-1)
    return log_volume_change.square().mean()


def scale_regularization_loss(delta_log_scale: Tensor) -> Tensor:
    """Mean squared Euclidean magnitude of Gaussian log-scale deformation."""

    return delta_log_scale.square().sum(dim=-1).mean()


@dataclass(frozen=True)
class LossWeights:
    temporal: float = 1e-2
    spatial: float = 1e-3
    incompressibility: float = 1e-2
    scale: float = 1e-4


@dataclass(frozen=True)
class LossComponents:
    reconstruction: Tensor
    temporal: Tensor
    spatial: Tensor
    incompressibility: Tensor
    scale: Tensor
    total: Tensor


def total_objective(
    reconstruction: Tensor,
    temporal: Tensor,
    spatial: Tensor,
    incompressibility: Tensor,
    scale: Tensor,
    weights: LossWeights | None = None,
) -> LossComponents:
    """Add the four non-negative regularizers to reconstruction with v1 weights."""

    weights = weights or LossWeights()
    total = (
        reconstruction
        + weights.temporal * temporal
        + weights.spatial * spatial
        + weights.incompressibility * incompressibility
        + weights.scale * scale
    )
    return LossComponents(reconstruction, temporal, spatial, incompressibility, scale, total)
