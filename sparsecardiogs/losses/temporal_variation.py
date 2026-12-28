"""Leakage-proof observed-phase temporal-variation reconstruction weights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from sparsecardiogs.data.phases import ObservedPhaseDataset


@dataclass(frozen=True)
class ObservedTemporalVariationWeights:
    """Fixed tensors derived exclusively from an ``ObservedPhaseDataset``."""

    variation: Tensor
    normalized_variation: Tensor
    raw_weight: Tensor
    weight: Tensor
    audit: dict[str, Any]


def _statistics(values: Tensor) -> dict[str, float]:
    flattened = values.reshape(-1)
    return {
        "min": float(flattened.min().cpu()),
        "mean": float(flattened.mean().cpu()),
        "median": float(torch.quantile(flattened, 0.50).cpu()),
        "p95": float(torch.quantile(flattened, 0.95).cpu()),
        "max": float(flattened.max().cpu()),
    }


def build_observed_temporal_variation_weights(
    observed_dataset: ObservedPhaseDataset,
    roi_mask: Tensor,
    *,
    alpha: float = 1.0,
    percentile: float = 95.0,
    epsilon: float = 1e-8,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> ObservedTemporalVariationWeights:
    """Build fixed ROI-normalized weights from observed input images only.

    Variance is the population variance over the copied images held by
    ``ObservedPhaseDataset``. No full cine array or evaluation dataset is accepted by this API.
    """

    if not isinstance(observed_dataset, ObservedPhaseDataset):
        raise TypeError("Temporal-variation weights require ObservedPhaseDataset")
    if alpha < 0:
        raise ValueError("motion-weighting alpha must be non-negative")
    if not 0 < percentile <= 100:
        raise ValueError("motion-weighting percentile must be in (0, 100]")
    if epsilon <= 0:
        raise ValueError("motion-weighting epsilon must be positive")

    target_device = torch.device(device) if device is not None else torch.as_tensor(roi_mask).device
    with torch.no_grad():
        frames = torch.stack(
            [
                torch.tensor(
                    observed_dataset[index].frame,
                    device=target_device,
                    dtype=dtype,
                )
                for index in observed_dataset.normalized_indices
            ],
            dim=0,
        )
        roi = torch.as_tensor(roi_mask, device=target_device).bool()
        if roi.shape != frames.shape[1:]:
            raise ValueError("ROI mask shape must match observed image shape")
        roi_voxel_count = int(roi.sum().item())
        if roi_voxel_count == 0:
            raise ValueError("ROI mask must contain at least one positive voxel")

        variation = frames.var(dim=0, unbiased=False)
        roi_variation = variation[roi]
        nonzero = roi_variation[roi_variation > 0]
        no_nonzero_variation = nonzero.numel() == 0
        reference = (
            variation.new_zeros(())
            if no_nonzero_variation
            else torch.quantile(nonzero, percentile / 100.0)
        )
        if no_nonzero_variation:
            normalized = torch.zeros_like(variation)
        else:
            normalized = torch.clamp(variation / (reference + epsilon), min=0.0, max=1.0)
        normalized = torch.where(roi, normalized, torch.zeros_like(normalized))
        raw_weight = 1.0 + alpha * normalized
        roi_raw_mean = raw_weight[roi].mean()
        weight = torch.where(roi, raw_weight / roi_raw_mean, torch.zeros_like(raw_weight))

        audit = {
            "mode": "observed_temporal_variance",
            "target_access_scope": "ObservedPhaseDataset_only",
            "observed_normalized_indices": list(observed_dataset.normalized_indices),
            "held_out_normalized_indices": list(
                observed_dataset.protocol.held_out_normalized_indices
            ),
            "held_out_targets_accessed": False,
            "held_out_access_confirmation": (
                "The constructor accepts only ObservedPhaseDataset, which stores copies of "
                "observed frames and exposes no held-out frame API."
            ),
            "alpha": float(alpha),
            "percentile": float(percentile),
            "epsilon": float(epsilon),
            "variance_definition": "population_variance_over_observed_preprocessed_images",
            "roi_voxel_count": roi_voxel_count,
            "nonzero_variation_voxel_count": int(nonzero.numel()),
            "no_nonzero_variation_in_roi": no_nonzero_variation,
            "normalization_reference_nonzero_percentile": float(reference.cpu()),
            "variation": _statistics(roi_variation),
            "normalized_variation": _statistics(normalized[roi]),
            "final_weight": _statistics(weight[roi]),
            "raw_weight": _statistics(raw_weight[roi]),
            "fixed_during_optimization": True,
            "requires_grad": False,
        }

    return ObservedTemporalVariationWeights(
        variation=variation.detach(),
        normalized_variation=normalized.detach(),
        raw_weight=raw_weight.detach(),
        weight=weight.detach(),
        audit=audit,
    )
