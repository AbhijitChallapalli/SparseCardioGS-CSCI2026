"""Frozen multi-scale observed-image feature correspondence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from sparsecardiogs.data.phases import ObservedPhaseDataset, PhaseSample
from sparsecardiogs.models.features import FEATURE_LEVELS, feature_parameters_are_frozen


@dataclass(frozen=True)
class FeatureCorrespondenceConfig:
    enabled: bool = False
    mode: str = "frozen_multiscale_cosine"
    weight: float = 0.1
    encoder_artifact: str | None = None
    levels: tuple[str, ...] = FEATURE_LEVELS
    level_weights: tuple[float, ...] = (1 / 3, 1 / 3, 1 / 3)
    epsilon: float = 1e-6
    gradient_scope: str = "motion_only"
    render_source: str = "translation_only_auxiliary"
    exclude_ed: bool = True

    def __post_init__(self) -> None:
        if self.mode != "frozen_multiscale_cosine":
            raise ValueError("Feature correspondence mode must be frozen_multiscale_cosine")
        if self.enabled and self.weight <= 0:
            raise ValueError("Enabled feature correspondence weight must be positive")
        if self.enabled and not self.encoder_artifact:
            raise ValueError("Enabled feature correspondence requires encoder_artifact")
        if self.levels != FEATURE_LEVELS:
            raise ValueError("Feature correspondence levels must be exactly F1, F2, F3")
        if len(self.level_weights) != 3 or any(weight < 0 for weight in self.level_weights):
            raise ValueError("Feature level weights must contain three non-negative values")
        if abs(sum(self.level_weights) - 1.0) > 1e-6 or any(
            abs(weight - 1 / 3) > 1e-6 for weight in self.level_weights
        ):
            raise ValueError("Feature levels must have fixed equal weights")
        if self.epsilon <= 0:
            raise ValueError("Feature correspondence epsilon must be positive")
        if self.gradient_scope != "motion_only":
            raise ValueError("Feature correspondence gradient_scope must be motion_only")
        if self.render_source != "translation_only_auxiliary":
            raise ValueError("Feature render_source must be translation_only_auxiliary")
        if not self.exclude_ed:
            raise ValueError("The controlled feature experiment must exclude ED")

    def is_phase_eligible(
        self,
        stage_value: str,
        normalized_index: int,
        observed_indices: tuple[int, ...],
    ) -> bool:
        return (
            self.enabled
            and stage_value != "stage1_canonical_ed"
            and normalized_index in observed_indices
            and normalized_index != 0
        )


@dataclass(frozen=True)
class MultiScaleFeatureLoss:
    total: Tensor
    level_losses: dict[str, Tensor]
    level_cosine_similarities: dict[str, Tensor]


def _volume_batch(value: Tensor) -> Tensor:
    if value.ndim == 3:
        return value[None, None]
    if value.ndim == 5 and value.shape[1] == 1:
        return value
    raise ValueError("Feature correspondence volumes must be [X,Y,Z] or [B,1,X,Y,Z]")


def _roi_at_level(roi_mask: Tensor, feature: Tensor) -> Tensor:
    roi = _volume_batch(roi_mask).to(device=feature.device, dtype=feature.dtype)
    resized = F.interpolate(roi, size=feature.shape[-3:], mode="nearest")
    return torch.broadcast_to(resized, (feature.shape[0], 1, *feature.shape[-3:]))


def multiscale_cosine_feature_loss(
    source_features: dict[str, Tensor],
    target_features: dict[str, Tensor],
    *,
    roi_mask: Tensor,
    levels: tuple[str, ...] = FEATURE_LEVELS,
    level_weights: tuple[float, ...] = (1 / 3, 1 / 3, 1 / 3),
    epsilon: float = 1e-6,
) -> MultiScaleFeatureLoss:
    """Average channel-normalized cosine distance in nearest-neighbor ROI pyramids."""

    if epsilon <= 0:
        raise ValueError("Feature normalization epsilon must be positive")
    losses: dict[str, Tensor] = {}
    similarities: dict[str, Tensor] = {}
    total: Tensor | None = None
    for level, weight in zip(levels, level_weights, strict=True):
        source = source_features[level]
        target = target_features[level]
        if source.shape != target.shape:
            raise ValueError(f"Source and target feature shapes differ at {level}")
        source_normalized = source / (
            torch.linalg.vector_norm(source, dim=1, keepdim=True) + epsilon
        )
        target_normalized = target / (
            torch.linalg.vector_norm(target, dim=1, keepdim=True) + epsilon
        )
        cosine = (source_normalized * target_normalized).sum(dim=1, keepdim=True).clamp(-1, 1)
        roi = _roi_at_level(roi_mask, source)
        denominator = roi.sum()
        if denominator.item() <= 0:
            raise ValueError(f"Feature ROI is empty at {level}")
        similarity = (cosine * roi).sum() / denominator
        loss = 1 - similarity
        similarities[level] = similarity
        losses[level] = loss
        weighted = float(weight) * loss
        total = weighted if total is None else total + weighted
    if total is None:
        raise ValueError("At least one feature level is required")
    return MultiScaleFeatureLoss(total, losses, similarities)


class FrozenFeatureCorrespondence(nn.Module):
    """Immutable encoder artifact with authenticated observed-target feature extraction."""

    def __init__(
        self,
        encoder: nn.Module,
        config: FeatureCorrespondenceConfig,
        artifact_manifest: dict[str, Any],
    ) -> None:
        super().__init__()
        if not config.enabled:
            raise ValueError("FrozenFeatureCorrespondence requires an enabled configuration")
        self.encoder = encoder.eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        self.config = config
        self.artifact_manifest = dict(artifact_manifest)

    def train(self, mode: bool = True) -> FrozenFeatureCorrespondence:
        """Keep the frozen encoder in evaluation mode even when a parent module is trained."""

        super().train(False)
        self.encoder.eval()
        return self

    def source_features(self, rendered_volume: Tensor) -> dict[str, Tensor]:
        self.encoder.eval()
        if not feature_parameters_are_frozen(self.encoder):
            raise RuntimeError("Feature encoder is not frozen in evaluation mode")
        return self.encoder(_volume_batch(rendered_volume))

    def target_features(
        self, sample: PhaseSample, observed_dataset: ObservedPhaseDataset
    ) -> dict[str, Tensor]:
        if not observed_dataset.authenticates(sample):
            raise PermissionError("Held-out phases are forbidden in feature correspondence")
        target = torch.tensor(
            sample.frame,
            device=next(self.encoder.parameters()).device,
            dtype=next(self.encoder.parameters()).dtype,
        )
        with torch.no_grad():
            return {
                level: value.detach()
                for level, value in self.encoder(_volume_batch(target)).items()
            }

    def loss(
        self,
        rendered_volume: Tensor,
        sample: PhaseSample,
        observed_dataset: ObservedPhaseDataset,
        *,
        roi_mask: Tensor,
    ) -> MultiScaleFeatureLoss:
        return multiscale_cosine_feature_loss(
            self.source_features(rendered_volume),
            self.target_features(sample, observed_dataset),
            roi_mask=roi_mask,
            levels=self.config.levels,
            level_weights=self.config.level_weights,
            epsilon=self.config.epsilon,
        )
