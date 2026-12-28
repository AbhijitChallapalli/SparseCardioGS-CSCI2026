"""Transport immutable ED Gaussian semantics through volumetric deformation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from sparsecardiogs.models.gaussians import quaternion_to_rotation_matrix
from sparsecardiogs.render.volumetric import physical_voxel_grid

ACDC_FOREGROUND_LABELS = (1, 2, 3)  # RV, myocardium, LV


@dataclass(frozen=True)
class SemanticRenderResult:
    """Soft foreground probabilities, coverage, and hard ACDC labels."""

    probabilities: Tensor
    coverage: Tensor
    density: Tensor
    hard_labels: Tensor


class SemanticVolumeRenderer(nn.Module):
    """Rasterize fixed Gaussian labels; no learned segmentation model is involved."""

    def __init__(
        self,
        backend: nn.Module,
        *,
        output_shape: tuple[int, int, int] = (128, 128, 32),
        epsilon: float = 1e-8,
        beta: float = 1.0,
        background_coverage_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        if epsilon <= 0 or beta <= 0:
            raise ValueError("epsilon and beta must be positive")
        if not 0 <= background_coverage_threshold <= 1:
            raise ValueError("background coverage threshold must lie in [0, 1]")
        self.backend = backend
        self.output_shape = tuple(int(size) for size in output_shape)
        if len(self.output_shape) != 3 or any(size <= 0 for size in self.output_shape):
            raise ValueError("output_shape must contain three positive dimensions")
        self.epsilon = float(epsilon)
        self.beta = float(beta)
        self.background_coverage_threshold = float(background_coverage_threshold)

    def forward(
        self,
        means: Tensor,
        scales: Tensor,
        quaternions: Tensor,
        semantic_labels: Tensor,
        *,
        affine: Tensor | None = None,
    ) -> SemanticRenderResult:
        count = means.shape[0]
        if means.shape != (count, 3) or scales.shape != (count, 3):
            raise ValueError("means and scales must have shape [N, 3]")
        if quaternions.shape != (count, 4) or semantic_labels.shape != (count,):
            raise ValueError("quaternions and semantic_labels must have shapes [N,4] and [N]")
        if semantic_labels.is_floating_point() or semantic_labels.requires_grad:
            raise ValueError("semantic labels must be fixed integer tensors without gradients")
        if semantic_labels.device != means.device:
            raise ValueError("semantic labels and Gaussian geometry must use the same device")
        if scales.device != means.device or quaternions.device != means.device:
            raise ValueError("all Gaussian geometry must use the same device")
        if scales.dtype != means.dtype or quaternions.dtype != means.dtype:
            raise ValueError("all Gaussian geometry must use the same floating-point dtype")
        unique_labels = set(semantic_labels.detach().cpu().tolist())
        if not unique_labels <= set(ACDC_FOREGROUND_LABELS):
            raise ValueError("Gaussian semantic labels must use ACDC foreground values 1, 2, 3")
        if torch.any(scales <= 0).item():
            raise ValueError("Gaussian scales must be strictly positive")

        rotation = quaternion_to_rotation_matrix(quaternions)
        inverse_diagonal = torch.diag_embed(scales.reciprocal().square())
        inverse_covariances = rotation @ inverse_diagonal @ rotation.transpose(-1, -2)
        grid = physical_voxel_grid(
            self.output_shape, affine, device=means.device, dtype=means.dtype
        )
        ones = torch.ones((count, 1), device=means.device, dtype=means.dtype)
        density = self.backend(means, grid, ones, inverse_covariances, scales)
        class_numerators = []
        fixed_labels = semantic_labels.detach()
        for label in ACDC_FOREGROUND_LABELS:
            indicator = (fixed_labels == label).to(dtype=means.dtype)[:, None]
            class_numerators.append(
                self.backend(means, grid, indicator, inverse_covariances, scales)
            )
        probabilities = torch.stack(class_numerators, dim=0) / (density + self.epsilon)
        coverage = -torch.expm1(-self.beta * density)
        foreground = probabilities.argmax(dim=0).to(torch.uint8) + 1
        hard_labels = torch.where(
            coverage >= self.background_coverage_threshold,
            foreground,
            torch.zeros_like(foreground),
        )
        if probabilities.shape != (3, *self.output_shape):
            raise RuntimeError("Semantic backend returned an unexpected output shape")
        if not torch.isfinite(probabilities).all().item():
            raise FloatingPointError("Non-finite semantic probabilities were produced")
        return SemanticRenderResult(probabilities, coverage, density, hard_labels)
