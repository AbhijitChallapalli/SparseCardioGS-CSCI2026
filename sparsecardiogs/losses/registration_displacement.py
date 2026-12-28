"""Frozen observed-registration pseudo-displacement supervision."""

from __future__ import annotations

import torch.nn.functional as functional
from torch import Tensor


def registration_displacement_loss(
    predicted_displacement_mm: Tensor,
    target_displacement_mm: Tensor,
    *,
    beta_mm: float = 1.0,
) -> Tensor:
    """Mean component-wise Smooth L1 pseudo-displacement error in physical millimetres."""

    if beta_mm <= 0:
        raise ValueError("Smooth L1 beta_mm must be positive")
    if predicted_displacement_mm.shape != target_displacement_mm.shape:
        raise ValueError("Predicted and registration displacement shapes must match")
    return functional.smooth_l1_loss(
        predicted_displacement_mm, target_displacement_mm.detach(), beta=beta_mm
    )


__all__ = ["registration_displacement_loss"]

