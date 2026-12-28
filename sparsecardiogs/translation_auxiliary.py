"""Observed-only translation-only auxiliary reconstruction helper."""

from __future__ import annotations

from torch import Tensor

from sparsecardiogs.data.phases import ObservedPhaseDataset, PhaseSample
from sparsecardiogs.losses.objective import ReconstructionLoss, reconstruction_loss
from sparsecardiogs.models.motion import PeriodicGaussianDeformation
from sparsecardiogs.render.volumetric import CoverageAwareVolumeRenderer


def translation_only_auxiliary_render(
    deformation: PeriodicGaussianDeformation,
    renderer: CoverageAwareVolumeRenderer,
    time: Tensor,
    *,
    render_affine: Tensor | None,
) -> Tensor:
    """Render detached canonical appearance once with live node-Fourier motion."""

    auxiliary = deformation.translation_only_auxiliary(time)
    return renderer(
        auxiliary.mu,
        auxiliary.scale,
        auxiliary.quaternion,
        auxiliary.intensity,
        affine=render_affine,
    ).volume


def translation_only_auxiliary_loss(
    deformation: PeriodicGaussianDeformation,
    renderer: CoverageAwareVolumeRenderer,
    time: Tensor,
    target: PhaseSample,
    observed_dataset: ObservedPhaseDataset,
    *,
    roi_mask: Tensor | None,
    render_affine: Tensor | None,
) -> ReconstructionLoss:
    """Render detached canonical appearance with live motion and authenticate the target."""

    prediction = translation_only_auxiliary_render(
        deformation,
        renderer,
        time,
        render_affine=render_affine,
    )
    return reconstruction_loss(
        prediction,
        target,
        observed_dataset,
        roi_mask=roi_mask,
    )
