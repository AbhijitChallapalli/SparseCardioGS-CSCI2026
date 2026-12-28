"""Numerical CUDA checks for the optional sparse production renderer."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.cuda


def _require_cuda_extension():
    from sparsecardiogs.render.cuda import extension_status

    status = extension_status()
    if not status.usable:
        pytest.skip("Sparse CUDA extension unavailable: " + " ".join(status.reasons))
    from sparsecardiogs.render import SparseCudaVolumetricBackend

    try:
        return SparseCudaVolumetricBackend.from_compiled()
    except RuntimeError as error:
        pytest.skip("Sparse CUDA extension could not be compiled/loaded: " + str(error))


def _quaternion(values, *, device, requires_grad=False):
    import torch

    return torch.tensor(values, device=device, dtype=torch.float32, requires_grad=requires_grad)


@pytest.mark.parametrize(
    "means,scales,quaternions",
    [
        ([[4.0, 4.0, 4.0]], [[1.0, 1.0, 1.0]], [[1.0, 0.0, 0.0, 0.0]]),
        ([[3.3, 4.5, 2.4]], [[0.7, 1.4, 2.0]], [[1.0, 0.0, 0.0, 0.0]]),
        ([[4.0, 4.0, 4.0]], [[0.8, 1.6, 1.2]], [[0.9239, 0.0, 0.0, 0.3827]]),
    ],
    ids=("isotropic", "anisotropic", "rotated"),
)
def test_sparse_cuda_matches_cutoff_reference(means, scales, quaternions):
    import torch

    from sparsecardiogs.render import CoverageAwareVolumeRenderer, TorchVolumetricBackend

    backend = _require_cuda_extension()
    device = torch.device("cuda")
    sparse = CoverageAwareVolumeRenderer(backend, output_shape=(9, 10, 8), support_sigma=3.0)
    reference = CoverageAwareVolumeRenderer(
        TorchVolumetricBackend(voxel_chunk_size=720, gaussian_chunk_size=8, support_sigma=3.0),
        output_shape=(9, 10, 8),
    )
    arguments = (
        torch.tensor(means, device=device),
        torch.tensor(scales, device=device),
        _quaternion(quaternions, device=device),
        torch.tensor([[0.2 + 0.5 * index] for index in range(len(means))], device=device),
    )
    cuda_result = sparse(*arguments)
    reference_result = reference(*(value.cpu() for value in arguments))

    for field in ("numerator", "density", "volume"):
        assert torch.allclose(
            getattr(cuda_result, field).cpu(),
            getattr(reference_result, field),
            atol=2e-5,
            rtol=2e-4,
        )


def test_sparse_cuda_matches_reference_on_nontrivial_physical_affine():
    import torch

    from sparsecardiogs.render import CoverageAwareVolumeRenderer, TorchVolumetricBackend

    backend = _require_cuda_extension()
    device = torch.device("cuda")
    affine = torch.tensor(
        [
            [-1.5, 0.0, 0.0, 95.25],
            [0.0, 1.5, 0.0, -95.25],
            [0.0, 0.0, 3.15, -48.825],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    voxel_means = torch.tensor([[2.3, 3.1, 1.4], [5.0, 4.0, 2.0]])
    homogeneous = torch.cat((voxel_means, torch.ones(2, 1)), dim=-1)
    means = (homogeneous @ affine.T)[:, :3]
    scales = torch.tensor([[1.2, 1.7, 2.5], [0.8, 1.1, 1.9]])
    quaternions = _quaternion([[1.0, 0.0, 0.0, 0.0], [0.9239, 0.0, 0.0, 0.3827]], device=device)
    intensities = torch.tensor([[0.25], [0.8]])
    sparse = CoverageAwareVolumeRenderer(backend, output_shape=(8, 7, 5), support_sigma=3.0)
    reference = CoverageAwareVolumeRenderer(
        TorchVolumetricBackend(voxel_chunk_size=280, gaussian_chunk_size=2, support_sigma=3.0),
        output_shape=(8, 7, 5),
        support_sigma=3.0,
    )

    cuda_result = sparse(
        means.to(device),
        scales.to(device),
        quaternions,
        intensities.to(device),
        affine=affine.to(device),
    )
    reference_result = reference(means, scales, quaternions.cpu(), intensities, affine=affine)
    for field in ("numerator", "density", "volume"):
        assert torch.allclose(
            getattr(cuda_result, field).cpu(),
            getattr(reference_result, field),
            atol=2e-5,
            rtol=2e-4,
        )


def test_sparse_cuda_handles_overlap_boundary_and_near_zero_density():
    import torch

    from sparsecardiogs.render import CoverageAwareVolumeRenderer, TorchVolumetricBackend

    backend = _require_cuda_extension()
    device = torch.device("cuda")
    sparse = CoverageAwareVolumeRenderer(backend, output_shape=(8, 8, 8), support_sigma=3.0)
    reference = CoverageAwareVolumeRenderer(
        TorchVolumetricBackend(voxel_chunk_size=512, gaussian_chunk_size=4, support_sigma=3.0),
        output_shape=(8, 8, 8),
    )
    arguments = (
        torch.tensor([[0.1, 0.1, 0.1], [0.4, 0.2, 0.5], [20.0, 20.0, 20.0]], device=device),
        torch.tensor([[0.9, 1.4, 0.7], [1.1, 0.8, 1.2], [0.1, 0.1, 0.1]], device=device),
        _quaternion(
            [[1.0, 0.0, 0.0, 0.0], [0.9239, 0.0, 0.0, 0.3827], [1.0, 0.0, 0.0, 0.0]],
            device=device,
        ),
        torch.tensor([[0.7], [0.3], [1.0]], device=device),
    )
    cuda_result = sparse(*arguments)
    reference_result = reference(*(value.cpu() for value in arguments))

    assert torch.isfinite(cuda_result.volume).all()
    assert cuda_result.density[-1, -1, -1] < 1e-6
    assert torch.allclose(cuda_result.volume.cpu(), reference_result.volume, atol=2e-5, rtol=2e-4)


def test_sparse_cuda_gradients_match_cutoff_reference_and_use_no_global_matrix():
    import torch

    from sparsecardiogs.render import CoverageAwareVolumeRenderer, TorchVolumetricBackend

    backend = _require_cuda_extension()
    assert backend.uses_global_dense_matrix is False
    device = torch.device("cuda")
    sparse = CoverageAwareVolumeRenderer(backend, output_shape=(8, 8, 8), support_sigma=3.0)
    reference = CoverageAwareVolumeRenderer(
        TorchVolumetricBackend(voxel_chunk_size=512, gaussian_chunk_size=2, support_sigma=3.0),
        output_shape=(8, 8, 8),
    )
    values = {
        "means": torch.tensor([[3.4, 4.2, 3.7]], device=device, requires_grad=True),
        "scales": torch.tensor([[1.1, 0.9, 1.3]], device=device, requires_grad=True),
        "quaternions": _quaternion([[0.9239, 0.0, 0.0, 0.3827]], device=device, requires_grad=True),
        "intensities": torch.tensor([[0.6]], device=device, requires_grad=True),
    }
    cuda_loss = sparse(*values.values()).volume.square().mean()
    cuda_loss.backward()
    cuda_gradients = {key: value.grad.detach().cpu().clone() for key, value in values.items()}

    reference_values = {
        key: value.detach().cpu().clone().requires_grad_() for key, value in values.items()
    }
    reference_loss = reference(*reference_values.values()).volume.square().mean()
    reference_loss.backward()
    for key, value in values.items():
        assert value.grad is not None and torch.isfinite(value.grad).all()
        assert torch.allclose(cuda_gradients[key], reference_values[key].grad, atol=4e-5, rtol=5e-3)


def test_sparse_cuda_backward_reaches_inverse_covariance_and_motion_mlp():
    import torch

    from sparsecardiogs.models import CanonicalGaussians, PeriodicGaussianDeformation
    from sparsecardiogs.render import SparseCudaVolumetricBackend, physical_voxel_grid

    backend = _require_cuda_extension()
    assert isinstance(backend, SparseCudaVolumetricBackend)
    device = torch.device("cuda")
    grid = physical_voxel_grid((8, 8, 8), None, device=device, dtype=torch.float32)
    means = torch.tensor([[3.4, 3.8, 4.1]], device=device, requires_grad=True)
    intensities = torch.tensor([[0.6]], device=device, requires_grad=True)
    inverse_covariances = torch.eye(3, device=device).unsqueeze(0).requires_grad_()
    numerator, density = backend.render_numerator_density(
        means,
        grid,
        intensities,
        inverse_covariances,
        torch.ones(1, 3, device=device),
    )
    (numerator.square().mean() + density.mean()).backward()
    for parameter in (means, intensities, inverse_covariances):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0

    count = 12
    canonical_means = torch.stack(
        (
            torch.linspace(2.0, 5.0, count, device=device),
            torch.full((count,), 3.5, device=device),
            torch.full((count,), 3.5, device=device),
        ),
        dim=-1,
    )
    canonical = CanonicalGaussians(
        mu=canonical_means,
        log_scale=torch.zeros((count, 3), device=device),
        quaternion=_quaternion([[1.0, 0.0, 0.0, 0.0]] * count, device=device),
        intensity=torch.full((count, 1), 0.5, device=device),
        semantic_label=torch.ones(count, device=device, dtype=torch.long),
        source_voxel=canonical_means,
    )
    deformation = PeriodicGaussianDeformation(
        canonical,
        node_count=count,
        neighbors=8,
        time_frequencies=6,
        hidden_dimension=128,
    ).to(device)
    with torch.no_grad():
        deformation.motion_mlp.output.weight.fill_(1e-3)
    dynamic = deformation(torch.tensor(0.25, device=device))
    numerator, density = backend.render_numerator_density(
        dynamic.mu,
        grid,
        dynamic.intensity,
        torch.eye(3, device=device).expand(count, -1, -1).contiguous(),
        dynamic.scale,
    )
    (numerator.mean() + density.mean()).backward()
    assert deformation.motion_mlp.output.weight.grad is not None
    assert torch.isfinite(deformation.motion_mlp.output.weight.grad).all()
    assert torch.count_nonzero(deformation.motion_mlp.output.weight.grad) > 0
    assert deformation.control_nodes.grad is not None
    assert torch.isfinite(deformation.control_nodes.grad).all()


def test_sparse_cuda_backward_reaches_node_fourier_coefficients():
    import torch

    from sparsecardiogs.models import CanonicalGaussians, PeriodicGaussianDeformation
    from sparsecardiogs.render import CoverageAwareVolumeRenderer

    backend = _require_cuda_extension()
    device = torch.device("cuda")
    count = 12
    canonical_means = torch.stack(
        (
            torch.linspace(2.0, 5.0, count, device=device),
            torch.linspace(2.5, 4.5, count, device=device),
            torch.full((count,), 3.5, device=device),
        ),
        dim=-1,
    )
    canonical = CanonicalGaussians(
        mu=canonical_means,
        log_scale=torch.zeros((count, 3), device=device),
        quaternion=_quaternion([[1.0, 0.0, 0.0, 0.0]] * count, device=device),
        intensity=torch.linspace(0.2, 0.8, count, device=device)[:, None],
        semantic_label=torch.ones(count, device=device, dtype=torch.long),
        source_voxel=canonical_means,
    )
    deformation = PeriodicGaussianDeformation(
        canonical,
        node_count=count,
        neighbors=8,
        time_frequencies=6,
        hidden_dimension=32,
        scale_mode="volume_preserving",
        translation_mode="node_fourier",
    ).to(device)
    renderer = CoverageAwareVolumeRenderer(backend, output_shape=(8, 8, 8), support_sigma=3.0)
    dynamic = deformation(torch.tensor(0.17, device=device))
    output = renderer(
        dynamic.mu,
        dynamic.scale,
        dynamic.quaternion,
        dynamic.intensity,
    ).volume
    output.square().mean().backward()

    for coefficients in (
        deformation.fourier_sine_coefficients,
        deformation.fourier_cosine_coefficients,
    ):
        assert coefficients.grad is not None
        assert torch.isfinite(coefficients.grad).all()
        assert torch.count_nonzero(coefficients.grad) > 0


def test_sparse_cuda_translation_auxiliary_preserves_motion_only_gradient_scope():
    import numpy as np
    import torch

    from sparsecardiogs.data import ObservedPhaseDataset, create_phase_protocol
    from sparsecardiogs.losses import (
        FeatureCorrespondenceConfig,
        FrozenFeatureCorrespondence,
        local_normalized_cross_correlation_loss,
    )
    from sparsecardiogs.models import (
        CanonicalGaussians,
        ObservedFeatureEncoder3D,
        PeriodicGaussianDeformation,
    )
    from sparsecardiogs.render import CoverageAwareVolumeRenderer
    from sparsecardiogs.translation_auxiliary import (
        translation_only_auxiliary_loss,
        translation_only_auxiliary_render,
    )

    backend = _require_cuda_extension()
    device = torch.device("cuda")
    count = 12
    canonical_means = torch.stack(
        (
            torch.linspace(2.0, 5.0, count, device=device),
            torch.linspace(2.5, 4.5, count, device=device),
            torch.full((count,), 3.5, device=device),
        ),
        dim=-1,
    )
    canonical = CanonicalGaussians(
        mu=canonical_means,
        log_scale=torch.zeros((count, 3), device=device),
        quaternion=_quaternion([[1.0, 0.0, 0.0, 0.0]] * count, device=device),
        intensity=torch.linspace(0.2, 0.8, count, device=device)[:, None],
        semantic_label=torch.ones(count, device=device, dtype=torch.long),
        source_voxel=canonical_means,
    )
    deformation = PeriodicGaussianDeformation(
        canonical,
        node_count=count,
        neighbors=8,
        time_frequencies=6,
        hidden_dimension=32,
        scale_mode="volume_preserving",
        translation_mode="node_fourier",
    ).to(device)
    renderer = CoverageAwareVolumeRenderer(backend, output_shape=(8, 8, 8), support_sigma=3.0)
    with torch.no_grad():
        target = renderer(
            canonical.mu + torch.tensor([0.4, -0.2, 0.1], device=device),
            canonical.scale,
            canonical.normalized_quaternion,
            canonical.intensity,
        ).volume.cpu().numpy()
    cine = np.repeat(target[..., None], 8, axis=-1).astype(np.float32)
    protocol = create_phase_protocol(8, 0, 4, 4, unseen_es=True, seed=23)
    observed = ObservedPhaseDataset(cine, protocol)
    index = next(value for value in observed.normalized_indices if value != 0)
    loss = translation_only_auxiliary_loss(
        deformation,
        renderer,
        torch.tensor(index / protocol.total_frames, device=device),
        observed[index],
        observed,
        roi_mask=torch.ones((8, 8, 8), device=device),
        render_affine=torch.eye(4, device=device),
    ).total
    loss.backward()

    for coefficients in (
        deformation.fourier_sine_coefficients,
        deformation.fourier_cosine_coefficients,
    ):
        assert coefficients.grad is not None
        assert torch.isfinite(coefficients.grad).all()
        assert torch.count_nonzero(coefficients.grad) > 0
    assert deformation.control_nodes.grad is not None
    assert torch.count_nonzero(deformation.control_nodes.grad) > 0
    assert all(parameter.grad is None for parameter in deformation.motion_mlp.parameters())
    assert canonical.mu.grad is None
    assert canonical.log_scale.grad is None
    assert canonical.intensity.grad is None
    assert canonical.quaternion.grad is None

    correspondence_prediction = translation_only_auxiliary_render(
        deformation,
        renderer,
        torch.tensor(index / protocol.total_frames, device=device),
        render_affine=torch.eye(4, device=device),
    )
    correspondence = local_normalized_cross_correlation_loss(
        correspondence_prediction,
        observed[index],
        observed,
        roi_mask=torch.ones((8, 8, 8), device=device),
        window_size=(3, 3, 3),
    ).total
    dynamic_scale_parameters = tuple(deformation.motion_mlp.parameters())
    parameters = (
        deformation.fourier_sine_coefficients,
        deformation.fourier_cosine_coefficients,
        deformation.control_nodes,
        deformation.log_radius,
        *dynamic_scale_parameters,
        canonical.mu,
        canonical.log_scale,
        canonical.intensity,
        canonical.quaternion,
    )
    gradients = torch.autograd.grad(correspondence, parameters, allow_unused=True)
    assert all(gradient is not None for gradient in gradients[:4])
    assert all(torch.isfinite(gradient).all() for gradient in gradients[:4])
    assert torch.count_nonzero(gradients[0]) + torch.count_nonzero(gradients[1]) > 0
    assert all(gradient is None for gradient in gradients[4:])

    feature_prediction = translation_only_auxiliary_render(
        deformation,
        renderer,
        torch.tensor(index / protocol.total_frames, device=device),
        render_affine=torch.eye(4, device=device),
    )
    feature_config = FeatureCorrespondenceConfig(
        enabled=True, encoder_artifact="/synthetic/cuda-feature"
    )
    feature_module = FrozenFeatureCorrespondence(
        ObservedFeatureEncoder3D().to(device),
        feature_config,
        {"artifact_hash": "synthetic-cuda-feature"},
    )
    feature_loss = feature_module.loss(
        feature_prediction,
        observed[index],
        observed,
        roi_mask=torch.ones((8, 8, 8), device=device),
    ).total
    feature_gradients = torch.autograd.grad(feature_loss, parameters, allow_unused=True)
    assert all(gradient is not None for gradient in feature_gradients[:4])
    assert all(torch.isfinite(gradient).all() for gradient in feature_gradients[:4])
    assert torch.count_nonzero(feature_gradients[0]) + torch.count_nonzero(
        feature_gradients[1]
    ) > 0
    assert all(gradient is None for gradient in feature_gradients[4:])
    assert all(parameter.grad is None for parameter in feature_module.encoder.parameters())
