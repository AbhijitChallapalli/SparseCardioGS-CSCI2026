def _renderer(shape=(9, 9, 9), **kwargs):
    from sparsecardiogs.render import CoverageAwareVolumeRenderer, TorchVolumetricBackend

    return CoverageAwareVolumeRenderer(
        TorchVolumetricBackend(voxel_chunk_size=256, gaussian_chunk_size=8),
        output_shape=shape,
        epsilon=kwargs.pop("epsilon", 1e-8),
        beta=kwargs.pop("beta", 2.0),
        **kwargs,
    )


def _identity_quaternions(count):
    import torch

    return torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(count, -1).clone()


def test_single_centered_gaussian_is_symmetric():
    import torch

    renderer = _renderer()
    result = renderer(
        torch.tensor([[4.0, 4.0, 4.0]]),
        torch.tensor([[1.5, 1.5, 1.5]]),
        _identity_quaternions(1),
        torch.tensor([[0.7]]),
    )

    assert result.volume.shape == (9, 9, 9)
    for dimension in range(3):
        assert torch.allclose(result.volume, result.volume.flip(dimension), atol=1e-6)


def test_moving_gaussian_moves_peak_response():
    import torch

    renderer = _renderer()
    scale = torch.tensor([[0.8, 0.8, 0.8]])
    intensity = torch.tensor([[1.0]])
    first = renderer(
        torch.tensor([[2.0, 4.0, 4.0]]), scale, _identity_quaternions(1), intensity
    ).volume
    second = renderer(
        torch.tensor([[6.0, 4.0, 4.0]]), scale, _identity_quaternions(1), intensity
    ).volume

    assert torch.unravel_index(first.argmax(), first.shape) == (torch.tensor(2),) * 1 + (
        torch.tensor(4),
        torch.tensor(4),
    )
    assert torch.unravel_index(second.argmax(), second.shape)[0].item() == 6


def test_duplicate_density_does_not_linearly_double_normalized_intensity():
    import torch

    renderer = _renderer(beta=2.0)
    one = renderer(
        torch.tensor([[4.0, 4.0, 4.0]]),
        torch.ones(1, 3),
        _identity_quaternions(1),
        torch.tensor([[0.8]]),
    ).volume[4, 4, 4]
    two = renderer(
        torch.tensor([[4.0, 4.0, 4.0], [4.0, 4.0, 4.0]]),
        torch.ones(2, 3),
        _identity_quaternions(2),
        torch.tensor([[0.8], [0.8]]),
    ).volume[4, 4, 4]

    assert two > one
    assert two < 2 * one


def test_zero_density_is_finite_and_default_shape_is_exact():
    import torch

    renderer = _renderer(shape=(128, 128, 32), epsilon=1e-6)
    result = renderer(
        torch.empty(0, 3),
        torch.empty(0, 3),
        torch.empty(0, 4),
        torch.empty(0, 1),
    )

    assert result.volume.shape == (128, 128, 32)
    assert torch.isfinite(result.volume).all()
    assert torch.count_nonzero(result.volume) == 0
    assert torch.count_nonzero(result.density) == 0


def test_gradients_reach_means_scales_and_intensities():
    import torch

    renderer = _renderer()
    means = torch.tensor([[3.2, 4.1, 3.7]], requires_grad=True)
    scales = torch.tensor([[1.1, 1.4, 1.8]], requires_grad=True)
    intensities = torch.tensor([[0.65]], requires_grad=True)
    result = renderer(means, scales, _identity_quaternions(1), intensities)
    result.volume.square().sum().backward()

    for parameter in (means, scales, intensities):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0


def test_normalized_and_unnormalized_ablation_modes():
    import torch

    renderer = _renderer(mode="normalized")
    arguments = (
        torch.tensor([[4.0, 4.0, 4.0]]),
        torch.ones(1, 3),
        _identity_quaternions(1),
        torch.tensor([[0.8]]),
    )
    normalized = renderer(*arguments)
    unnormalized = renderer(*arguments, mode="unnormalized")

    assert normalized.mode == "normalized"
    assert unnormalized.mode == "unnormalized"
    assert torch.equal(unnormalized.volume, unnormalized.numerator)
    assert not torch.allclose(normalized.volume, unnormalized.volume)


def test_upstream_adapter_is_invoked_twice_without_changing_callable():
    import torch

    from sparsecardiogs.render import CoverageAwareVolumeRenderer, Dyna3DGRVolumetricBackend

    calls = []

    def fake_compute(centers, grid, intensities, inverse_covariances, scales, output):
        calls.append((centers, grid, intensities, inverse_covariances, scales))
        return output + intensities.sum()

    renderer = CoverageAwareVolumeRenderer(
        Dyna3DGRVolumetricBackend(fake_compute), output_shape=(3, 4, 5)
    )
    renderer(
        torch.tensor([[1.0, 1.0, 1.0]]),
        torch.ones(1, 3),
        _identity_quaternions(1),
        torch.tensor([[0.4]]),
    )

    assert len(calls) == 2
    assert calls[0][1].shape == (1, 3, 4, 5, 1, 3)
    assert torch.equal(calls[1][2], torch.ones(1, 1))


def test_benchmark_hook_returns_positive_throughput():
    import torch

    from sparsecardiogs.render import benchmark_renderer

    renderer = _renderer(shape=(3, 3, 3))
    result = benchmark_renderer(
        renderer,
        torch.tensor([[1.0, 1.0, 1.0]]),
        torch.ones(1, 3),
        _identity_quaternions(1),
        torch.ones(1, 1),
        iterations=1,
        warmup=0,
    )

    assert result.iterations == 1
    assert result.mean_seconds > 0
    assert result.voxels_per_second > 0


def test_reference_cutoff_is_opt_in_and_preserves_the_historical_default():
    import torch

    from sparsecardiogs.render import TorchVolumetricBackend, physical_voxel_grid

    grid = physical_voxel_grid((9, 9, 9), None, device=torch.device("cpu"), dtype=torch.float32)
    means = torch.tensor([[4.0, 4.0, 4.0]])
    inverse_covariances = torch.eye(3).unsqueeze(0)
    intensities = torch.ones(1, 1)
    scales = torch.ones(1, 3)

    historical = TorchVolumetricBackend(voxel_chunk_size=128, gaussian_chunk_size=1)(
        means, grid, intensities, inverse_covariances, scales
    )
    cutoff = TorchVolumetricBackend(voxel_chunk_size=128, gaussian_chunk_size=1, support_sigma=3.0)(
        means, grid, intensities, inverse_covariances, scales
    )

    assert historical[0, 0, 0] > 0
    assert cutoff[0, 0, 0] == 0
    assert cutoff[4, 4, 4] == historical[4, 4, 4]


def test_fused_backend_is_used_for_numerator_and_density_when_available():
    import torch
    from torch import nn

    from sparsecardiogs.render import CoverageAwareVolumeRenderer

    class FusedBackend(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def render_numerator_density(
            self, means, grid, intensities, inverse_covariances, scales, *, affine
        ):
            del means, intensities, inverse_covariances, scales, affine
            self.calls += 1
            return torch.ones(grid.shape[:-1]), torch.full(grid.shape[:-1], 2.0)

        def forward(self, *args):
            raise AssertionError("fused coverage rendering must not call the single-field path")

    backend = FusedBackend()
    renderer = CoverageAwareVolumeRenderer(backend, output_shape=(3, 3, 3))
    result = renderer(
        torch.tensor([[1.0, 1.0, 1.0]]),
        torch.ones(1, 3),
        _identity_quaternions(1),
        torch.ones(1, 1),
    )

    assert backend.calls == 1
    assert torch.all(result.density == 2.0)
