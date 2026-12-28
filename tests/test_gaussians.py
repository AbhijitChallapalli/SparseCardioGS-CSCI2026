def _synthetic_ed(count=128):
    import torch

    from sparsecardiogs.models.gaussians import CanonicalGaussians

    x, y, z = torch.meshgrid(torch.arange(10), torch.arange(9), torch.arange(8), indexing="ij")
    volume = x.float() + 2 * y.float() + 3 * z.float()
    mask = torch.zeros_like(x, dtype=torch.int64)
    mask[2:8, 2:7, 2:6] = 1
    mask[3:7, 3:6, 2:6] = 2
    mask[4:6, 4:5, 3:5] = 3
    affine = torch.diag(torch.tensor([1.5, 1.5, 3.15, 1.0]))
    return CanonicalGaussians.from_ed(volume, mask, affine, count=count, seed=7), volume, mask


def test_canonical_tensor_shapes_labels_and_support():
    import torch

    gaussians, _, mask = _synthetic_ed()

    assert gaussians.mu.shape == (128, 3)
    assert gaussians.log_scale.shape == (128, 3)
    assert gaussians.quaternion.shape == (128, 4)
    assert gaussians.intensity.shape == (128, 1)
    assert gaussians.semantic_label.shape == (128,)
    source = gaussians.source_voxel.long().unbind(-1)
    assert torch.equal(gaussians.semantic_label, mask[source])
    assert set(gaussians.semantic_label.tolist()) <= {1, 2, 3}


def test_scale_quaternion_and_covariance_are_valid():
    import torch

    gaussians, _, _ = _synthetic_ed()
    covariance = gaussians.covariance()

    assert torch.all(gaussians.scale > 0)
    assert torch.allclose(
        torch.linalg.vector_norm(gaussians.normalized_quaternion, dim=-1), torch.ones(128)
    )
    assert torch.allclose(covariance, covariance.transpose(-1, -2), atol=1e-6)
    assert torch.all(torch.linalg.eigvalsh(covariance) > 0)
    assert torch.allclose(covariance, torch.diag_embed(gaussians.scale.square()), atol=1e-6)


def test_identity_quaternion_produces_diagonal_anisotropic_covariance():
    import torch

    from sparsecardiogs.models.gaussians import CanonicalGaussians

    log_scale = torch.tensor([[0.0, 0.5, 1.0]]).expand(4, -1).clone()
    gaussians = CanonicalGaussians(
        mu=torch.arange(12, dtype=torch.float32).reshape(4, 3),
        log_scale=log_scale,
        quaternion=torch.tensor([[1.0, 0, 0, 0]]).expand(4, -1).clone(),
        intensity=torch.zeros(4, 1),
        semantic_label=torch.ones(4, dtype=torch.int64),
        source_voxel=torch.zeros(4, 3),
    )

    expected = torch.diag_embed(log_scale.exp().square())
    assert torch.allclose(gaussians.covariance(), expected)


def test_trilinear_intensity_matches_linear_synthetic_volume():
    import torch

    gaussians, _, _ = _synthetic_ed()
    voxel = gaussians.source_voxel
    # Initialization jitter is not exposed; recover its physical coordinate through the affine.
    sampled_voxel = gaussians.mu / torch.tensor([1.5, 1.5, 3.15])
    expected = sampled_voxel[:, 0] + 2 * sampled_voxel[:, 1] + 3 * sampled_voxel[:, 2]

    assert torch.all((sampled_voxel - voxel).abs() <= 0.45001)
    assert torch.allclose(gaussians.intensity[:, 0], expected, atol=2e-5)
