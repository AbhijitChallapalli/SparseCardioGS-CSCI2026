def _renderer(shape=(5, 5, 5)):
    from sparsecardiogs.render import SemanticVolumeRenderer, TorchVolumetricBackend

    return SemanticVolumeRenderer(
        TorchVolumetricBackend(voxel_chunk_size=128, gaussian_chunk_size=8),
        output_shape=shape,
        beta=10.0,
        background_coverage_threshold=0.5,
    )


def _quaternions(count):
    import torch

    return torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(count, -1).clone()


def test_canonical_labels_reconstruct_synthetic_initialization_mask():
    import torch

    expected = torch.zeros((5, 5, 5), dtype=torch.uint8)
    centers = torch.tensor([[1.0, 2.0, 2.0], [2.0, 2.0, 2.0], [3.0, 2.0, 2.0]])
    labels = torch.tensor([1, 2, 3], dtype=torch.int64)
    expected[1, 2, 2], expected[2, 2, 2], expected[3, 2, 2] = 1, 2, 3

    result = _renderer()(centers, torch.full((3, 3), 0.15), _quaternions(3), labels)

    assert torch.equal(result.hard_labels, expected)
    assert set(result.hard_labels.unique().tolist()) == {0, 1, 2, 3}


def test_probabilities_are_finite_bounded_and_labels_are_fixed():
    import torch

    labels = torch.tensor([1, 2, 3], dtype=torch.int64)
    result = _renderer()(
        torch.tensor([[1.0, 2.0, 2.0], [2.0, 2.0, 2.0], [3.0, 2.0, 2.0]]),
        torch.ones(3, 3),
        _quaternions(3),
        labels,
    )

    assert labels.requires_grad is False
    assert torch.isfinite(result.probabilities).all()
    assert torch.all(result.probabilities >= 0)
    assert torch.all(result.probabilities <= 1 + 1e-6)
    assert torch.all(result.probabilities.sum(dim=0) <= 1 + 1e-6)


def test_moving_labeled_gaussian_moves_semantic_contribution():
    import torch

    renderer = _renderer()
    labels = torch.tensor([3], dtype=torch.int64)
    scale = torch.full((1, 3), 0.3)
    first = renderer(torch.tensor([[1.0, 2.0, 2.0]]), scale, _quaternions(1), labels)
    second = renderer(torch.tensor([[3.0, 2.0, 2.0]]), scale, _quaternions(1), labels)

    assert first.hard_labels[1, 2, 2] == 3
    assert first.hard_labels[3, 2, 2] == 0
    assert second.hard_labels[1, 2, 2] == 0
    assert second.hard_labels[3, 2, 2] == 3
