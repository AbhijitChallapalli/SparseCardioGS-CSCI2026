def _canonical(count=48):
    import torch

    from sparsecardiogs.models.gaussians import CanonicalGaussians

    generator = torch.Generator().manual_seed(11)
    mu = torch.rand((count, 3), generator=generator) * 10
    return CanonicalGaussians(
        mu=mu,
        log_scale=torch.zeros(count, 3),
        quaternion=torch.tensor([[1.0, 0, 0, 0]]).expand(count, -1).clone(),
        intensity=torch.rand((count, 1), generator=generator),
        semantic_label=torch.arange(count) % 3 + 1,
        source_voxel=mu.clone(),
    )


def _motion(
    scale_mode="unconstrained",
    translation_mode="shared_mlp",
    node_embedding_dim=8,
):
    from sparsecardiogs.models.motion import PeriodicGaussianDeformation

    return PeriodicGaussianDeformation(
        _canonical(),
        node_count=16,
        neighbors=8,
        time_frequencies=6,
        hidden_dimension=32,
        scale_mode=scale_mode,
        translation_mode=translation_mode,
        node_embedding_dim=node_embedding_dim,
        node_embedding_seed=19,
    )


def _nonzero_motion(scale_mode):
    import torch

    motion = _motion(scale_mode)
    with torch.no_grad():
        values = torch.linspace(
            -0.02,
            0.03,
            motion.motion_mlp.output.weight.numel(),
        ).reshape_as(motion.motion_mlp.output.weight)
        motion.motion_mlp.output.weight.copy_(values)
    return motion


def _nonzero_global_local(scale_mode="volume_preserving"):
    import torch

    motion = _motion(scale_mode, "global_local_residual")
    with torch.no_grad():
        motion.motion_mlp.output.weight.copy_(
            torch.linspace(-0.02, 0.03, motion.motion_mlp.output.weight.numel()).reshape_as(
                motion.motion_mlp.output.weight
            )
        )
        motion.global_motion_mlp.output.weight.copy_(
            torch.linspace(-0.01, 0.02, motion.global_motion_mlp.output.weight.numel()).reshape_as(
                motion.global_motion_mlp.output.weight
            )
        )
    return motion


def _nonzero_node_fourier(scale_mode="volume_preserving"):
    import torch

    motion = _motion(scale_mode, "node_fourier")
    with torch.no_grad():
        motion.fourier_sine_coefficients.copy_(
            torch.linspace(
                -0.3,
                0.4,
                motion.fourier_sine_coefficients.numel(),
            ).reshape_as(motion.fourier_sine_coefficients)
        )
        motion.fourier_cosine_coefficients.copy_(
            torch.linspace(
                0.2,
                -0.25,
                motion.fourier_cosine_coefficients.numel(),
            ).reshape_as(motion.fourier_cosine_coefficients)
        )
    return motion


def test_node_count_must_exceed_neighbor_count_for_radius_estimation():
    import pytest

    from sparsecardiogs.models.motion import PeriodicGaussianDeformation

    with pytest.raises(ValueError, match="node_count must be greater than neighbors"):
        PeriodicGaussianDeformation(_canonical(), node_count=8, neighbors=8)


def test_invalid_scale_mode_is_rejected():
    import pytest

    with pytest.raises(ValueError, match="scale_mode"):
        _motion("not_a_mode")


def test_invalid_translation_mode_and_embedding_dimension_are_rejected():
    import pytest

    with pytest.raises(ValueError, match="translation_mode"):
        _motion(translation_mode="not_a_mode")
    with pytest.raises(ValueError, match="node_embedding_dim"):
        _motion(translation_mode="global_local_residual", node_embedding_dim=0)


def test_periodic_encoding_and_ed_anchoring():
    import torch

    from sparsecardiogs.models.motion import PeriodicTimeEncoding

    encoding = PeriodicTimeEncoding(6)
    assert torch.allclose(encoding(torch.tensor(0.0)), encoding(torch.tensor(1.0)), atol=1e-7)

    motion = _motion()
    assert torch.allclose(motion.node_delta(torch.tensor(0.0)), torch.zeros(16, 6))
    assert torch.allclose(motion.node_delta(torch.tensor(1.0)), torch.zeros(16, 6))


def test_zero_final_layer_neighbors_and_weights():
    import torch

    motion = _motion()

    assert torch.count_nonzero(motion.motion_mlp.output.weight) == 0
    assert torch.count_nonzero(motion.motion_mlp.output.bias) == 0
    assert motion.neighbor_indices.shape == (48, 8)
    assert torch.allclose(motion.blend_weights().sum(-1), torch.ones(48), atol=1e-6)
    assert torch.count_nonzero(motion.node_delta(torch.tensor(0.37))) == 0


def test_dynamic_scales_positive_and_arbitrary_time_shapes():
    import torch

    motion = _motion()

    scalar = motion(torch.tensor(0.25))
    batched = motion(torch.tensor([[0.0, 0.25], [0.5, 1.0]]))
    assert scalar.mu.shape == (48, 3)
    assert scalar.scale.shape == (48, 3)
    assert batched.mu.shape == (2, 2, 48, 3)
    assert batched.semantic_label.shape == (2, 2, 48)
    assert torch.all(batched.scale > 0)
    assert torch.allclose(batched.mu[0, 0], motion.canonical.mu)
    assert torch.allclose(batched.mu[1, 1], motion.canonical.mu)


def test_backpropagation_reaches_motion_mlp():
    import torch

    motion = _motion()
    dynamic = motion(torch.tensor([0.2, 0.6]))
    loss = dynamic.mu.square().sum() + dynamic.log_scale.square().sum()
    loss.backward()

    gradient = motion.motion_mlp.output.weight.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient) > 0


def test_unconstrained_mode_exactly_matches_historical_six_channel_behavior():
    import torch

    motion = _nonzero_motion("unconstrained")
    time = torch.tensor(0.37)
    historical = motion._raw_node_motion(time) - motion._raw_node_motion(torch.zeros_like(time))

    assert torch.equal(motion.node_delta(time), historical)
    assert motion.motion_mlp.output.out_features == 6


def test_translation_only_disables_dynamic_scale_but_keeps_translation_and_canonical_scale():
    import torch

    from sparsecardiogs.losses import (
        myocardial_incompressibility_loss,
        scale_regularization_loss,
    )

    motion = _nonzero_motion("translation_only")
    dynamic = motion(torch.tensor(0.37))
    delta_log_scale = dynamic.log_scale - motion.canonical.log_scale

    assert torch.count_nonzero(motion.node_delta(torch.tensor(0.37))[..., 3:]) == 0
    assert torch.count_nonzero(delta_log_scale) == 0
    assert torch.equal(dynamic.scale, motion.canonical.scale)
    assert torch.equal((delta_log_scale.sum(dim=-1)).exp(), torch.ones(48))
    assert scale_regularization_loss(delta_log_scale).item() == 0
    assert (
        myocardial_incompressibility_loss(delta_log_scale, motion.canonical.semantic_label).item()
        == 0
    )

    loss = dynamic.mu.square().mean() + dynamic.scale.mean()
    loss.backward()
    output_gradient = motion.motion_mlp.output.weight.grad
    assert output_gradient is not None
    assert torch.count_nonzero(output_gradient[:3]) > 0
    assert torch.count_nonzero(output_gradient[3:]) == 0
    assert motion.canonical.log_scale.grad is not None
    assert torch.count_nonzero(motion.canonical.log_scale.grad) > 0


def test_volume_preserving_projection_survives_lbs_and_propagates_anisotropic_gradients():
    import torch

    from sparsecardiogs.losses import myocardial_incompressibility_loss

    motion = _nonzero_motion("volume_preserving")
    time = torch.tensor(0.41)
    node_delta = motion.node_delta(time)
    dynamic = motion(time)
    gaussian_delta = dynamic.log_scale - motion.canonical.log_scale

    assert torch.allclose(node_delta[..., 3:].sum(dim=-1), torch.zeros(16), atol=1e-7)
    assert torch.allclose(gaussian_delta.sum(dim=-1), torch.zeros(48), atol=2e-7)
    assert torch.allclose(gaussian_delta.sum(dim=-1).exp(), torch.ones(48), atol=2e-7)
    assert torch.count_nonzero(gaussian_delta) > 0
    assert torch.allclose(
        myocardial_incompressibility_loss(gaussian_delta, motion.canonical.semantic_label),
        torch.tensor(0.0),
        atol=1e-12,
    )

    loss = dynamic.mu.square().mean() + dynamic.log_scale[..., 0].square().mean()
    loss.backward()
    output_gradient = motion.motion_mlp.output.weight.grad
    assert output_gradient is not None
    assert torch.count_nonzero(output_gradient[:3]) > 0
    assert torch.count_nonzero(output_gradient[3:]) > 0


def test_shared_mlp_explicit_mode_reproduces_legacy_translation_exactly():
    import torch

    torch.manual_seed(101)
    implicit = _motion()
    torch.manual_seed(101)
    explicit = _motion(translation_mode="shared_mlp")
    time = torch.tensor([0.17, 0.63])

    assert implicit.translation_mode == "shared_mlp"
    assert implicit.node_embeddings is None
    assert implicit.global_motion_mlp is None
    assert implicit.state_dict().keys() == explicit.state_dict().keys()
    for name, value in implicit.state_dict().items():
        assert torch.equal(value, explicit.state_dict()[name])
    assert torch.equal(implicit.node_delta(time), explicit.node_delta(time))


def test_global_local_residual_is_ed_anchored_periodic_and_zero_mean():
    import torch

    motion = _nonzero_global_local()
    at_ed = motion.translation_components(torch.tensor(0.0))
    at_cycle = motion.translation_components(torch.tensor(1.0))
    active = motion.translation_components(torch.tensor([0.21, 0.57]))

    assert torch.equal(at_ed.global_translation, torch.zeros(3))
    assert torch.equal(at_ed.local_residual, torch.zeros(16, 3))
    assert torch.equal(at_ed.total_translation, torch.zeros(16, 3))
    assert torch.allclose(at_cycle.global_translation, at_ed.global_translation, atol=1e-7)
    assert torch.allclose(at_cycle.local_residual, at_ed.local_residual, atol=1e-7)
    assert torch.allclose(at_cycle.total_translation, at_ed.total_translation, atol=1e-7)
    assert torch.allclose(active.local_residual.mean(dim=-2), torch.zeros(2, 3), atol=1e-7)
    assert torch.allclose(motion.node_delta(torch.tensor(0.0)), torch.zeros(16, 6), atol=1e-7)


def test_node_embeddings_break_local_identity_without_initial_physical_motion():
    import torch

    initialized = _motion(translation_mode="global_local_residual")
    assert initialized.node_embeddings.shape == (16, 8)
    assert torch.unique(initialized.node_embeddings, dim=0).shape[0] == 16
    assert torch.equal(initialized.node_delta(torch.tensor(0.37)), torch.zeros(16, 6))

    active = _nonzero_global_local()
    local = active.translation_components(torch.tensor(0.37)).local_residual
    assert torch.unique(local.detach(), dim=0).shape[0] > 1


def test_node_embedding_initialization_is_seeded_without_consuming_global_rng():
    import torch

    torch.manual_seed(301)
    first = _motion(translation_mode="global_local_residual")
    torch.manual_seed(999)
    second = _motion(translation_mode="global_local_residual")

    assert torch.equal(first.node_embeddings, second.node_embeddings)


def test_pure_global_branch_cannot_leak_into_mean_centered_local_residual():
    import torch

    motion = _motion(translation_mode="global_local_residual")
    with torch.no_grad():
        motion.global_motion_mlp.output.weight.fill_(0.02)
    components = motion.translation_components(torch.tensor(0.37))

    assert torch.count_nonzero(components.global_translation) > 0
    assert torch.equal(components.local_residual, torch.zeros(16, 3))
    assert torch.allclose(
        components.total_translation,
        components.global_translation.expand_as(components.total_translation),
    )


def test_global_local_gradients_reach_both_branches_embeddings_and_earlier_layers():
    import torch

    motion = _nonzero_global_local()
    components = motion.translation_components(torch.tensor(0.37))
    loss = components.total_translation.square().mean()
    loss.backward()

    assert motion.global_motion_mlp.output.weight.grad is not None
    assert torch.count_nonzero(motion.global_motion_mlp.output.weight.grad) > 0
    assert motion.motion_mlp.output.weight.grad is not None
    assert torch.count_nonzero(motion.motion_mlp.output.weight.grad[:3]) > 0
    assert motion.node_embeddings.grad is not None
    assert torch.count_nonzero(motion.node_embeddings.grad) > 0
    assert motion.motion_mlp.hidden[0].weight.grad is not None
    assert torch.count_nonzero(motion.motion_mlp.hidden[0].weight.grad) > 0


def test_global_local_volume_preserving_scale_remains_zero_log_volume_after_lbs():
    import torch

    motion = _nonzero_global_local("volume_preserving")
    dynamic = motion(torch.tensor(0.41))
    delta = dynamic.log_scale - motion.canonical.log_scale

    assert torch.allclose(delta.sum(dim=-1), torch.zeros(48), atol=2e-7)
    assert torch.allclose(delta.sum(dim=-1).exp(), torch.ones(48), atol=2e-7)


def test_node_fourier_coefficients_are_independent_zero_initialized_parameters():
    import torch

    motion = _motion("volume_preserving", "node_fourier")

    assert motion.fourier_sine_coefficients.shape == (16, 6, 3)
    assert motion.fourier_cosine_coefficients.shape == (16, 6, 3)
    assert motion.node_embeddings is None
    assert motion.global_motion_mlp is None
    assert torch.count_nonzero(motion.fourier_sine_coefficients) == 0
    assert torch.count_nonzero(motion.fourier_cosine_coefficients) == 0
    assert torch.count_nonzero(motion.node_delta(torch.tensor(0.37))[..., :3]) == 0


def test_node_fourier_translation_is_independent_of_neural_translation_channels():
    import torch

    motion = _nonzero_node_fourier()
    before = motion.node_fourier_translation(torch.tensor(0.37)).detach().clone()
    with torch.no_grad():
        motion.motion_mlp.output.weight[:3].fill_(1000.0)
        motion.motion_mlp.output.bias[:3].fill_(-500.0)
    after = motion.translation_components(torch.tensor(0.37)).total_translation.detach()

    assert torch.equal(after, before)


def test_node_fourier_has_exact_anchor_and_periodicity_for_arbitrary_coefficients():
    import torch

    motion = _nonzero_node_fourier()
    at_ed = motion.node_fourier_translation(torch.tensor(0.0))
    integer_cycles = motion.node_fourier_translation(torch.tensor([-2.0, 1.0, 3.0]))
    phase = motion.node_fourier_translation(torch.tensor([0.17, 1.17, -0.83]))

    assert torch.equal(at_ed, torch.zeros(16, 3))
    assert torch.equal(integer_cycles, torch.zeros(3, 16, 3))
    assert torch.allclose(phase[0], phase[1], atol=1e-6)
    assert torch.allclose(phase[0], phase[2], atol=1e-6)


def test_node_fourier_coefficients_control_only_their_own_node_before_lbs():
    import torch

    motion = _motion("volume_preserving", "node_fourier")
    before = motion.node_fourier_translation(torch.tensor(0.25)).detach().clone()
    with torch.no_grad():
        motion.fourier_sine_coefficients[3, 0] = torch.tensor([2.0, -1.0, 0.5])
    after = motion.node_fourier_translation(torch.tensor(0.25)).detach()

    changed = torch.linalg.vector_norm(after - before, dim=-1) > 0
    assert changed.nonzero().flatten().tolist() == [3]
    assert torch.allclose(after[3], torch.tensor([2.0, -1.0, 0.5]), atol=1e-6)


def test_node_fourier_exactly_represents_different_node_directions():
    import torch

    motion = _motion("volume_preserving", "node_fourier")
    with torch.no_grad():
        motion.fourier_sine_coefficients[0, 0] = torch.tensor([1.5, 0.0, 0.0])
        motion.fourier_sine_coefficients[1, 0] = torch.tensor([0.0, -2.5, 0.0])
    translation = motion.node_fourier_translation(torch.tensor(0.25))

    assert torch.allclose(translation[0], torch.tensor([1.5, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(translation[1], torch.tensor([0.0, -2.5, 0.0]), atol=1e-6)
    assert torch.count_nonzero(translation[2:]) == 0


def test_node_fourier_translation_uses_existing_linear_blend_skinning_exactly():
    import torch

    motion = _motion("volume_preserving", "node_fourier")
    with torch.no_grad():
        motion.fourier_sine_coefficients[0, 0] = torch.tensor([1.0, 2.0, -1.0])
    time = torch.tensor(0.25)
    node_translation = motion.node_fourier_translation(time)
    weights = motion.blend_weights()
    expected = (
        weights[..., None] * node_translation[motion.neighbor_indices]
    ).sum(dim=-2)
    dynamic = motion(time)

    assert torch.allclose(dynamic.mu - motion.canonical.mu, expected, atol=1e-7)


def test_observed_image_loss_gradients_reach_node_fourier_sine_and_cosine_coefficients():
    import torch

    from sparsecardiogs.render import CoverageAwareVolumeRenderer, TorchVolumetricBackend

    motion = _motion("volume_preserving", "node_fourier")
    renderer = CoverageAwareVolumeRenderer(
        TorchVolumetricBackend(voxel_chunk_size=512, gaussian_chunk_size=16),
        output_shape=(12, 12, 12),
    )
    time = torch.tensor(0.17)
    dynamic = motion(time)
    prediction = renderer(
        dynamic.mu,
        dynamic.scale,
        dynamic.quaternion,
        dynamic.intensity,
    ).volume
    with torch.no_grad():
        target = renderer(
            motion.canonical.mu + torch.tensor([0.4, 0.0, 0.0]),
            motion.canonical.scale,
            motion.canonical.normalized_quaternion,
            motion.canonical.intensity,
        ).volume
    (prediction - target).square().mean().backward()

    for coefficients in (
        motion.fourier_sine_coefficients,
        motion.fourier_cosine_coefficients,
    ):
        assert coefficients.grad is not None
        assert torch.isfinite(coefficients.grad).all()
        assert torch.count_nonzero(coefficients.grad) > 0


def test_node_fourier_preserves_existing_volume_preserving_dynamic_scale():
    import torch

    motion = _motion("volume_preserving", "node_fourier")
    with torch.no_grad():
        motion.motion_mlp.output.weight.copy_(
            torch.linspace(-0.02, 0.03, motion.motion_mlp.output.weight.numel()).reshape_as(
                motion.motion_mlp.output.weight
            )
        )
    dynamic = motion(torch.tensor(0.41))
    delta = dynamic.log_scale - motion.canonical.log_scale

    assert torch.count_nonzero(delta) > 0
    assert torch.allclose(delta.sum(dim=-1), torch.zeros(48), atol=2e-7)
    assert torch.all(dynamic.scale > 0)


def _render_state(motion, state, *, affine=None):
    from sparsecardiogs.render import CoverageAwareVolumeRenderer, TorchVolumetricBackend

    renderer = CoverageAwareVolumeRenderer(
        TorchVolumetricBackend(voxel_chunk_size=512, gaussian_chunk_size=16),
        output_shape=(12, 12, 12),
    )
    return renderer(
        state.mu,
        state.scale,
        state.quaternion,
        state.intensity,
        affine=affine,
    ).volume


def test_translation_auxiliary_matches_primary_at_ed() -> None:
    import torch

    motion = _nonzero_node_fourier()
    time = torch.tensor(0.0)
    primary = motion(time)
    auxiliary = motion.translation_only_auxiliary(time)

    assert torch.equal(primary.mu, auxiliary.mu)
    assert torch.equal(primary.scale, auxiliary.scale)
    assert torch.equal(_render_state(motion, primary), _render_state(motion, auxiliary))


def test_dynamic_scale_only_changes_primary_but_not_translation_auxiliary() -> None:
    import torch

    motion = _motion("volume_preserving", "node_fourier")
    with torch.no_grad():
        motion.motion_mlp.output.weight.copy_(
            torch.linspace(-0.2, 0.3, motion.motion_mlp.output.weight.numel()).reshape_as(
                motion.motion_mlp.output.weight
            )
        )
    time = torch.tensor(0.37)
    primary = motion(time)
    auxiliary_before = motion.translation_only_auxiliary(time)
    with torch.no_grad():
        motion.motion_mlp.output.weight[3:].add_(1.0)
        motion.motion_mlp.output.bias[3:].add_(0.5)
    auxiliary_after = motion.translation_only_auxiliary(time)

    assert torch.count_nonzero(primary.scale - auxiliary_before.scale) > 0
    assert not torch.allclose(
        _render_state(motion, primary), _render_state(motion, auxiliary_before)
    )
    assert torch.equal(auxiliary_before.scale, motion.canonical.scale.detach())
    assert torch.equal(auxiliary_before.mu, auxiliary_after.mu)
    assert torch.equal(auxiliary_before.scale, auxiliary_after.scale)
    assert torch.equal(
        _render_state(motion, auxiliary_before), _render_state(motion, auxiliary_after)
    )


def test_translation_only_motion_gives_identical_primary_and_auxiliary_physical_render() -> None:
    import torch

    motion = _nonzero_node_fourier()
    time = torch.tensor(0.23)
    primary = motion(time)
    auxiliary = motion.translation_only_auxiliary(time)
    affine = torch.tensor(
        [[1.5, 0.0, 0.0, -2.0], [0.0, 1.5, 0.0, 1.0], [0.0, 0.0, 3.15, -3.0], [0, 0, 0, 1.0]]
    )

    assert torch.count_nonzero(primary.mu - motion.canonical.mu) > 0
    assert torch.equal(primary.scale, auxiliary.scale)
    assert torch.allclose(primary.mu, auxiliary.mu, atol=1e-7)
    assert torch.allclose(
        _render_state(motion, primary, affine=affine),
        _render_state(motion, auxiliary, affine=affine),
        atol=1e-7,
        rtol=1e-6,
    )


def test_auxiliary_loss_gradient_is_isolated_to_motion_geometry_and_fourier_coefficients() -> None:
    import numpy as np
    import torch

    from sparsecardiogs.data import ObservedPhaseDataset, create_phase_protocol
    from sparsecardiogs.losses import reconstruction_loss
    from sparsecardiogs.render import CoverageAwareVolumeRenderer, TorchVolumetricBackend

    motion = _nonzero_node_fourier()
    renderer = CoverageAwareVolumeRenderer(
        TorchVolumetricBackend(voxel_chunk_size=512, gaussian_chunk_size=16),
        output_shape=(12, 12, 12),
    )
    time = torch.tensor(0.23)
    with torch.no_grad():
        target = renderer(
            motion.canonical.mu + torch.tensor([0.5, -0.2, 0.1]),
            motion.canonical.scale,
            motion.canonical.normalized_quaternion,
            motion.canonical.intensity,
        ).volume.numpy()
    cine = np.repeat(target[..., None], 8, axis=-1).astype(np.float32)
    protocol = create_phase_protocol(8, 0, 4, 4, unseen_es=True, seed=23)
    observed = ObservedPhaseDataset(cine, protocol)
    sample = observed[protocol.observed_normalized_indices[1]]
    auxiliary = motion.translation_only_auxiliary(time)
    prediction = renderer(
        auxiliary.mu,
        auxiliary.scale,
        auxiliary.quaternion,
        auxiliary.intensity,
    ).volume
    loss = reconstruction_loss(
        prediction,
        sample,
        observed,
        roi_mask=torch.ones_like(prediction),
        ssim_window_size=3,
    ).total
    loss.backward()

    for coefficient in (
        motion.fourier_sine_coefficients,
        motion.fourier_cosine_coefficients,
    ):
        assert coefficient.grad is not None
        assert torch.isfinite(coefficient.grad).all()
        assert torch.count_nonzero(coefficient.grad) > 0
    assert motion.control_nodes.grad is not None
    assert torch.count_nonzero(motion.control_nodes.grad) > 0
    assert motion.log_radius.grad is not None
    assert torch.count_nonzero(motion.log_radius.grad) > 0
    assert all(parameter.grad is None for parameter in motion.motion_mlp.parameters())
    assert motion.canonical.mu.grad is None
    assert motion.canonical.log_scale.grad is None
    assert motion.canonical.intensity.grad is None
    assert motion.canonical.quaternion.grad is None
