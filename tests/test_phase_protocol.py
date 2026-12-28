import numpy as np
import pytest

from sparsecardiogs.data.phases import (
    EvaluationPhaseDataset,
    ObservedPhaseDataset,
    create_phase_protocol,
)


@pytest.mark.parametrize("frame_count", [28, 30, 35, 40])
@pytest.mark.parametrize("observed_count", [3, 4, 6, 8, 12])
def test_protocol_is_a_deterministic_complete_partition(frame_count, observed_count):
    kwargs = dict(
        total_frames=frame_count,
        original_ed_index=3,
        original_es_index=frame_count // 2,
        observed_count=observed_count,
        seed=2026,
    )
    first = create_phase_protocol(**kwargs)
    second = create_phase_protocol(**kwargs)

    assert first == second
    assert first.observed_count == observed_count
    assert first.observed_normalized_indices[0] == 0
    assert set(first.observed_normalized_indices).isdisjoint(first.held_out_normalized_indices)
    assert set(first.observed_normalized_indices) | set(first.held_out_normalized_indices) == set(
        range(frame_count)
    )


@pytest.mark.parametrize("frame_count", [28, 30, 35, 40])
def test_unseen_es_forbids_es_but_keeps_ed(frame_count):
    protocol = create_phase_protocol(frame_count, 4, frame_count // 2, 6, unseen_es=True, seed=2026)

    assert 0 in protocol.observed_normalized_indices
    assert protocol.es_normalized_index not in protocol.observed_normalized_indices
    assert protocol.es_normalized_index in protocol.held_out_normalized_indices


def test_observed_dataset_cannot_access_or_retain_held_out_frames():
    cine = np.arange(2 * 3 * 4 * 30, dtype=np.float32).reshape(2, 3, 4, 30)
    protocol = create_phase_protocol(30, 2, 16, 6, unseen_es=True)
    training = ObservedPhaseDataset(cine, protocol)
    evaluation = EvaluationPhaseDataset(cine, protocol)
    held_out = protocol.held_out_normalized_indices[0]

    with pytest.raises(IndexError, match="not available"):
        training[held_out]
    assert not hasattr(training, "volume")
    assert not hasattr(training, "_full_volume")
    assert training._frames.shape[-1] == 6
    assert evaluation[held_out].normalized_index == held_out
    assert training[0].normalized_index == 0
    assert np.array_equal(training[0].frame, cine[..., 0])
