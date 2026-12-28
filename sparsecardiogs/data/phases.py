"""Deterministic sparse-phase protocols and leakage-resistant data views."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from sparsecardiogs.data.acdc import TemporalIndexMap

SUPPORTED_OBSERVATION_COUNTS = frozenset({3, 4, 6, 8, 12})


@dataclass(frozen=True)
class PhaseProtocol:
    """An immutable partition of an ED-reindexed cardiac cycle.

    ``normalized`` means the integer frame index after circularly shifting ED to
    index zero. It does not mean a floating-point time coordinate.
    """

    total_frames: int
    original_ed_index: int
    original_es_index: int
    observed_normalized_indices: tuple[int, ...]
    held_out_normalized_indices: tuple[int, ...]
    observed_original_indices: tuple[int, ...]
    held_out_original_indices: tuple[int, ...]
    protocol_name: str
    seed: int | None = None

    def __post_init__(self) -> None:
        all_indices = set(range(self.total_frames))
        observed = set(self.observed_normalized_indices)
        held_out = set(self.held_out_normalized_indices)
        if len(observed) != len(self.observed_normalized_indices):
            raise ValueError("Observed phase indices contain duplicates")
        if len(held_out) != len(self.held_out_normalized_indices):
            raise ValueError("Held-out phase indices contain duplicates")
        if observed & held_out:
            raise ValueError("Observed and held-out phase indices overlap")
        if observed | held_out != all_indices:
            raise ValueError("Observed and held-out phases must partition the complete cine")
        if 0 not in observed:
            raise ValueError("ED (normalized index zero) must be observed")
        mapping = TemporalIndexMap.from_ed(self.total_frames, self.original_ed_index)
        expected_observed = tuple(
            mapping.to_original(index) for index in self.observed_normalized_indices
        )
        expected_held_out = tuple(
            mapping.to_original(index) for index in self.held_out_normalized_indices
        )
        if self.observed_original_indices != expected_observed:
            raise ValueError("Observed original indices do not match the ED temporal mapping")
        if self.held_out_original_indices != expected_held_out:
            raise ValueError("Held-out original indices do not match the ED temporal mapping")
        if not 0 <= self.original_es_index < self.total_frames:
            raise IndexError("ES index is outside the cine sequence")

    @property
    def observed_count(self) -> int:
        return len(self.observed_normalized_indices)

    @property
    def es_normalized_index(self) -> int:
        mapping = TemporalIndexMap.from_ed(self.total_frames, self.original_ed_index)
        return mapping.to_reindexed(self.original_es_index)


def _nearest_unique_indices(
    targets: tuple[float, ...], candidates: set[int], total_frames: int
) -> tuple[int, ...]:
    selected: list[int] = []
    remaining = set(candidates)
    for target in targets:
        if not remaining:
            raise ValueError("Not enough eligible frames for the requested protocol")
        # Circular distance preserves uniformity near the end/start of the cycle.
        choice = min(
            remaining,
            key=lambda index: (
                min(abs(index - target), total_frames - abs(index - target)),
                index,
            ),
        )
        selected.append(choice)
        remaining.remove(choice)
    return tuple(sorted(selected))


def create_phase_protocol(
    total_frames: int,
    original_ed_index: int,
    original_es_index: int,
    observed_count: int,
    *,
    unseen_es: bool = False,
    seed: int | None = None,
) -> PhaseProtocol:
    """Create a deterministic approximately uniform sparse cardiac phase partition."""

    if observed_count not in SUPPORTED_OBSERVATION_COUNTS:
        raise ValueError(f"observed_count must be one of {sorted(SUPPORTED_OBSERVATION_COUNTS)}")
    mapping = TemporalIndexMap.from_ed(total_frames, original_ed_index)
    if not 0 <= original_es_index < total_frames:
        raise IndexError("ES index is outside the cine sequence")
    if observed_count > total_frames:
        raise ValueError("Cannot observe more phases than the cine contains")

    es_normalized = mapping.to_reindexed(original_es_index)
    candidates = set(range(1, total_frames))
    if unseen_es:
        if es_normalized == 0:
            raise ValueError("ES cannot be excluded when ED and ES refer to the same frame")
        candidates.remove(es_normalized)
    targets = tuple(step * total_frames / observed_count for step in range(1, observed_count))
    selected = _nearest_unique_indices(targets, candidates, total_frames)
    observed = (0, *selected)
    held_out = tuple(index for index in range(total_frames) if index not in set(observed))
    name = f"{'unseen_es_' if unseen_es else ''}uniform_k{observed_count}"
    return PhaseProtocol(
        total_frames=total_frames,
        original_ed_index=original_ed_index,
        original_es_index=original_es_index,
        observed_normalized_indices=observed,
        held_out_normalized_indices=held_out,
        observed_original_indices=tuple(mapping.to_original(index) for index in observed),
        held_out_original_indices=tuple(mapping.to_original(index) for index in held_out),
        protocol_name=name,
        seed=seed,
    )


@dataclass(frozen=True)
class PhaseSample:
    frame: NDArray[np.float32]
    normalized_index: int
    original_index: int
    access_scope: str
    _access_token: object = field(repr=False, compare=False)


class _RestrictedPhaseDataset:
    """Own only its permitted frames; never retain the complete source cine."""

    def __init__(
        self,
        ed_reindexed_volume: NDArray[np.floating],
        protocol: PhaseProtocol,
        allowed_indices: tuple[int, ...],
        access_label: str,
    ) -> None:
        if ed_reindexed_volume.ndim != 4:
            raise ValueError("Expected a spatial 3D + time 4D cine volume")
        if ed_reindexed_volume.shape[-1] != protocol.total_frames:
            raise ValueError("Cine frame count does not match the phase protocol")
        self.protocol = protocol
        self._indices = allowed_indices
        self._index_to_position = {
            index: position for position, index in enumerate(allowed_indices)
        }
        self._frames = np.array(
            ed_reindexed_volume[..., allowed_indices], dtype=np.float32, copy=True
        )
        self._frames.flags.writeable = False
        self._access_label = access_label
        self._access_scope = "observed" if access_label == "ObservedPhaseDataset" else "evaluation"
        self._access_token = object()

    def __len__(self) -> int:
        return len(self._indices)

    def __iter__(self) -> Iterator[PhaseSample]:
        for normalized_index in self._indices:
            yield self[normalized_index]

    def __getitem__(self, normalized_index: int) -> PhaseSample:
        """Retrieve by global ED-reindexed frame index, rejecting inaccessible targets."""

        try:
            position = self._index_to_position[normalized_index]
        except KeyError as error:
            raise IndexError(
                f"Normalized phase {normalized_index} is not available to {self._access_label}"
            ) from error
        mapping = TemporalIndexMap.from_ed(
            self.protocol.total_frames, self.protocol.original_ed_index
        )
        return PhaseSample(
            frame=self._frames[..., position],
            normalized_index=normalized_index,
            original_index=mapping.to_original(normalized_index),
            access_scope=self._access_scope,
            _access_token=self._access_token,
        )

    def authenticates(self, sample: PhaseSample) -> bool:
        """Return whether this exact restricted view issued the sample."""

        return sample._access_token is self._access_token

    def at_position(self, position: int) -> PhaseSample:
        """Retrieve a permitted sample by contiguous loader position."""

        return self[self._indices[position]]

    @property
    def normalized_indices(self) -> tuple[int, ...]:
        return self._indices


class ObservedPhaseDataset(_RestrictedPhaseDataset):
    """Training-only view containing copies of observed images and no held-out targets."""

    def __init__(self, ed_reindexed_volume: NDArray[np.floating], protocol: PhaseProtocol) -> None:
        super().__init__(
            ed_reindexed_volume,
            protocol,
            protocol.observed_normalized_indices,
            "ObservedPhaseDataset",
        )


class EvaluationPhaseDataset(_RestrictedPhaseDataset):
    """Evaluation-only view containing held-out target images."""

    def __init__(self, ed_reindexed_volume: NDArray[np.floating], protocol: PhaseProtocol) -> None:
        super().__init__(
            ed_reindexed_volume,
            protocol,
            protocol.held_out_normalized_indices,
            "EvaluationPhaseDataset",
        )
