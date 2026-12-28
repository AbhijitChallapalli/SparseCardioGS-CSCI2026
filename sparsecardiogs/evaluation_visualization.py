"""Deterministic, non-mutating visual exports for subject-level evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np


def selected_phase_indices(
    total_frames: int,
    es_index: int,
    observed_indices: Sequence[int],
    held_out_indices: Sequence[int],
) -> tuple[int, ...]:
    """Return the prespecified diagnostic phases, deduplicated for variable-length cine."""

    if total_frames <= 0:
        raise ValueError("total_frames must be positive")
    held_out = tuple(int(index) for index in held_out_indices)
    mid_candidates = sorted(held_out, key=lambda index: (abs(index - total_frames // 2), index))
    mid_held_out = mid_candidates[0] if mid_candidates else total_frames // 2
    requested = (0, 5, 4, 10, int(es_index), mid_held_out, total_frames - 1)
    selected: list[int] = []
    for index in requested:
        if 0 <= index < total_frames and index not in selected:
            selected.append(index)
    observed = set(int(index) for index in observed_indices)
    if 5 < total_frames and 5 not in observed:
        # Preserve the requested phase while making its actual partition visible in titles.
        pass
    return tuple(selected)


def cardiac_slice_indices(depth: int) -> tuple[int, ...]:
    """Choose deterministic central cardiac z slices without inspecting predictions."""

    if depth <= 0:
        raise ValueError("depth must be positive")
    return tuple(sorted({depth // 4, depth // 2, min(depth - 1, 3 * depth // 4)}))


def _plot_dependencies():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    return plt, BoundaryNorm, ListedColormap


def _slice(volume: np.ndarray, z_index: int) -> np.ndarray:
    return np.asarray(volume)[..., z_index].T


def export_phase_visualizations(
    output_directory: str | Path,
    predictions: np.ndarray,
    targets: np.ndarray,
    semantic_labels: Mapping[int, np.ndarray],
    phase_indices: Sequence[int],
    partitions: Mapping[int, str],
    *,
    es_index: int,
) -> list[str]:
    """Export GT/prediction/error/semantic panels with fixed MRI display ranges."""

    predictions = np.asarray(predictions)
    targets = np.asarray(targets)
    if predictions.shape != targets.shape or predictions.ndim != 4:
        raise ValueError("predictions and targets must have shape [T,X,Y,Z]")
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    plt, boundary_norm, listed_colormap = _plot_dependencies()
    label_map = listed_colormap(["black", "tab:red", "gold", "tab:blue"])
    label_norm = boundary_norm([-0.5, 0.5, 1.5, 2.5, 3.5], label_map.N)
    z_indices = cardiac_slice_indices(predictions.shape[-1])
    paths: list[str] = []
    for phase in phase_indices:
        if not 0 <= phase < predictions.shape[0]:
            raise IndexError(f"phase {phase} is outside the reconstructed cine")
        rows = len(z_indices)
        figure, axes = plt.subplots(rows, 4, figsize=(12, 3 * rows), squeeze=False)
        absolute_error = np.abs(predictions[phase] - targets[phase])
        semantics = semantic_labels.get(phase)
        for row, z_index in enumerate(z_indices):
            axes[row, 0].imshow(
                _slice(targets[phase], z_index), cmap="gray", vmin=0.0, vmax=1.0, origin="lower"
            )
            axes[row, 1].imshow(
                _slice(predictions[phase], z_index),
                cmap="gray",
                vmin=0.0,
                vmax=1.0,
                origin="lower",
            )
            axes[row, 2].imshow(
                _slice(absolute_error, z_index),
                cmap="magma",
                vmin=0.0,
                vmax=1.0,
                origin="lower",
            )
            if semantics is None:
                axes[row, 3].text(0.5, 0.5, "not exported", ha="center", va="center")
            else:
                axes[row, 3].imshow(
                    _slice(semantics, z_index),
                    cmap=label_map,
                    norm=label_norm,
                    origin="lower",
                )
            for column, title in enumerate(
                ("Ground truth", "SparseCardioGS", "Absolute error", "Semantics")
            ):
                axes[row, column].set_title(f"{title} · z={z_index}")
                axes[row, column].axis("off")
        markers = [partitions[phase]]
        if phase == 0:
            markers.append("ED")
        if phase == es_index:
            markers.append("ES")
        figure.suptitle(f"Normalized phase {phase} · {' · '.join(markers)}")
        figure.tight_layout()
        destination = output / f"phase_{phase:02d}.png"
        figure.savefig(destination, dpi=160, bbox_inches="tight")
        plt.close(figure)
        paths.append(str(destination))
    return paths


def export_cycle_boundary_visualization(
    output_directory: str | Path,
    predictions: np.ndarray,
    targets: np.ndarray,
) -> str:
    """Export the deterministic ``T-3,T-2,T-1,0,1,2,3`` boundary sequence."""

    predictions = np.asarray(predictions)
    targets = np.asarray(targets)
    if predictions.shape != targets.shape or predictions.ndim != 4:
        raise ValueError("predictions and targets must have shape [T,X,Y,Z]")
    total_frames = predictions.shape[0]
    phases = tuple(dict.fromkeys(index % total_frames for index in range(-3, 4)))
    z_index = predictions.shape[-1] // 2
    plt, _, _ = _plot_dependencies()
    figure, axes = plt.subplots(len(phases), 3, figsize=(9, 2.6 * len(phases)), squeeze=False)
    for row, phase in enumerate(phases):
        error = np.abs(predictions[phase] - targets[phase])
        axes[row, 0].imshow(
            _slice(targets[phase], z_index), cmap="gray", vmin=0.0, vmax=1.0, origin="lower"
        )
        axes[row, 1].imshow(
            _slice(predictions[phase], z_index),
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
            origin="lower",
        )
        axes[row, 2].imshow(
            _slice(error, z_index), cmap="magma", vmin=0.0, vmax=1.0, origin="lower"
        )
        for column, title in enumerate(("GT", "Prediction", "Absolute error")):
            axes[row, column].set_title(f"phase {phase} · {title}")
            axes[row, column].axis("off")
    figure.suptitle(f"Cycle-boundary diagnostic · z={z_index} · fixed [0,1] scale")
    figure.tight_layout()
    destination = Path(output_directory) / "cycle_boundary_phases.png"
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return str(destination)


def export_ed_diagnostics(
    output_directory: str | Path,
    *,
    target: np.ndarray,
    prediction: np.ndarray,
    density: np.ndarray,
    rendered_mean: np.ndarray,
) -> str:
    """Export ED coverage and intensity intermediates without display renormalization."""

    arrays = [np.asarray(value) for value in (target, prediction, density, rendered_mean)]
    if len({value.shape for value in arrays}) != 1 or arrays[0].ndim != 3:
        raise ValueError("ED diagnostic volumes must be matching 3D arrays")
    target, prediction, density, rendered_mean = arrays
    error = np.abs(prediction - target)
    z_indices = cardiac_slice_indices(target.shape[-1])
    density_max = max(float(np.percentile(density, 99)), np.finfo(np.float32).eps)
    plt, _, _ = _plot_dependencies()
    figure, axes = plt.subplots(len(z_indices), 5, figsize=(15, 3 * len(z_indices)), squeeze=False)
    for row, z_index in enumerate(z_indices):
        panels = (
            (density, "viridis", 0.0, density_max, "Density"),
            (rendered_mean, "gray", 0.0, 1.0, "Rendered mean"),
            (prediction, "gray", 0.0, 1.0, "Prediction"),
            (target, "gray", 0.0, 1.0, "Ground truth"),
            (error, "magma", 0.0, 1.0, "Absolute error"),
        )
        for column, (volume, cmap, lower, upper, title) in enumerate(panels):
            axes[row, column].imshow(
                _slice(volume, z_index), cmap=cmap, vmin=lower, vmax=upper, origin="lower"
            )
            axes[row, column].set_title(f"{title} · z={z_index}")
            axes[row, column].axis("off")
    figure.suptitle(f"ED diagnostics · density display [0,{density_max:.4g}] · MRI [0,1]")
    figure.tight_layout()
    destination = Path(output_directory) / "ed_diagnostics.png"
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return str(destination)
