"""Auditable backend selection and invariants for the patient001 smoke workflow."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from sparsecardiogs.data import PhaseProtocol
from sparsecardiogs.runtime_validation import (
    SparseCudaRasterizerStatus,
    load_sparse_cuda_rasterizer,
    sparse_cuda_rasterizer_status,
)

REFERENCE_BACKEND = "pytorch_correctness_reference"
CUDA_BACKEND = "custom_volumetric_cuda"


@dataclass(frozen=True)
class SmokeBackend:
    """A selected volumetric backend and its unambiguous audit identifier."""

    module: nn.Module
    identifier: str

    def summary_field(self) -> dict[str, str]:
        """Return the stable field written into smoke JSON summaries."""

        return {"rasterizer_backend": self.identifier}


def select_smoke_backend(
    name: str,
    project_root: str | Path,
    *,
    reference_factory: Callable[[], nn.Module] | None = None,
    status_reader: Callable[
        [str | Path], SparseCudaRasterizerStatus
    ] = sparse_cuda_rasterizer_status,
    cuda_loader: Callable[[str | Path], nn.Module] = load_sparse_cuda_rasterizer,
) -> SmokeBackend:
    """Select exactly the requested volumetric backend without fallback behavior."""

    if name == "reference":
        if reference_factory is None:
            from sparsecardiogs.render import TorchVolumetricBackend

            def reference_factory() -> nn.Module:
                return TorchVolumetricBackend(
                    voxel_chunk_size=4096,
                    gaussian_chunk_size=64,
                )

        return SmokeBackend(reference_factory(), REFERENCE_BACKEND)
    if name == "cuda":
        status = status_reader(project_root)
        if not status.usable:
            details = " ".join(status.reasons) or "No additional diagnostic was reported."
            raise RuntimeError(
                "The requested SparseCardioGS custom volumetric CUDA backend is unavailable; "
                "no reference fallback was attempted. "
                f"{details}"
            )
        try:
            backend = cuda_loader(project_root)
        except Exception as error:
            raise RuntimeError(
                "The requested SparseCardioGS custom volumetric CUDA backend failed to load; "
                "no reference fallback was attempted."
            ) from error
        return SmokeBackend(backend, CUDA_BACKEND)
    raise ValueError("backend must be either 'reference' or 'cuda'")


def validate_patient001_protocol(protocol: PhaseProtocol, *, expected_count: int = 6) -> None:
    """Enforce the smoke protocol before constructing the training-only data view."""

    observed = set(protocol.observed_normalized_indices)
    held_out = set(protocol.held_out_normalized_indices)
    if protocol.observed_count != expected_count:
        raise RuntimeError(
            f"Patient001 smoke requires K={expected_count}; got K={protocol.observed_count}"
        )
    if 0 not in observed:
        raise RuntimeError("Patient001 smoke protocol does not observe ED at normalized index zero")
    if protocol.es_normalized_index in observed:
        raise RuntimeError("Unseen-ES smoke protocol unexpectedly contains ES")
    if observed & held_out or observed | held_out != set(range(protocol.total_frames)):
        raise RuntimeError("Observed and held-out phases do not partition the complete cine")
    if len(held_out) != protocol.total_frames - expected_count:
        raise RuntimeError("Held-out phase count is inconsistent with T - K")


def tensor_counts(value: Tensor) -> tuple[int, int]:
    """Return NaN and infinity counts for a rendered volume."""

    return int(torch.isnan(value).sum().item()), int(torch.isinf(value).sum().item())


def finite_parameter_gradients(module: nn.Module) -> tuple[bool, dict[str, bool]]:
    """Audit every trainable parameter gradient left by the final optimization step."""

    details = {
        name: parameter.grad is not None and bool(torch.isfinite(parameter.grad).all().item())
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
    }
    return bool(details) and all(details.values()), details
