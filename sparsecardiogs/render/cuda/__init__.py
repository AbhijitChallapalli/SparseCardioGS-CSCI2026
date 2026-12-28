"""Optional, explicitly-built sparse CUDA volumetric rasterizer.

Nothing in this module builds a native extension at package import time.  The extension is
built only when :func:`load_sparse_cuda_extension` or
``SparseCudaVolumetricBackend.from_compiled`` is called by an explicit CUDA run.
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch import Tensor, nn

_EXTENSION_NAME = "sparsecardiogs_sparse_volumetric_cuda"
_SOURCE_ROOT = Path(__file__).resolve().parent
_SOURCES = (_SOURCE_ROOT / "bindings.cpp", _SOURCE_ROOT / "volumetric_cuda.cu")


@dataclass(frozen=True)
class SparseCudaExtensionStatus:
    """Non-invasive build prerequisites for the project-owned CUDA extension."""

    usable: bool
    cuda_available: bool
    cuda_home: str | None
    ninja_available: bool
    extension_imported: bool
    source_paths: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extension_status() -> SparseCudaExtensionStatus:
    """Report prerequisites without importing or compiling the extension."""

    from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available

    reasons: list[str] = []
    cuda_available = bool(torch.cuda.is_available())
    if not cuda_available:
        reasons.append("PyTorch cannot access CUDA.")
    extension_imported = _EXTENSION_NAME in sys.modules
    source_paths = tuple(str(path) for path in _SOURCES)
    missing = [path.name for path in _SOURCES if not path.is_file()]
    if missing:
        reasons.append(f"CUDA extension source files are missing: {', '.join(missing)}.")
    cuda_home = str(CUDA_HOME) if CUDA_HOME is not None else None
    if CUDA_HOME is None and not extension_imported:
        reasons.append("CUDA_HOME/nvcc is not available for extension compilation.")
    ninja_available = bool(is_ninja_available())
    if not ninja_available and not extension_imported:
        reasons.append("The Ninja build tool is unavailable to PyTorch's extension builder.")
    return SparseCudaExtensionStatus(
        usable=not reasons,
        cuda_available=cuda_available,
        cuda_home=cuda_home,
        ninja_available=ninja_available,
        extension_imported=extension_imported,
        source_paths=source_paths,
        reasons=tuple(reasons),
    )


def load_sparse_cuda_extension(*, verbose: bool = False) -> ModuleType:
    """Explicitly build/load the CUDA extension in PyTorch's external build cache.

    The compiled artifact is intentionally not committed and does not live in the source
    tree.  CUDA requests fail on build errors; callers must never substitute the reference
    backend silently.
    """

    status = extension_status()
    if not status.usable:
        raise RuntimeError(
            "SparseCardioGS CUDA extension cannot be built. " + " ".join(status.reasons)
        )
    if _EXTENSION_NAME in sys.modules:
        return sys.modules[_EXTENSION_NAME]

    from torch.utils.cpp_extension import load

    extra_cflags = ["/O2"] if os.name == "nt" else ["-O3"]
    try:
        return load(
            name=_EXTENSION_NAME,
            sources=[str(path) for path in _SOURCES],
            extra_cflags=extra_cflags,
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=verbose,
        )
    except Exception as error:  # pragma: no cover - depends on host CUDA toolchain.
        raise RuntimeError(
            "SparseCardioGS CUDA extension build/load failed. Run "
            "`python scripts/check_cuda_build.py --build --verbose` in the target CUDA "
            "environment for the complete compiler diagnostic."
        ) from error


def _lattice_components(grid: Tensor, affine: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
    """Return origin, index-to-world, and world-to-index matrices for ``grid``.

    Coverage rendering passes the source affine directly.  The grid-only route keeps the
    backend compatible with semantic transport; it requires at least two voxels per axis to
    infer a full-rank lattice transform.
    """

    if affine is not None:
        matrix = torch.as_tensor(affine, device=grid.device, dtype=grid.dtype)
        if matrix.shape != (4, 4):
            raise ValueError("affine must have shape [4, 4]")
        origin = matrix[:3, 3].contiguous()
        linear = matrix[:3, :3].contiguous()
    else:
        if any(size < 2 for size in grid.shape[:3]):
            raise ValueError(
                "Sparse CUDA rasterization needs affine information when any output axis "
                "has fewer than two voxels"
            )
        origin = grid[0, 0, 0].contiguous()
        linear = torch.stack(
            (
                grid[1, 0, 0] - origin,
                grid[0, 1, 0] - origin,
                grid[0, 0, 1] - origin,
            ),
            dim=1,
        ).contiguous()
    if not torch.isfinite(linear).all().item() or torch.linalg.det(linear).abs().item() <= 1e-10:
        raise ValueError("Voxel lattice affine must have a finite, invertible 3x3 linear part")
    return origin, linear, torch.linalg.inv(linear).contiguous()


class _SparseVolumetricFunction(torch.autograd.Function):
    """Autograd bridge for a fused sparse numerator/density CUDA traversal."""

    @staticmethod
    def forward(
        ctx: Any,
        extension: ModuleType,
        means: Tensor,
        intensities: Tensor,
        inverse_covariances: Tensor,
        origin: Tensor,
        linear: Tensor,
        world_to_index: Tensor,
        shape_x: int,
        shape_y: int,
        shape_z: int,
        support_sigma: float,
    ) -> tuple[Tensor, Tensor]:
        numerator, density = extension.forward(
            means.contiguous(),
            intensities.contiguous(),
            inverse_covariances.contiguous(),
            origin.contiguous(),
            linear.contiguous(),
            world_to_index.contiguous(),
            shape_x,
            shape_y,
            shape_z,
            float(support_sigma),
        )
        ctx.extension = extension
        ctx.shape = (shape_x, shape_y, shape_z)
        ctx.support_sigma = float(support_sigma)
        ctx.save_for_backward(
            means,
            intensities,
            inverse_covariances,
            origin,
            linear,
            world_to_index,
        )
        return numerator, density

    @staticmethod
    def backward(ctx: Any, grad_numerator: Tensor, grad_density: Tensor) -> tuple[Any, ...]:
        means, intensities, inverse_covariances, origin, linear, world_to_index = ctx.saved_tensors
        grad_means, grad_intensities, grad_inverse_covariances = ctx.extension.backward(
            grad_numerator.contiguous(),
            grad_density.contiguous(),
            means.contiguous(),
            intensities.contiguous(),
            inverse_covariances.contiguous(),
            origin.contiguous(),
            linear.contiguous(),
            world_to_index.contiguous(),
            *ctx.shape,
            ctx.support_sigma,
        )
        return (
            None,
            grad_means,
            grad_intensities,
            grad_inverse_covariances,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class SparseCudaVolumetricBackend(nn.Module):
    """Production CUDA backend with finite Mahalanobis support and fused accumulation.

    For each Gaussian, the extension derives a conservative axis-aligned voxel bounding box
    from ``Sigma_index = W Sigma W^T`` (where ``W`` maps world to voxel index space), then
    evaluates the exact rotated Mahalanobis distance only inside that local box.  It applies
    the exact cutoff ``d^2 <= support_sigma^2`` before atomically accumulating numerator and
    density.  No global Gaussian-by-voxel tensor is materialized.
    """

    uses_global_dense_matrix = False
    allocates_global_gaussian_voxel_matrix = False
    identifier = "custom_volumetric_cuda"

    def __init__(self, extension: ModuleType, *, support_sigma: float = 3.0) -> None:
        super().__init__()
        if not 0 < support_sigma:
            raise ValueError("support_sigma must be positive")
        self._extension = extension
        self.support_sigma = float(support_sigma)

    @classmethod
    def from_compiled(
        cls, *, support_sigma: float = 3.0, verbose: bool = False
    ) -> SparseCudaVolumetricBackend:
        """Build/load the extension only for an explicitly requested CUDA backend."""

        return cls(load_sparse_cuda_extension(verbose=verbose), support_sigma=support_sigma)

    def set_support_sigma(self, support_sigma: float) -> None:
        if support_sigma <= 0:
            raise ValueError("support_sigma must be positive")
        self.support_sigma = float(support_sigma)

    @staticmethod
    def _validate_inputs(
        means: Tensor, intensities: Tensor, inverse_covariances: Tensor, grid: Tensor
    ) -> None:
        count = means.shape[0]
        if not means.is_cuda:
            raise RuntimeError("Sparse CUDA volumetric rasterization requires CUDA tensors")
        if means.dtype != torch.float32:
            raise TypeError("Sparse CUDA volumetric rasterization currently requires float32")
        if means.shape != (count, 3):
            raise ValueError("means must have shape [N, 3]")
        if intensities.shape != (count, 1):
            raise ValueError("intensities must have shape [N, 1]")
        if inverse_covariances.shape != (count, 3, 3):
            raise ValueError("inverse_covariances must have shape [N, 3, 3]")
        if grid.ndim != 4 or grid.shape[-1] != 3:
            raise ValueError("grid must have shape [X, Y, Z, 3]")
        if not (
            intensities.device == means.device
            and inverse_covariances.device == means.device
            and grid.device == means.device
            and intensities.dtype == means.dtype
            and inverse_covariances.dtype == means.dtype
            and grid.dtype == means.dtype
        ):
            raise ValueError("Sparse CUDA tensors must share a float32 CUDA device and dtype")

    def render_numerator_density(
        self,
        means: Tensor,
        grid: Tensor,
        intensities: Tensor,
        inverse_covariances: Tensor,
        scales: Tensor,
        *,
        affine: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Fused sparse traversal used by the coverage-aware intensity renderer."""

        del scales  # The inverse covariance defines both exact response and finite support.
        self._validate_inputs(means, intensities, inverse_covariances, grid)
        origin, linear, world_to_index = _lattice_components(grid, affine)
        shape_x, shape_y, shape_z = (int(size) for size in grid.shape[:3])
        return _SparseVolumetricFunction.apply(
            self._extension,
            means,
            intensities,
            inverse_covariances,
            origin,
            linear,
            world_to_index,
            shape_x,
            shape_y,
            shape_z,
            self.support_sigma,
        )

    def forward(
        self,
        means: Tensor,
        grid: Tensor,
        intensities: Tensor,
        inverse_covariances: Tensor,
        scales: Tensor,
    ) -> Tensor:
        """Compatibility single-field rendering for semantic label transport."""

        numerator, _density = self.render_numerator_density(
            means, grid, intensities, inverse_covariances, scales
        )
        return numerator


__all__ = [
    "SparseCudaExtensionStatus",
    "SparseCudaVolumetricBackend",
    "extension_status",
    "load_sparse_cuda_extension",
]
