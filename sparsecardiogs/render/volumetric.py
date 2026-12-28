"""Normalized, coverage-aware 3D volumetric Gaussian rasterization."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import util
from pathlib import Path

import torch
from torch import Tensor, nn

from sparsecardiogs.models.gaussians import quaternion_to_rotation_matrix


def physical_voxel_grid(
    shape: tuple[int, int, int],
    affine: Tensor | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Create the shared ``[X,Y,Z,3]`` voxel-center grid in physical millimetres.

    Array location ``[i,j,k]`` is transformed by the complete index-to-world affine as
    ``affine @ [i,j,k,1]``.  ``affine=None`` is an explicit synthetic-test convention whose
    identity grid is expressed in arbitrary voxel-index units; scientific ACDC workflows
    always pass the processed affine.
    """

    if len(shape) != 3 or any(size <= 0 for size in shape):
        raise ValueError("output shape must contain three positive dimensions")
    axes = [torch.arange(size, device=device, dtype=dtype) for size in shape]
    voxel = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    if affine is None:
        return voxel
    affine = torch.as_tensor(affine, device=device, dtype=dtype)
    if affine.shape != (4, 4):
        raise ValueError("affine must have shape [4, 4]")
    if not torch.isfinite(affine).all().item():
        raise ValueError("affine must contain only finite values")
    if torch.linalg.det(affine[:3, :3]).abs().item() <= 1e-10:
        raise ValueError("affine must have an invertible spatial transform")
    homogeneous = torch.cat((voxel, torch.ones_like(voxel[..., :1])), dim=-1)
    return (homogeneous @ affine.transpose(-1, -2))[..., :3]


class TorchVolumetricBackend(nn.Module):
    """Chunked PyTorch correctness reference, not a production replacement.

    ``support_sigma=None`` deliberately preserves the historical reference behavior: every
    Gaussian is evaluated at every voxel.  A finite cutoff can be requested explicitly for
    numerical comparison with the sparse CUDA implementation.
    """

    def __init__(
        self,
        *,
        voxel_chunk_size: int = 32768,
        gaussian_chunk_size: int = 256,
        support_sigma: float | None = None,
    ) -> None:
        super().__init__()
        if voxel_chunk_size <= 0 or gaussian_chunk_size <= 0:
            raise ValueError("chunk sizes must be positive")
        if support_sigma is not None and support_sigma <= 0:
            raise ValueError("support_sigma must be positive when specified")
        self.voxel_chunk_size = voxel_chunk_size
        self.gaussian_chunk_size = gaussian_chunk_size
        self.support_sigma = support_sigma

    def forward(
        self,
        means: Tensor,
        grid: Tensor,
        intensities: Tensor,
        inverse_covariances: Tensor,
        scales: Tensor,
    ) -> Tensor:
        del scales  # Kept in the interface because the upstream CUDA callable requires it.
        points = grid.reshape(-1, 3)
        chunks: list[Tensor] = []
        for voxel_start in range(0, points.shape[0], self.voxel_chunk_size):
            voxel_points = points[voxel_start : voxel_start + self.voxel_chunk_size]
            accumulated = torch.zeros(
                (voxel_points.shape[0], 1), device=means.device, dtype=means.dtype
            )
            for gaussian_start in range(0, means.shape[0], self.gaussian_chunk_size):
                gaussian_slice = slice(gaussian_start, gaussian_start + self.gaussian_chunk_size)
                difference = voxel_points[:, None, :] - means[None, gaussian_slice, :]
                mahalanobis_squared = torch.einsum(
                    "vni,nij,vnj->vn",
                    difference,
                    inverse_covariances[gaussian_slice],
                    difference,
                )
                kernel = torch.exp(-0.5 * mahalanobis_squared)
                if self.support_sigma is not None:
                    kernel = torch.where(
                        mahalanobis_squared <= self.support_sigma**2,
                        kernel,
                        torch.zeros_like(kernel),
                    )
                accumulated = accumulated + kernel @ intensities[gaussian_slice]
            chunks.append(accumulated)
        return torch.cat(chunks, dim=0).reshape(grid.shape[:-1])


class Dyna3DGRVolumetricBackend(nn.Module):
    """Adapter around the unmodified upstream ``compute_intensity`` autograd callable.

    The callable must be supplied after the official extension has been compiled. Merely
    importing SparseCardioGS never imports or compiles the upstream CUDA module.
    """

    def __init__(self, compute_intensity: Callable[..., Tensor]) -> None:
        super().__init__()
        if not callable(compute_intensity):
            raise TypeError("compute_intensity must be the upstream callable")
        self.compute_intensity = compute_intensity

    @classmethod
    def from_upstream(cls, upstream_root: str | Path) -> Dyna3DGRVolumetricBackend:
        """Explicitly import (and therefore compile) the unmodified upstream extension."""

        module_path = Path(upstream_root) / "utils" / "Compute_intensity.py"
        if not module_path.is_file():
            raise FileNotFoundError(f"Upstream volumetric wrapper not found: {module_path}")
        specification = util.spec_from_file_location(
            "sparsecardiogs_upstream_compute_intensity", module_path
        )
        if specification is None or specification.loader is None:
            raise RuntimeError(f"Cannot load upstream volumetric wrapper: {module_path}")
        module = util.module_from_spec(specification)
        try:
            specification.loader.exec_module(module)
        except Exception as error:
            raise RuntimeError(
                "The unmodified Dyna3DGR volumetric extension could not be loaded. "
                "Run the HPC baseline validation and resolve its official-source prerequisites."
            ) from error
        return cls(module.compute_intensity)

    def forward(
        self,
        means: Tensor,
        grid: Tensor,
        intensities: Tensor,
        inverse_covariances: Tensor,
        scales: Tensor,
    ) -> Tensor:
        extension_grid = grid.unsqueeze(0).unsqueeze(-2).contiguous()
        output = torch.zeros((1, *grid.shape[:-1], 1), device=means.device, dtype=means.dtype)
        rendered = self.compute_intensity(
            means.contiguous(),
            extension_grid,
            intensities.contiguous(),
            inverse_covariances.contiguous(),
            scales.contiguous(),
            output.contiguous(),
        )
        expected = output.shape
        if rendered.shape != expected:
            raise RuntimeError(
                f"Upstream rasterizer returned shape {tuple(rendered.shape)}; expected {expected}"
            )
        return rendered[0, ..., 0]


@dataclass(frozen=True)
class RenderResult:
    """All intermediates required to audit normalized and unnormalized ablations."""

    volume: Tensor
    numerator: Tensor
    density: Tensor
    mean: Tensor
    coverage: Tensor
    mode: str


class CoverageAwareVolumeRenderer(nn.Module):
    """Render scalar MRI intensity on a fixed 3D lattice with no camera model."""

    MODES = frozenset({"normalized", "unnormalized"})

    def __init__(
        self,
        backend: nn.Module,
        *,
        output_shape: tuple[int, int, int] = (128, 128, 32),
        epsilon: float = 1e-8,
        beta: float = 1.0,
        mode: str = "normalized",
        support_sigma: float = 3.0,
    ) -> None:
        super().__init__()
        if len(output_shape) != 3 or any(size <= 0 for size in output_shape):
            raise ValueError("output_shape must contain three positive dimensions")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if beta <= 0:
            raise ValueError("beta must be positive")
        if support_sigma <= 0:
            raise ValueError("support_sigma must be positive")
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {sorted(self.MODES)}")
        self.backend = backend
        self.output_shape = tuple(int(size) for size in output_shape)
        self.epsilon = float(epsilon)
        self.beta = float(beta)
        self.mode = mode
        self.support_sigma = float(support_sigma)
        set_support_sigma = getattr(self.backend, "set_support_sigma", None)
        if callable(set_support_sigma):
            set_support_sigma(self.support_sigma)

    def forward(
        self,
        means: Tensor,
        scales: Tensor,
        quaternions: Tensor,
        intensities: Tensor,
        *,
        affine: Tensor | None = None,
        mode: str | None = None,
    ) -> RenderResult:
        selected_mode = self.mode if mode is None else mode
        if selected_mode not in self.MODES:
            raise ValueError(f"mode must be one of {sorted(self.MODES)}")
        if means.ndim != 2 or means.shape[-1] != 3:
            raise ValueError("means must have shape [N, 3]")
        count = means.shape[0]
        if scales.shape != (count, 3):
            raise ValueError("scales must have shape [N, 3]")
        if quaternions.shape != (count, 4):
            raise ValueError("quaternions must have shape [N, 4]")
        if intensities.shape == (count,):
            intensities = intensities[:, None]
        if intensities.shape != (count, 1):
            raise ValueError("intensities must have shape [N, 1] or [N]")
        if means.device != scales.device or means.device != quaternions.device:
            raise ValueError("Gaussian geometry tensors must use the same device")
        if intensities.device != means.device:
            raise ValueError("Gaussian intensities must use the geometry device")
        if (
            not means.is_floating_point()
            or scales.dtype != means.dtype
            or quaternions.dtype != means.dtype
            or intensities.dtype != means.dtype
        ):
            raise ValueError("All Gaussian parameters must use the same floating-point dtype")
        if torch.any(scales <= 0).item():
            raise ValueError("Gaussian scales must be strictly positive")

        rotation = quaternion_to_rotation_matrix(quaternions)
        inverse_diagonal = torch.diag_embed(scales.reciprocal().square())
        inverse_covariances = rotation @ inverse_diagonal @ rotation.transpose(-1, -2)
        lattice_affine = (
            torch.eye(4, device=means.device, dtype=means.dtype)
            if affine is None
            else torch.as_tensor(affine, device=means.device, dtype=means.dtype)
        )
        if lattice_affine.shape != (4, 4):
            raise ValueError("affine must have shape [4, 4]")
        grid = physical_voxel_grid(
            self.output_shape,
            lattice_affine,
            device=means.device,
            dtype=means.dtype,
        )
        fused = getattr(self.backend, "render_numerator_density", None)
        if callable(fused):
            numerator, density = fused(
                means,
                grid,
                intensities,
                inverse_covariances,
                scales,
                affine=lattice_affine,
            )
        else:
            numerator = self.backend(means, grid, intensities, inverse_covariances, scales)
            density = self.backend(
                means,
                grid,
                torch.ones_like(intensities),
                inverse_covariances,
                scales,
            )
        for name, value in {"numerator": numerator, "density": density}.items():
            if value.shape != self.output_shape:
                raise RuntimeError(
                    f"Backend {name} has shape {tuple(value.shape)}; expected {self.output_shape}"
                )
        mean = numerator / (density + self.epsilon)
        coverage = -torch.expm1(-self.beta * density)
        normalized = coverage * mean
        volume = normalized if selected_mode == "normalized" else numerator
        for name, value in {
            "numerator": numerator,
            "density": density,
            "mean": mean,
            "coverage": coverage,
            "volume": volume,
        }.items():
            if not torch.isfinite(value).all().item():
                raise FloatingPointError(f"Non-finite {name} produced by volumetric rasterizer")
        return RenderResult(volume, numerator, density, mean, coverage, selected_mode)


@dataclass(frozen=True)
class BenchmarkResult:
    iterations: int
    mean_seconds: float
    voxels_per_second: float


def benchmark_renderer(
    renderer: CoverageAwareVolumeRenderer,
    *render_args: Tensor,
    iterations: int = 10,
    warmup: int = 2,
    **render_kwargs: Tensor,
) -> BenchmarkResult:
    """Minimal forward benchmark hook; it performs no backend-specific optimization."""

    if iterations <= 0 or warmup < 0:
        raise ValueError("iterations must be positive and warmup must be non-negative")

    def synchronize() -> None:
        if render_args and render_args[0].is_cuda:
            torch.cuda.synchronize(render_args[0].device)

    with torch.no_grad():
        for _ in range(warmup):
            renderer(*render_args, **render_kwargs)
        synchronize()
        start = time.perf_counter()
        for _ in range(iterations):
            renderer(*render_args, **render_kwargs)
        synchronize()
    elapsed = time.perf_counter() - start
    mean_seconds = elapsed / iterations
    voxel_count = renderer.output_shape[0] * renderer.output_shape[1] * renderer.output_shape[2]
    return BenchmarkResult(iterations, mean_seconds, voxel_count / mean_seconds)
