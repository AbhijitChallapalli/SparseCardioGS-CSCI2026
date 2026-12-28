"""Runtime checks for local CUDA development without changing scientific behavior."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sparsecardiogs.baselines.dyna3dgr import Dyna3DGRBaseline, load_dyna3dgr_config


@dataclass(frozen=True)
class CustomRasterizerStatus:
    usable: bool
    upstream_root: str
    intensity_source: str | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SparseCudaRasterizerStatus:
    """Build prerequisites for the project-owned sparse CUDA renderer."""

    usable: bool
    cuda_available: bool
    cuda_home: str | None
    ninja_available: bool
    extension_imported: bool
    source_paths: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def custom_rasterizer_status(project_root: str | Path) -> CustomRasterizerStatus:
    """Inspect only prerequisites needed by the upstream volumetric intensity extension."""

    root = Path(project_root).resolve()
    environment = {
        "PROJECT_ROOT": str(root),
        "ACDC_ROOT": "ACDC_ROOT_NOT_USED_BY_VALIDATION",
    }
    config = load_dyna3dgr_config(root / "configs" / "dyna3dgr_reference.yaml", environment)
    availability = Dyna3DGRBaseline(config).availability()
    reasons = []
    if not availability.upstream_present:
        reasons.append("The pinned Dyna3DGR submodule is unavailable.")
    if not availability.revision_matches:
        reasons.append("The Dyna3DGR submodule revision does not match the project pin.")
    if not availability.cuda_available:
        reasons.append("PyTorch cannot access CUDA.")
    if not availability.intensity_source_available:
        reasons.append(
            "The official volumetric CUDA source is absent at the upstream-declared path."
        )
    return CustomRasterizerStatus(
        usable=not reasons,
        upstream_root=str(config.upstream_root),
        intensity_source=availability.intensity_source,
        reasons=tuple(reasons),
    )


def load_custom_rasterizer(project_root: str | Path):
    """Load the custom backend only after non-invasive prerequisite checks pass."""

    from sparsecardiogs.render import Dyna3DGRVolumetricBackend

    status = custom_rasterizer_status(project_root)
    if not status.usable:
        details = " ".join(status.reasons)
        raise RuntimeError(f"Custom volumetric rasterizer is unavailable. {details}")
    return Dyna3DGRVolumetricBackend.from_upstream(status.upstream_root)


def sparse_cuda_rasterizer_status(_project_root: str | Path) -> SparseCudaRasterizerStatus:
    """Inspect sparse CUDA build prerequisites without compiling an extension."""

    from sparsecardiogs.render.cuda import extension_status

    status = extension_status()
    return SparseCudaRasterizerStatus(
        usable=status.usable,
        cuda_available=status.cuda_available,
        cuda_home=status.cuda_home,
        ninja_available=status.ninja_available,
        extension_imported=status.extension_imported,
        source_paths=status.source_paths,
        reasons=status.reasons,
    )


def load_sparse_cuda_rasterizer(project_root: str | Path):
    """Explicitly build/load the project-owned renderer for a strict CUDA request."""

    del project_root
    from sparsecardiogs.render.cuda import SparseCudaVolumetricBackend

    status = sparse_cuda_rasterizer_status(".")
    if not status.usable:
        raise RuntimeError(
            "SparseCardioGS custom volumetric CUDA backend is unavailable. "
            + " ".join(status.reasons)
        )
    return SparseCudaVolumetricBackend.from_compiled()
