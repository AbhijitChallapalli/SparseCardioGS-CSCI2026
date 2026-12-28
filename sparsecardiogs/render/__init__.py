"""Coverage-aware volumetric Gaussian rendering without camera projection."""

from sparsecardiogs.render.cuda import (
    SparseCudaExtensionStatus,
    SparseCudaVolumetricBackend,
    load_sparse_cuda_extension,
)
from sparsecardiogs.render.cuda import (
    extension_status as sparse_cuda_extension_status,
)
from sparsecardiogs.render.semantic import SemanticRenderResult, SemanticVolumeRenderer
from sparsecardiogs.render.volumetric import (
    CoverageAwareVolumeRenderer,
    Dyna3DGRVolumetricBackend,
    RenderResult,
    TorchVolumetricBackend,
    benchmark_renderer,
    physical_voxel_grid,
)

__all__ = [
    "CoverageAwareVolumeRenderer",
    "Dyna3DGRVolumetricBackend",
    "RenderResult",
    "SemanticRenderResult",
    "SemanticVolumeRenderer",
    "SparseCudaExtensionStatus",
    "SparseCudaVolumetricBackend",
    "TorchVolumetricBackend",
    "benchmark_renderer",
    "physical_voxel_grid",
    "sparse_cuda_extension_status",
    "load_sparse_cuda_extension",
]
