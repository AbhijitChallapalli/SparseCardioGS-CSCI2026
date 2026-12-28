"""SparseCardioGS shared package.

The package root deliberately avoids importing PyTorch or future CUDA extensions so it is
safe to import on CPU-only development machines.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
