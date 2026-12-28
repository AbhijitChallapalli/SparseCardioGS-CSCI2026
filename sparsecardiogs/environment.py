"""Runtime and source-version diagnostics without mandatory GPU dependencies."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _git_commit() -> str | None:
    repository = Path(__file__).resolve().parents[1]
    try:
        result = subprocess.run(
            ["git", "-C", str(repository), "rev-parse", "HEAD"],
            capture_output=True,
            check=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _command_report(candidates: tuple[str, ...], arguments: tuple[str, ...]) -> dict[str, Any]:
    executable = next(
        (located for candidate in candidates if (located := shutil.which(candidate))), None
    )
    if executable is None:
        return {"available": False, "executable": None, "version": None}
    version: str | None = None
    try:
        result = subprocess.run(
            [executable, *arguments],
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
        combined = "\n".join(
            part.strip() for part in (result.stdout, result.stderr) if part.strip()
        )
        version = combined or None
    except (OSError, subprocess.SubprocessError, UnicodeError):
        pass
    return {"available": True, "executable": executable, "version": version}


def environment_report() -> dict[str, Any]:
    """Return reproducibility metadata, tolerating absent PyTorch and CUDA."""

    report: dict[str, Any] = {
        "operating_system": platform.platform(),
        "python_version": platform.python_version(),
        "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
        "pytorch_version": None,
        "cuda_runtime_version": None,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_compute_capability": None,
        "gpu_total_vram_bytes": None,
        "nvcc": _command_report(("nvcc",), ("--version",)),
        "cpp_compiler": _command_report(("cl", "g++", "clang++", "c++"), ("--version",)),
        "ninja": _command_report(("ninja",), ("--version",)),
        "git_commit": _git_commit(),
    }

    try:
        import torch
    except (ImportError, OSError):
        return report

    report["pytorch_version"] = torch.__version__
    report["cuda_runtime_version"] = torch.version.cuda
    try:
        report["cuda_available"] = bool(torch.cuda.is_available())
        if report["cuda_available"]:
            device = torch.cuda.current_device()
            properties = torch.cuda.get_device_properties(device)
            report["gpu_name"] = properties.name
            report["gpu_compute_capability"] = list(torch.cuda.get_device_capability(device))
            report["gpu_total_vram_bytes"] = int(properties.total_memory)
    except (RuntimeError, AssertionError):
        # A partially configured driver should not make diagnostics or package import fail.
        pass
    return report


def main() -> int:
    """Print the environment report as stable, machine-readable JSON."""

    print(json.dumps(environment_report(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
