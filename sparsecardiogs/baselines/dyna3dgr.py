"""Configuration-driven adapter for the unmodified Dyna3DGR submodule.

This module never imports Dyna3DGR. Upstream imports eagerly initialize CUDA extensions,
so availability is established with filesystem and module-spec checks first.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sparsecardiogs.config import load_config


class BaselineUnavailableError(RuntimeError):
    """Raised when the pinned upstream baseline cannot run faithfully."""


@dataclass(frozen=True)
class Dyna3DGRConfig:
    """Resolved inputs for one upstream Dyna3DGR invocation."""

    upstream_root: Path
    revision: str
    entrypoint: str
    dataset_root: Path
    acdc_info: Path
    model_path: Path
    result_path: Path
    group: int
    label: int

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> Dyna3DGRConfig:
        """Create a validated baseline configuration from loaded YAML."""

        try:
            baseline = config["baseline"]
            data = config["data"]
            output = config["output"]
            invocation = config["invocation"]
            if baseline["name"] != "dyna3dgr":
                raise ValueError("baseline.name must be 'dyna3dgr'")
            label = int(invocation["label"])
            if label not in {1, 2, 3, 4}:
                raise ValueError("invocation.label must be one of 1, 2, 3, or 4")
            group = int(invocation["group"])
            if group < 0:
                raise ValueError("invocation.group must be non-negative")
            upstream_root = Path(baseline["upstream_root"])
            project_root = upstream_root.parents[1]
            dataset_root = Path(data["dataset_root"])
            acdc_info = Path(data["acdc_info"])
            if not acdc_info.is_absolute():
                acdc_info = dataset_root / acdc_info
            model_path = Path(output["model_path"])
            if not model_path.is_absolute():
                model_path = project_root / model_path
            result_path = Path(output["result_path"])
            if not result_path.is_absolute():
                result_path = project_root / result_path
            return cls(
                upstream_root=upstream_root,
                revision=str(baseline["revision"]),
                entrypoint=str(baseline.get("entrypoint", "train.py")),
                dataset_root=dataset_root,
                acdc_info=acdc_info,
                model_path=model_path,
                result_path=result_path,
                group=group,
                label=label,
            )
        except KeyError as error:
            raise ValueError(f"Missing Dyna3DGR configuration key: {error}") from error


@dataclass(frozen=True)
class Dyna3DGRAvailability:
    """Non-invasive status of upstream runtime prerequisites."""

    ready: bool
    upstream_present: bool
    revision_matches: bool
    detected_revision: str | None
    torch_available: bool
    cuda_available: bool
    simple_knn_extension_available: bool
    projection_extension_available: bool
    intensity_source: str | None
    intensity_source_available: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable status mapping."""

        return asdict(self)


def load_dyna3dgr_config(path: str | Path, env: Mapping[str, str] | None = None) -> Dyna3DGRConfig:
    """Load and resolve a Dyna3DGR baseline YAML configuration."""

    return Dyna3DGRConfig.from_mapping(load_config(path, env=env))


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _git_revision(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            check=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _upstream_intensity_source(root: Path) -> Path | None:
    """Read the source path declared by upstream without importing its JIT module."""

    loader = root / "utils" / "Compute_intensity.py"
    try:
        contents = loader.read_text(encoding="utf-8")
    except OSError:
        return None

    marker = "sources=["
    start = contents.find(marker)
    if start < 0:
        return None
    quoted = contents.find("'", start + len(marker))
    end = contents.find("'", quoted + 1)
    if quoted < 0 or end < 0:
        return None
    return Path(contents[quoted + 1 : end])


class Dyna3DGRBaseline:
    """Invoke the pinned upstream CLI without importing or modifying upstream code."""

    def __init__(self, config: Dyna3DGRConfig):
        self.config = config

    def availability(self) -> Dyna3DGRAvailability:
        """Inspect baseline prerequisites without triggering CUDA compilation."""

        root = self.config.upstream_root
        upstream_present = (root / self.config.entrypoint).is_file()
        detected_revision = _git_revision(root) if upstream_present else None
        revision_matches = detected_revision == self.config.revision
        torch_available = _module_available("torch")
        cuda_available = False
        if torch_available:
            try:
                import torch

                cuda_available = torch.cuda.is_available()
            except (ImportError, OSError, RuntimeError, AssertionError):
                pass

        intensity_source_path = _upstream_intensity_source(root) if upstream_present else None
        intensity_source_available = bool(
            intensity_source_path is not None and intensity_source_path.is_file()
        )
        simple_knn_available = _module_available("simple_knn._C")
        projection_available = _module_available("diff_gaussian_rasterization._C")

        reasons: list[str] = []
        if not upstream_present:
            reasons.append("Dyna3DGR submodule is not initialized or train.py is missing.")
        if upstream_present and not revision_matches:
            reasons.append(
                f"Upstream revision is {detected_revision!r}; expected {self.config.revision!r}."
            )
        if not torch_available:
            reasons.append("PyTorch is not installed.")
        elif not cuda_available:
            reasons.append("PyTorch cannot access a CUDA device.")
        if not simple_knn_available:
            reasons.append(
                "simple_knn._C is unavailable; its source is absent from the pinned "
                "upstream checkout."
            )
        if intensity_source_path is None:
            reasons.append(
                "The upstream volumetric intensity CUDA source declaration was not found."
            )
        elif not intensity_source_available:
            reasons.append(
                "The upstream volumetric intensity CUDA source does not exist at its declared "
                "path: "
                f"{intensity_source_path}"
            )

        ready = not reasons
        return Dyna3DGRAvailability(
            ready=ready,
            upstream_present=upstream_present,
            revision_matches=revision_matches,
            detected_revision=detected_revision,
            torch_available=torch_available,
            cuda_available=cuda_available,
            simple_knn_extension_available=simple_knn_available,
            projection_extension_available=projection_available,
            intensity_source=str(intensity_source_path) if intensity_source_path else None,
            intensity_source_available=intensity_source_available,
            reasons=tuple(reasons),
        )

    def build_command(self, python_executable: str = sys.executable) -> list[str]:
        """Build the exact upstream CLI invocation from project configuration."""

        config = self.config
        return [
            python_executable,
            config.entrypoint,
            "--data_root",
            str(config.dataset_root),
            "--acdc_info",
            str(config.acdc_info),
            "--model_path",
            str(config.model_path),
            "--result_path",
            str(config.result_path),
            "--group",
            str(config.group),
            "--label",
            str(config.label),
        ]

    def run(
        self,
        *,
        python_executable: str = sys.executable,
        extra_args: Sequence[str] = (),
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        """Run unmodified upstream training after strict prerequisite checks."""

        availability = self.availability()
        if not availability.ready:
            details = "\n- ".join(availability.reasons)
            raise BaselineUnavailableError(f"Dyna3DGR is unavailable:\n- {details}")

        self.config.model_path.mkdir(parents=True, exist_ok=True)
        self.config.result_path.mkdir(parents=True, exist_ok=True)
        command = [*self.build_command(python_executable), *extra_args]
        return subprocess.run(
            command,
            cwd=self.config.upstream_root,
            check=check,
            text=True,
        )


def _shell_command(command: Sequence[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(command)
    return " ".join(shlex.quote(part) for part in command)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--python", default=sys.executable, dest="python_executable")
    parser.add_argument("--run", action="store_true", help="Execute upstream training.")
    args, extra_args = parser.parse_known_args(argv)

    baseline = Dyna3DGRBaseline(load_dyna3dgr_config(args.config))
    availability = baseline.availability()
    print(json.dumps(availability.to_dict(), indent=2, sort_keys=True))
    print(_shell_command([*baseline.build_command(args.python_executable), *extra_args]))

    if not args.run:
        return 0 if availability.ready else 2
    try:
        result = baseline.run(
            python_executable=args.python_executable,
            extra_args=extra_args,
        )
    except BaselineUnavailableError as error:
        print(error, file=sys.stderr)
        return 2
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
