"""Diagnose, explicitly build, and sanity-check the SparseCardioGS CUDA renderer."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def _sanity_check(backend) -> dict[str, object]:
    import torch

    from sparsecardiogs.render import CoverageAwareVolumeRenderer

    device = torch.device("cuda")
    renderer = CoverageAwareVolumeRenderer(backend, output_shape=(8, 8, 8), support_sigma=3.0)
    means = torch.tensor([[3.5, 4.0, 3.7], [2.1, 2.6, 3.2]], device=device, requires_grad=True)
    scales = torch.tensor([[1.0, 1.2, 0.8], [0.9, 0.7, 1.4]], device=device, requires_grad=True)
    quaternions = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.9239, 0.0, 0.0, 0.3827]],
        device=device,
        requires_grad=True,
    )
    intensities = torch.tensor([[0.7], [0.3]], device=device, requires_grad=True)
    result = renderer(means, scales, quaternions, intensities)
    result.volume.square().mean().backward()
    gradients = {
        name: parameter.grad is not None and bool(torch.isfinite(parameter.grad).all().item())
        for name, parameter in {
            "means": means,
            "scales": scales,
            "quaternions": quaternions,
            "intensities": intensities,
        }.items()
    }
    return {
        "forward_finite": bool(torch.isfinite(result.volume).all().item()),
        "backward_finite": all(gradients.values()),
        "gradient_finite": gradients,
        "output_shape": list(result.volume.shape),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build", action="store_true", help="Explicitly compile/load the extension."
    )
    parser.add_argument(
        "--sanity-check", action="store_true", help="Run one CUDA forward/backward pass."
    )
    parser.add_argument("--verbose", action="store_true", help="Show native build output.")
    args = parser.parse_args()
    if args.sanity_check and not args.build:
        parser.error("--sanity-check requires --build")

    from sparsecardiogs.environment import environment_report
    from sparsecardiogs.render.cuda import extension_status

    report: dict[str, object] = {
        "environment": environment_report(),
        "torch_cuda_arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST"),
        "extension_status": extension_status().to_dict(),
    }
    if not args.build:
        report["result"] = "diagnostics_only"
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if not report["extension_status"]["usable"]:
        report["result"] = "blocked_prerequisites"
        print(json.dumps(report, indent=2, sort_keys=True))
        return 2

    try:
        from sparsecardiogs.render import SparseCudaVolumetricBackend

        backend = SparseCudaVolumetricBackend.from_compiled(verbose=args.verbose)
        report["extension_module"] = type(backend._extension).__name__
        report["result"] = "built"
        if args.sanity_check:
            report["sanity_check"] = _sanity_check(backend)
            if (
                not report["sanity_check"]["forward_finite"]
                or not report["sanity_check"]["backward_finite"]
            ):
                report["result"] = "failed_sanity_check"
                print(json.dumps(report, indent=2, sort_keys=True))
                return 1
    except RuntimeError as error:
        report["result"] = "build_or_load_failed"
        report["error"] = str(error)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
