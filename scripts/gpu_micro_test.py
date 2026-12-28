"""Run a tiny CUDA SparseCardioGS forward/backward test with explicit backend reporting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument(
        "--backend",
        choices=("reference", "cuda"),
        default="cuda",
        help="CUDA is strict and never substitutes the correctness-reference renderer.",
    )
    args = parser.parse_args()
    if not 5 <= args.iterations <= 10:
        parser.error("--iterations must be between 5 and 10")

    import torch

    from sparsecardiogs.data import ObservedPhaseDataset, create_phase_protocol
    from sparsecardiogs.environment import environment_report
    from sparsecardiogs.models import CanonicalGaussians, PeriodicGaussianDeformation
    from sparsecardiogs.optimization import (
        LearningRates,
        PatientSpecificTrainer,
        StageSchedule,
    )
    from sparsecardiogs.render import CoverageAwareVolumeRenderer
    from sparsecardiogs.runtime_validation import sparse_cuda_rasterizer_status
    from sparsecardiogs.smoke_validation import select_smoke_backend

    diagnostics = environment_report()
    rasterizer_status = sparse_cuda_rasterizer_status(PROJECT_ROOT)
    report: dict[str, object] = {
        "environment": diagnostics,
        "sparse_cuda_rasterizer": rasterizer_status.to_dict(),
        "requested_backend": args.backend,
    }
    if not diagnostics["cuda_available"]:
        report["status"] = "blocked_no_cuda"
        print(json.dumps(report, indent=2, sort_keys=True))
        return 2

    try:
        selected = select_smoke_backend(args.backend, PROJECT_ROOT)
    except RuntimeError as error:
        report["status"] = "blocked_requested_backend"
        report["backend_error"] = str(error)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 2
    backend = selected.module
    report["rasterizer_backend"] = selected.identifier

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(2026)
    count = 48
    shape = (16, 16, 8)
    extent = torch.tensor(shape, device=device, dtype=torch.float32) - 1
    means = 1 + torch.rand((count, 3), device=device, generator=generator) * (extent - 2)
    scales = torch.full((count, 3), 1.2, device=device)
    quaternions = torch.zeros((count, 4), device=device)
    quaternions[:, 0] = 1
    labels = (torch.arange(count, device=device) % 3 + 1).to(torch.int64)
    canonical = CanonicalGaussians(
        mu=means.clone(),
        log_scale=scales.log(),
        quaternion=quaternions.clone(),
        intensity=torch.full((count, 1), 0.2, device=device),
        semantic_label=labels,
        source_voxel=means.clone(),
    )
    deformation = PeriodicGaussianDeformation(
        canonical,
        node_count=12,
        neighbors=8,
        time_frequencies=6,
        hidden_dimension=128,
    ).to(device)
    renderer = CoverageAwareVolumeRenderer(backend, output_shape=shape, support_sigma=3.0)
    with torch.no_grad():
        target = renderer(
            means,
            scales,
            quaternions,
            torch.full((count, 1), 0.75, device=device),
        ).volume
    cine = np.repeat(target.detach().cpu().numpy()[..., None], 8, axis=-1).astype(np.float32)
    protocol = create_phase_protocol(8, 0, 4, 4, unseen_es=True, seed=2026)
    observed = ObservedPhaseDataset(cine, protocol)
    trainer = PatientSpecificTrainer(
        observed,
        deformation,
        renderer,
        schedule=StageSchedule(0, 0, args.iterations),
        learning_rates=LearningRates(intensity=5e-2),
        roi_mask=torch.ones(shape, device=device),
        seed=2026,
        synthetic_test_mode=True,
    )
    endpoint_error = max(
        float(deformation.node_delta(torch.tensor(value, device=device)).detach().abs().max())
        for value in (0.0, 1.0)
    )
    results = trainer.fit()
    gradient_names = {
        "means": canonical.mu,
        "scales": canonical.log_scale,
        "intensities": canonical.intensity,
        "motion_output": deformation.motion_mlp.output.weight,
    }
    gradient_status = {
        name: bool(parameter.grad is not None and torch.isfinite(parameter.grad).all().item())
        for name, parameter in gradient_names.items()
    }
    report.update(
        {
            "status": "passed_with_backend_reported_above",
            "device": str(device),
            "volume_shape": list(shape),
            "gaussians": count,
            "control_nodes": 12,
            "iterations": args.iterations,
            "periodic_endpoint_max_error": endpoint_error,
            "initial_loss": float(results[0].losses.total.detach().cpu()),
            "final_loss": float(results[-1].losses.total.detach().cpu()),
            "finite_gradients": gradient_status,
        }
    )
    passed = endpoint_error <= 1e-6 and all(gradient_status.values())
    if not passed:
        report["status"] = "failed_numerical_validation"
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
