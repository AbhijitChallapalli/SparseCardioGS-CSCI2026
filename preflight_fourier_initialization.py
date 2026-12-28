"""Verify authenticated observed-registration Fourier initialization without training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage1-source-run-dir", type=Path, required=True)
    parser.add_argument("--fourier-initialization", type=Path, required=True)
    parser.add_argument("--registration-artifact", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--backend", choices=("reference", "cuda"), required=True)
    return parser


def main() -> int:
    from sparsecardiogs.workflows import preflight_fourier_initialization

    args = build_parser().parse_args()
    result = preflight_fourier_initialization(
        args.config,
        subject_value=args.subject,
        backend_name=args.backend,
        project_root=PROJECT_ROOT,
        stage1_source_run=args.stage1_source_run_dir,
        fourier_initialization=args.fourier_initialization,
        registration_artifact=args.registration_artifact,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
