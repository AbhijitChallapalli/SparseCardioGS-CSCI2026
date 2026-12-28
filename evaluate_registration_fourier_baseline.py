"""Evaluate an authenticated registration/Fourier initialization without optimization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--backend", choices=("reference", "cuda"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    from sparsecardiogs.registration_fourier_baseline import (
        evaluate_registration_fourier_baseline,
    )

    result = evaluate_registration_fourier_baseline(
        args.config,
        subject_value=args.subject,
        backend_name=args.backend,
        project_root=PROJECT_ROOT,
        output_directory=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
