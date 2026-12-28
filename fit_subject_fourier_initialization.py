"""Fit one subject's observed registration fields to the frozen Fourier motion basis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--registration-artifact", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    from sparsecardiogs.gate_fourier import fit_subject_fourier_initialization

    result = fit_subject_fourier_initialization(
        args.config,
        stage1_run_directory=args.run_dir,
        registration_artifact_directory=args.registration_artifact,
        subject_id=args.subject,
        output_directory=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
