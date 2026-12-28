"""Evaluate leakage-proof classical temporal baselines for one gate subject."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    from sparsecardiogs.temporal_baselines import evaluate_temporal_baselines

    result = evaluate_temporal_baselines(
        args.config, subject_id=args.subject, output_directory=args.output_dir
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
