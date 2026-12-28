"""Preflight or execute one permanently fixed locked80 K=6 array task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--array-index", type=int, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--pre-data-retry-incident",
        choices=["169708"],
        help="Authorize only the documented pre-data failures from Slurm array 169708.",
    )
    args = parser.parse_args()
    from sparsecardiogs.locked80_experiment import run_locked80_task

    result = run_locked80_task(
        args.array_index,
        args.run_root,
        project_root=PROJECT_ROOT,
        execute=args.execute,
        resume=args.resume,
        pre_data_retry_incident=args.pre_data_retry_incident,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
