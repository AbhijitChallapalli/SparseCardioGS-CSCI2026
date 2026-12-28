"""Evaluate all phases of one completed SparseCardioGS subject run without optimization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("reference", "cuda"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Exclusive evaluation directory (default: RUN_DIR/evaluation)",
    )
    parser.add_argument(
        "--no-visualizations",
        action="store_true",
        help="Skip PNG exports while retaining all numeric evaluation outputs",
    )
    return parser


def main() -> int:
    from sparsecardiogs.evaluation import evaluate_subject_run

    args = build_parser().parse_args()
    result = evaluate_subject_run(
        args.run_dir,
        backend_name=args.backend,
        project_root=PROJECT_ROOT,
        checkpoint=args.checkpoint,
        output_directory=args.output_dir,
        export_visualizations=not args.no_visualizations,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
