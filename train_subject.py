"""Train exactly one tracked SparseCardioGS subject without held-out target access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--backend", choices=("reference", "cuda"), required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        help="Resume explicitly from a checkpoint path, or latest.pt when no path is given.",
    )
    return parser


def main() -> int:
    from sparsecardiogs.workflows import train_subject

    args = build_parser().parse_args()
    result = train_subject(
        args.config,
        subject_value=args.subject,
        backend_name=args.backend,
        project_root=PROJECT_ROOT,
        run_directory=args.run_dir,
        resume_checkpoint=args.resume,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
