"""Generate immutable observed-phase registration pseudo-correspondence for patient001."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Optional artifact directory. When omitted, use "
            "registration.artifact_output from the resolved configuration."
        ),
    )
    return parser


def main() -> int:
    from sparsecardiogs.workflows import generate_observed_registration_fields

    args = build_parser().parse_args()
    result = generate_observed_registration_fields(
        args.config,
        subject_value=args.subject,
        output_directory=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
