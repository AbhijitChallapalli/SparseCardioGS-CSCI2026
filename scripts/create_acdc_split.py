"""Create the deterministic ACDC development and locked-evaluation manifests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    from sparsecardiogs.data.splits import (
        DEFAULT_SPLIT_SEED,
        create_stratified_split,
        load_subject_groups,
        write_split_artifacts,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "splits")
    parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    groups = load_subject_groups(args.raw_root)
    split = create_stratified_split(groups, seed=args.seed)
    paths = write_split_artifacts(split, args.output_dir, overwrite=args.overwrite)
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
