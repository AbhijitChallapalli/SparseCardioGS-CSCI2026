"""Print reproducibility metadata as JSON."""

import sys
from pathlib import Path


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))

    from sparsecardiogs.environment import main as report

    return report()


if __name__ == "__main__":
    raise SystemExit(main())
