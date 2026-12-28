"""Dataset construction and audit reporting for the ACDC full-cine pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from sparsecardiogs.config import load_config
from sparsecardiogs.data.acdc import ACDCDataset, ACDCSubject
from sparsecardiogs.data.authorization import authorize_subject_manifest
from sparsecardiogs.data.preprocessing import PreprocessingConfig


def dataset_from_config(
    path: str | Path,
    *,
    env: Mapping[str, str] | None = None,
    require_complete_cohort: bool | None = None,
) -> ACDCDataset:
    """Construct an ACDC dataset from an environment-expanded YAML file."""

    config = load_config(path, env=env)
    return dataset_from_mapping(config, require_complete_cohort=require_complete_cohort)


def dataset_from_mapping(
    config: Mapping[str, Any],
    *,
    require_complete_cohort: bool | None = None,
) -> ACDCDataset:
    """Construct an ACDC dataset from an already resolved configuration mapping."""

    try:
        dataset_config = config["dataset"]
        preprocessing_config = config["preprocessing"]
        normalization = preprocessing_config.get("intensity_normalization", "global_minmax")
        temporal_anchor = preprocessing_config.get("temporal_anchor", "ED")
        if normalization != "global_minmax":
            raise ValueError("Only deterministic global_minmax normalization is supported")
        if temporal_anchor != "ED":
            raise ValueError("Only ED temporal anchoring is supported")
        configured_complete = bool(dataset_config.get("require_complete_cohort", True))
        complete = (
            configured_complete if require_complete_cohort is None else require_complete_cohort
        )
        preprocessing = PreprocessingConfig(
            target_spacing=tuple(float(value) for value in preprocessing_config["target_spacing"]),
            target_shape=tuple(int(value) for value in preprocessing_config["target_shape"]),
        )
        authorized_subject_ids = None
        subject_manifest = dataset_config.get("subject_manifest")
        if subject_manifest is not None:
            _, manifest = authorize_subject_manifest(config)
            authorized_subject_ids = tuple(item["subject_id"] for item in manifest["subjects"])
        return ACDCDataset(
            raw_root=dataset_config["raw_root"],
            cache_root=dataset_config["cache_root"],
            preprocessing=preprocessing,
            require_complete_cohort=complete,
            authorized_subject_ids=authorized_subject_ids,
        )
    except KeyError as error:
        raise ValueError(f"Missing ACDC pipeline configuration key: {error}") from error


def audit_record(subject: ACDCSubject) -> dict[str, Any]:
    """Build one stable, JSON-serializable subject audit record."""

    metadata = subject.metadata
    return {
        "subject_id": metadata.subject_id,
        "diagnosis": metadata.diagnosis,
        "T": metadata.frame_count,
        "original_shape": list(metadata.original_shape[:3]),
        "processed_shape": list(metadata.processed_shape[:3]),
        "ED": metadata.ed_frame,
        "ES": metadata.es_frame,
        "ed_reindexed_index": 0,
        "es_reindexed_index": metadata.es_reindexed_index,
        "spacing": list(metadata.original_spacing),
        "processed_spacing": list(metadata.processed_spacing),
        "original_intensity_range": list(metadata.original_intensity_range),
        "intensity_range": list(metadata.processed_intensity_range),
        "segmentation_audit": {
            stage: dict(values) for stage, values in subject.segmentation_audits.items()
        },
    }


def audit_dataset(
    dataset: ACDCDataset,
    subject_ids: Iterable[str] | None = None,
    *,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    """Load requested subjects and return deterministic audit records."""

    selected = dataset.subject_ids if subject_ids is None else tuple(subject_ids)
    return [
        audit_record(dataset.load_subject(subject_id, use_cache=use_cache))
        for subject_id in selected
    ]


def _format_value(value: Any) -> str:
    if isinstance(value, list):
        return "x".join(f"{item:g}" if isinstance(item, float) else str(item) for item in value)
    return "-" if value is None else str(value)


def write_table(records: Sequence[Mapping[str, Any]], stream: TextIO) -> None:
    """Write a compact human-readable audit table."""

    columns = (
        "subject_id",
        "diagnosis",
        "T",
        "original_shape",
        "processed_shape",
        "ED",
        "ES",
        "spacing",
        "intensity_range",
    )
    rows = [[_format_value(record[column]) for column in columns] for record in records]
    widths = [
        max(len(column), *(len(row[index]) for row in rows)) if rows else len(column)
        for index, column in enumerate(columns)
    ]
    print(
        "  ".join(column.ljust(widths[index]) for index, column in enumerate(columns)), file=stream
    )
    print("  ".join("-" * width for width in widths), file=stream)
    for row in rows:
        print("  ".join(value.ljust(widths[index]) for index, value in enumerate(row)), file=stream)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/acdc_full_cine.yaml"),
    )
    parser.add_argument("--subjects", nargs="+", help="Subject IDs, for example 001 002.")
    parser.add_argument("--no-cache", action="store_true", help="Do not read or write cache files.")
    parser.add_argument("--json", action="store_true", help="Emit JSON Lines instead of a table.")
    args = parser.parse_args(argv)

    dataset = dataset_from_config(args.config)
    records = audit_dataset(dataset, args.subjects, use_cache=not args.no_cache)
    if args.json:
        for record in records:
            print(json.dumps(record, sort_keys=True))
    else:
        write_table(records, stream=sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
