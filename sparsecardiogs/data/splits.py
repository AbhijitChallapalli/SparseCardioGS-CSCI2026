"""Deterministic diagnosis-stratified ACDC cohort splits and validation."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from sparsecardiogs.data.acdc import (
    TRAINING_SUBJECT_IDS,
    discover_training_subjects,
    parse_info_cfg,
)

ACDC_DIAGNOSIS_GROUPS = ("DCM", "HCM", "MINF", "NOR", "RV")
DEFAULT_SPLIT_SEED = 2026
DEVELOPMENT_PER_GROUP = 4
EVALUATION_PER_GROUP = 16
SPLIT_SCHEMA_VERSION = 1


@dataclass(frozen=True, order=True)
class SplitSubject:
    """The only patient-level fields persisted in split manifests."""

    subject_id: str
    group: str

    def to_dict(self) -> dict[str, str]:
        return {"subject_id": self.subject_id, "group": self.group}


@dataclass(frozen=True)
class StratifiedSplit:
    seed: int
    development: tuple[SplitSubject, ...]
    locked_evaluation: tuple[SplitSubject, ...]


def load_subject_groups(raw_root: str | Path) -> dict[str, str]:
    """Read diagnosis labels only from the 100 local ACDC ``Info.cfg`` files."""

    subjects = discover_training_subjects(raw_root, require_complete_cohort=True)
    groups: dict[str, str] = {}
    for subject_id, directory in subjects.items():
        info = parse_info_cfg(directory / "Info.cfg")
        if "Group" not in info:
            raise ValueError(f"Missing Group in {directory / 'Info.cfg'}")
        groups[subject_id] = info["Group"].upper()
    return groups


def _validate_subject_groups(subject_groups: Mapping[str, str]) -> None:
    identifiers = list(subject_groups)
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate ACDC subject IDs were provided")
    expected = set(TRAINING_SUBJECT_IDS)
    actual = set(identifiers)
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(
            f"Expected exactly patient001-patient100; missing={missing}, unexpected={unexpected}"
        )

    counts = Counter(subject_groups.values())
    unknown = set(counts) - set(ACDC_DIAGNOSIS_GROUPS)
    if unknown:
        raise ValueError(f"Unknown ACDC diagnosis groups: {sorted(unknown)}")
    expected_counts = {group: 20 for group in ACDC_DIAGNOSIS_GROUPS}
    if dict(sorted(counts.items())) != expected_counts:
        raise ValueError(
            f"Expected 20 subjects in each diagnosis group; observed {dict(sorted(counts.items()))}"
        )


def _seed_rank(seed: int, group: str, subject_id: str) -> str:
    payload = f"{seed}:{group}:{subject_id}".encode()
    return hashlib.sha256(payload).hexdigest()


def create_stratified_split(
    subject_groups: Mapping[str, str], *, seed: int = DEFAULT_SPLIT_SEED
) -> StratifiedSplit:
    """Select four development cases per group with stable seeded SHA-256 ranking."""

    _validate_subject_groups(subject_groups)
    development: list[SplitSubject] = []
    evaluation: list[SplitSubject] = []
    for group in ACDC_DIAGNOSIS_GROUPS:
        group_subjects = sorted(
            (subject_id for subject_id, diagnosis in subject_groups.items() if diagnosis == group),
            key=lambda subject_id: (_seed_rank(seed, group, subject_id), subject_id),
        )
        development.extend(SplitSubject(subject_id, group) for subject_id in group_subjects[:4])
        evaluation.extend(SplitSubject(subject_id, group) for subject_id in group_subjects[4:])

    split = StratifiedSplit(
        seed=seed,
        development=tuple(sorted(development)),
        locked_evaluation=tuple(sorted(evaluation)),
    )
    validate_split(split)
    return split


def _counts(subjects: Iterable[SplitSubject]) -> dict[str, int]:
    return dict(sorted(Counter(subject.group for subject in subjects).items()))


def validate_split(split: StratifiedSplit) -> None:
    """Enforce exclusivity, completeness, uniqueness, size, and diagnosis balance."""

    development_ids = [subject.subject_id for subject in split.development]
    evaluation_ids = [subject.subject_id for subject in split.locked_evaluation]
    if len(development_ids) != 20 or len(evaluation_ids) != 80:
        raise ValueError(
            f"Expected 20 development and 80 evaluation subjects; received "
            f"{len(development_ids)} and {len(evaluation_ids)}"
        )
    if len(development_ids) != len(set(development_ids)):
        raise ValueError("Development split contains duplicate subject IDs")
    if len(evaluation_ids) != len(set(evaluation_ids)):
        raise ValueError("Locked evaluation split contains duplicate subject IDs")
    overlap = set(development_ids) & set(evaluation_ids)
    if overlap:
        raise ValueError(f"Development and evaluation splits overlap: {sorted(overlap)}")
    union = set(development_ids) | set(evaluation_ids)
    if union != set(TRAINING_SUBJECT_IDS):
        raise ValueError("Every annotated ACDC training subject must occur exactly once")

    development_counts = _counts(split.development)
    evaluation_counts = _counts(split.locked_evaluation)
    if development_counts != {group: DEVELOPMENT_PER_GROUP for group in ACDC_DIAGNOSIS_GROUPS}:
        raise ValueError(f"Development diagnosis imbalance: {development_counts}")
    if evaluation_counts != {group: EVALUATION_PER_GROUP for group in ACDC_DIAGNOSIS_GROUPS}:
        raise ValueError(f"Evaluation diagnosis imbalance: {evaluation_counts}")


def manifest(role: str, seed: int, subjects: Iterable[SplitSubject]) -> dict[str, Any]:
    return {
        "dataset": "ACDC",
        "role": role,
        "schema_version": SPLIT_SCHEMA_VERSION,
        "seed": seed,
        "stratification": "diagnosis",
        "subjects": [subject.to_dict() for subject in subjects],
    }


def load_manifest(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("schema_version") != SPLIT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported split schema in {path}")
    return payload


def split_from_manifests(
    development_manifest: Mapping[str, Any], evaluation_manifest: Mapping[str, Any]
) -> StratifiedSplit:
    """Reconstruct and validate a split from its two persisted manifests."""

    if development_manifest.get("role") != "development":
        raise ValueError("Development manifest has the wrong role")
    if evaluation_manifest.get("role") != "locked_evaluation":
        raise ValueError("Evaluation manifest has the wrong role")
    if development_manifest.get("seed") != evaluation_manifest.get("seed"):
        raise ValueError("Split manifests record different seeds")
    split = StratifiedSplit(
        seed=int(development_manifest["seed"]),
        development=tuple(SplitSubject(**subject) for subject in development_manifest["subjects"]),
        locked_evaluation=tuple(
            SplitSubject(**subject) for subject in evaluation_manifest["subjects"]
        ),
    )
    validate_split(split)
    return split


def write_csv_audit(split: StratifiedSplit, stream: TextIO) -> None:
    writer = csv.DictWriter(
        stream,
        fieldnames=("subject_id", "group", "role", "seed"),
        lineterminator="\n",
    )
    writer.writeheader()
    for role, subjects in (
        ("development", split.development),
        ("locked_evaluation", split.locked_evaluation),
    ):
        for subject in subjects:
            writer.writerow(
                {
                    "subject_id": subject.subject_id,
                    "group": subject.group,
                    "role": role,
                    "seed": split.seed,
                }
            )


def _atomic_write_text(path: Path, contents: str, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing split artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}-",
            delete=False,
        ) as temporary:
            temporary.write(contents)
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_split_artifacts(
    split: StratifiedSplit, output_directory: str | Path, *, overwrite: bool = False
) -> tuple[Path, Path, Path]:
    """Atomically write the two JSON manifests and one combined CSV audit."""

    validate_split(split)
    output = Path(output_directory)
    development_path = output / "acdc_dev20.json"
    evaluation_path = output / "acdc_eval80.json"
    audit_path = output / "acdc_split_audit.csv"
    if not overwrite:
        existing = [
            path for path in (development_path, evaluation_path, audit_path) if path.exists()
        ]
        if existing:
            raise FileExistsError(f"Refusing to overwrite split artifacts: {existing}")
    development_json = json.dumps(manifest("development", split.seed, split.development), indent=2)
    evaluation_json = json.dumps(
        manifest("locked_evaluation", split.seed, split.locked_evaluation),
        indent=2,
    )
    from io import StringIO

    audit_stream = StringIO(newline="")
    write_csv_audit(split, audit_stream)
    _atomic_write_text(development_path, development_json + "\n", overwrite=overwrite)
    _atomic_write_text(evaluation_path, evaluation_json + "\n", overwrite=overwrite)
    _atomic_write_text(audit_path, audit_stream.getvalue(), overwrite=overwrite)
    return development_path, evaluation_path, audit_path
