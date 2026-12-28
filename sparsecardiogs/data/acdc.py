"""Immutable ACDC full-cine loading, temporal indexing, preprocessing, and caching."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.affines import voxel_sizes
from numpy.typing import NDArray

from sparsecardiogs.data.preprocessing import (
    PreprocessingConfig,
    centered_target_affine,
    normalize_intensity,
    resample_cine,
    resample_spatial,
)
from sparsecardiogs.data.segmentation import (
    audits_to_jsonable,
    segmentation_audit,
    validate_acdc_segmentation,
)

LABELS: Mapping[int, str] = {
    0: "background",
    1: "right_ventricle",
    2: "myocardium",
    3: "left_ventricle",
}
TRAINING_SUBJECT_IDS = tuple(f"{index:03d}" for index in range(1, 101))
CACHE_SCHEMA_VERSION = 2
_SUBJECT_PATTERN = re.compile(r"patient(?P<subject_id>\d{3})$")


@dataclass(frozen=True)
class TemporalIndexMap:
    """Reversible mapping between original and ED-anchored zero-based indices."""

    reindexed_to_original: tuple[int, ...]
    original_to_reindexed: tuple[int, ...]

    @classmethod
    def from_ed(cls, frame_count: int, ed_original_index: int) -> TemporalIndexMap:
        if frame_count <= 0:
            raise ValueError("frame_count must be positive")
        if not 0 <= ed_original_index < frame_count:
            raise IndexError("ED index is outside the cine sequence")
        forward = tuple(range(ed_original_index, frame_count)) + tuple(range(ed_original_index))
        inverse = [0] * frame_count
        for reindexed, original in enumerate(forward):
            inverse[original] = reindexed
        return cls(forward, tuple(inverse))

    def to_original(self, reindexed_index: int) -> int:
        return self.reindexed_to_original[reindexed_index]

    def to_reindexed(self, original_index: int) -> int:
        return self.original_to_reindexed[original_index]


@dataclass(frozen=True)
class SubjectMetadata:
    """Clinical, temporal, and physical metadata retained for one ACDC subject."""

    subject_id: str
    diagnosis: str | None
    ed_frame: int
    es_frame: int
    ed_original_index: int
    es_original_index: int
    es_reindexed_index: int
    frame_count: int
    original_shape: tuple[int, int, int, int]
    original_spacing: tuple[float, float, float]
    processed_shape: tuple[int, int, int, int]
    processed_spacing: tuple[float, float, float]
    original_intensity_range: tuple[float, float]
    processed_intensity_range: tuple[float, float]
    patient_info: Mapping[str, str]


@dataclass(frozen=True)
class ACDCSubject:
    """A preprocessed ED-anchored full cine and its ED/ES reference masks."""

    volume: NDArray[np.float32]
    ed_mask: NDArray[np.uint8]
    es_mask: NDArray[np.uint8]
    metadata: SubjectMetadata
    temporal_map: TemporalIndexMap
    original_affine: NDArray[np.float64]
    ed_mask_original_affine: NDArray[np.float64]
    es_mask_original_affine: NDArray[np.float64]
    ed_mask_resampling_affine: NDArray[np.float64]
    es_mask_resampling_affine: NDArray[np.float64]
    processed_affine: NDArray[np.float64]
    segmentation_audits: Mapping[str, Mapping[str, object]]

    @property
    def voxel_volume_ml(self) -> float:
        """Processed voxel volume in milliliters for future clinical metrics."""

        return float(abs(np.linalg.det(self.processed_affine[:3, :3])) / 1000.0)


@dataclass(frozen=True)
class ACDCSubjectFiles:
    subject_id: str
    directory: Path
    info: Path
    cine: Path
    ed_image: Path
    es_image: Path
    ed_mask: Path
    es_mask: Path

    @property
    def source_paths(self) -> tuple[Path, ...]:
        paths = [self.info, self.cine, self.ed_mask, self.es_mask]
        paths.extend(path for path in (self.ed_image, self.es_image) if path.is_file())
        return tuple(paths)


def parse_info_cfg(path: str | Path) -> dict[str, str]:
    """Parse the official colon-delimited per-patient ``Info.cfg`` file."""

    metadata: dict[str, str] = {}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            key, separator, value = line.partition(":")
            if not separator or not key.strip() or not value.strip():
                raise ValueError(f"Malformed Info.cfg line {line_number} in {path}: {line!r}")
            metadata[key.strip()] = value.strip()
    for required in ("ED", "ES"):
        if required not in metadata:
            raise ValueError(f"Missing {required} in {path}")
    return metadata


def _training_root_candidates(raw_root: Path) -> tuple[Path, ...]:
    """Return supported official extraction locations without recursively searching raw data."""

    candidates = (
        raw_root / "training",
        raw_root / "database" / "training",
        raw_root,
    )
    return tuple(dict.fromkeys(candidates))


def _subjects_in_directory(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        return {}
    subjects: dict[str, Path] = {}
    for candidate in sorted(root.iterdir()):
        if not candidate.is_dir():
            continue
        match = _SUBJECT_PATTERN.fullmatch(candidate.name)
        if match and match.group("subject_id") in TRAINING_SUBJECT_IDS:
            subjects[match.group("subject_id")] = candidate
    return subjects


def discover_training_subjects(
    raw_root: str | Path, *, require_complete_cohort: bool = True
) -> dict[str, Path]:
    """Discover only official annotated training subjects ``patient001``–``patient100``."""

    resolved_root = Path(raw_root).expanduser().resolve()
    candidates = _training_root_candidates(resolved_root)
    discovered = [
        (candidate, subjects)
        for candidate in candidates
        if (subjects := _subjects_in_directory(candidate))
    ]
    if len(discovered) > 1:
        locations = ", ".join(str(candidate) for candidate, _ in discovered)
        raise ValueError(
            "Multiple ACDC training layouts contain annotated subjects; set ACDC_ROOT to one "
            f"unambiguous extraction root. Detected: {locations}"
        )
    subjects = discovered[0][1] if discovered else {}

    if require_complete_cohort:
        missing = sorted(set(TRAINING_SUBJECT_IDS) - subjects.keys())
        extra_count = len(subjects) - len(TRAINING_SUBJECT_IDS)
        if missing or extra_count:
            preview = ", ".join(missing[:5])
            suffix = "..." if len(missing) > 5 else ""
            searched = ", ".join(str(candidate) for candidate in candidates)
            raise ValueError(
                f"Expected all 100 annotated ACDC training subjects; found {len(subjects)}. "
                f"Missing: {preview}{suffix}. Resolved ACDC_ROOT: {resolved_root}. "
                f"Searched: {searched}"
            )
    return subjects


def discover_selected_training_subjects(
    raw_root: str | Path, subject_ids: tuple[str, ...]
) -> dict[str, Path]:
    """Resolve only explicitly authorized subjects without enumerating the cohort."""

    if not subject_ids or len(subject_ids) != len(set(subject_ids)):
        raise ValueError("Authorized ACDC subject IDs must be a non-empty unique sequence")
    invalid = sorted(set(subject_ids) - set(TRAINING_SUBJECT_IDS))
    if invalid:
        raise ValueError(f"Invalid authorized ACDC subject IDs: {invalid}")
    resolved_root = Path(raw_root).expanduser().resolve()
    matches = []
    for candidate in _training_root_candidates(resolved_root):
        selected = {
            subject_id: candidate / f"patient{subject_id}"
            for subject_id in subject_ids
            if (candidate / f"patient{subject_id}").is_dir()
        }
        if selected:
            matches.append((candidate, selected))
    if len(matches) > 1:
        raise ValueError("Multiple ACDC layouts contain authorized development subjects")
    subjects = matches[0][1] if matches else {}
    missing = [subject_id for subject_id in subject_ids if subject_id not in subjects]
    if missing:
        raise ValueError(f"Missing authorized ACDC development subjects: {missing}")
    return subjects


def _subject_files(subject_id: str, directory: Path) -> tuple[ACDCSubjectFiles, dict[str, str]]:
    info_path = directory / "Info.cfg"
    info = parse_info_cfg(info_path)
    ed_frame = int(info["ED"])
    es_frame = int(info["ES"])
    prefix = f"patient{subject_id}"
    files = ACDCSubjectFiles(
        subject_id=subject_id,
        directory=directory,
        info=info_path,
        cine=directory / f"{prefix}_4d.nii.gz",
        ed_image=directory / f"{prefix}_frame{ed_frame:02d}.nii.gz",
        es_image=directory / f"{prefix}_frame{es_frame:02d}.nii.gz",
        ed_mask=directory / f"{prefix}_frame{ed_frame:02d}_gt.nii.gz",
        es_mask=directory / f"{prefix}_frame{es_frame:02d}_gt.nii.gz",
    )
    missing = [str(path) for path in files.source_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing ACDC subject files: " + ", ".join(missing))
    return files, info


def _load_nifti(path: Path) -> tuple[NDArray[np.float32], NDArray[np.float64]]:
    image = nib.load(path, mmap=True)
    data = np.asarray(image.dataobj, dtype=np.float32)
    return data, np.asarray(image.affine, dtype=np.float64)


def _validate_mask(mask: NDArray[np.floating], path: Path) -> NDArray[np.uint8]:
    return validate_acdc_segmentation(mask, source=str(path))


def _mask_resampling_affine(
    *,
    cine_frame: NDArray[np.floating],
    cine_affine: NDArray[np.floating],
    mask: NDArray[np.floating],
    mask_affine: NDArray[np.floating],
    frame_path: Path,
    mask_path: Path,
) -> tuple[NDArray[np.float64], str]:
    """Resolve a header mismatch only after proving voxelwise frame correspondence."""

    cine_matrix = np.asarray(cine_affine, dtype=np.float64)
    mask_matrix = np.asarray(mask_affine, dtype=np.float64)
    if np.allclose(mask_matrix, cine_matrix, rtol=1e-5, atol=1e-5):
        return mask_matrix, "mask affine matches the 4D cine affine"
    if mask.shape != cine_frame.shape:
        raise ValueError(
            f"Mask/cine affine mismatch cannot be reconciled because shapes differ: {mask_path}"
        )
    if not frame_path.is_file():
        raise FileNotFoundError(
            "Mask/cine affine mismatch requires the zero-padded standalone frame for "
            f"voxel-grid validation: {frame_path}"
        )
    frame, _ = _load_nifti(frame_path)
    if frame.shape != cine_frame.shape or not np.allclose(frame, cine_frame, rtol=1e-5, atol=1e-5):
        raise ValueError(
            "Mask/cine affine mismatch is unsafe to reconcile because the standalone frame "
            f"does not match its 4D cine frame voxel-for-voxel: {frame_path}"
        )
    return (
        cine_matrix,
        "raw mask affine differed; used the 4D cine affine only after the zero-padded "
        "standalone image matched the original cine frame voxel-for-voxel",
    )


def _frame_index(frame_number: int, frame_count: int, label: str) -> int:
    if not 1 <= frame_number <= frame_count:
        raise ValueError(
            f"{label} frame {frame_number} is outside official one-based range 1..{frame_count}"
        )
    return frame_number - 1


def _source_fingerprint(files: ACDCSubjectFiles) -> dict[str, dict[str, int]]:
    return {
        path.name: {"size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for path in files.source_paths
    }


def _safe_cache_root(raw_root: Path, cache_root: Path) -> Path:
    raw = raw_root.resolve()
    cache = cache_root.resolve()
    try:
        cache.relative_to(raw)
    except ValueError:
        return cache
    raise ValueError(f"Cache root must be outside the raw ACDC directory: {cache}")


class ACDCDataset:
    """Read-only ACDC cohort facade with deterministic external preprocessing cache."""

    def __init__(
        self,
        raw_root: str | Path,
        cache_root: str | Path,
        *,
        preprocessing: PreprocessingConfig | None = None,
        require_complete_cohort: bool = True,
        authorized_subject_ids: tuple[str, ...] | None = None,
    ) -> None:
        self.raw_root = Path(raw_root).resolve()
        self.cache_root = _safe_cache_root(self.raw_root, Path(cache_root))
        self.preprocessing = preprocessing or PreprocessingConfig()
        self.subjects = (
            discover_selected_training_subjects(self.raw_root, authorized_subject_ids)
            if authorized_subject_ids is not None
            else discover_training_subjects(
                self.raw_root, require_complete_cohort=require_complete_cohort
            )
        )

    @property
    def subject_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.subjects))

    def _cache_directory(self) -> Path:
        parameters = {
            "schema": CACHE_SCHEMA_VERSION,
            "target_shape": self.preprocessing.target_shape,
            "target_spacing": self.preprocessing.target_spacing,
            "normalization": "global_minmax_v1",
        }
        digest = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()[:12]
        return self.cache_root / f"acdc_full_cine_v{CACHE_SCHEMA_VERSION}_{digest}"

    def _cache_path(self, subject_id: str) -> Path:
        return self._cache_directory() / f"patient{subject_id}.npz"

    def cache_path_for_subject(self, subject_id: str) -> Path:
        """Return the versioned external cache path for a normalized subject identifier."""

        normalized_id = str(subject_id).removeprefix("patient").zfill(3)
        return self._cache_path(normalized_id)

    def load_subject(self, subject_id: str, *, use_cache: bool = True) -> ACDCSubject:
        """Load and preprocess one complete cine without modifying source files."""

        normalized_id = str(subject_id).removeprefix("patient").zfill(3)
        if normalized_id not in self.subjects:
            raise KeyError(f"Subject is not in the annotated ACDC training cohort: {subject_id}")
        files, info = _subject_files(normalized_id, self.subjects[normalized_id])
        fingerprint = _source_fingerprint(files)
        cache_path = self._cache_path(normalized_id)
        if use_cache and cache_path.is_file():
            cached = self._read_cache(cache_path, fingerprint)
            if cached is not None:
                return cached

        subject = self._preprocess(files, info)
        if use_cache:
            self._write_cache(cache_path, subject, fingerprint)
        return subject

    def _preprocess(self, files: ACDCSubjectFiles, info: Mapping[str, str]) -> ACDCSubject:
        cine_original, cine_affine = _load_nifti(files.cine)
        if cine_original.ndim != 4:
            raise ValueError(
                f"Expected 4D ACDC cine at {files.cine}, received {cine_original.shape}"
            )
        frame_count = int(cine_original.shape[-1])
        declared_frames = int(info.get("NbFrame", frame_count))
        if declared_frames != frame_count:
            raise ValueError(
                f"Info.cfg declares {declared_frames} frames but NIfTI contains {frame_count}"
            )

        ed_frame = int(info["ED"])
        es_frame = int(info["ES"])
        ed_original = _frame_index(ed_frame, frame_count, "ED")
        es_original = _frame_index(es_frame, frame_count, "ES")
        temporal_map = TemporalIndexMap.from_ed(frame_count, ed_original)

        ed_mask_raw, ed_affine = _load_nifti(files.ed_mask)
        es_mask_raw, es_affine = _load_nifti(files.es_mask)
        if ed_mask_raw.ndim != 3 or es_mask_raw.ndim != 3:
            raise ValueError("ED and ES reference masks must be three-dimensional")
        ed_mask_internal = validate_acdc_segmentation(
            ed_mask_raw,
            source=str(files.ed_mask),
            require_foreground_classes=True,
        )
        es_mask_internal = _validate_mask(es_mask_raw, files.es_mask)
        ed_resampling_affine, ed_affine_note = _mask_resampling_affine(
            cine_frame=cine_original[..., ed_original],
            cine_affine=cine_affine,
            mask=ed_mask_internal,
            mask_affine=ed_affine,
            frame_path=files.ed_image,
            mask_path=files.ed_mask,
        )
        es_resampling_affine, es_affine_note = _mask_resampling_affine(
            cine_frame=cine_original[..., es_original],
            cine_affine=cine_affine,
            mask=es_mask_internal,
            mask_affine=es_affine,
            frame_path=files.es_image,
            mask_path=files.es_mask,
        )
        cine = cine_original[..., temporal_map.reindexed_to_original]

        original_shape = tuple(int(value) for value in cine.shape)
        original_spacing = tuple(float(value) for value in voxel_sizes(cine_affine))
        target_affine = centered_target_affine(
            cine_affine,
            original_shape[:3],
            self.preprocessing,
        )
        original_range = (float(cine.min()), float(cine.max()))
        processed_cine = normalize_intensity(
            resample_cine(
                cine,
                cine_affine,
                target_affine,
                self.preprocessing.target_shape,
            )
        )
        resampled_ed = resample_spatial(
            ed_mask_internal,
            ed_resampling_affine,
            target_affine,
            self.preprocessing.target_shape,
            "nearest",
        )
        resampled_es = resample_spatial(
            es_mask_internal,
            es_resampling_affine,
            target_affine,
            self.preprocessing.target_shape,
            "nearest",
        )
        processed_ed = validate_acdc_segmentation(
            resampled_ed,
            source=f"processed {files.ed_mask}",
            require_foreground_classes=True,
        )
        processed_es = _validate_mask(resampled_es, files.es_mask)
        if processed_cine.shape[:3] != processed_ed.shape:
            raise ValueError("Processed ED image and mask spatial shapes do not match")
        if np.count_nonzero(ed_mask_internal) > 0 and np.count_nonzero(processed_ed) == 0:
            raise ValueError("Centered crop/pad removed the complete ED cardiac segmentation")
        segmentation_audits = {
            "raw_nifti": segmentation_audit(ed_mask_raw, affine=ed_affine),
            "internal_array": segmentation_audit(ed_mask_internal, affine=ed_affine),
            "physical_resampling": segmentation_audit(
                resampled_ed,
                affine=target_affine,
                note=f"nearest-neighbor target-grid resampling; {ed_affine_note}",
            ),
            "crop_pad": segmentation_audit(
                processed_ed,
                affine=target_affine,
                note="crop/pad is encoded by the centered fixed-shape target grid",
            ),
            "case_temporal_reindex": segmentation_audit(
                processed_ed,
                affine=target_affine,
                note=(
                    f"official ED frame {ed_frame}, original zero-based index {ed_original}, "
                    "normalized index 0"
                ),
            ),
        }
        processed_range = (float(processed_cine.min()), float(processed_cine.max()))
        metadata = SubjectMetadata(
            subject_id=files.subject_id,
            diagnosis=info.get("Group"),
            ed_frame=ed_frame,
            es_frame=es_frame,
            ed_original_index=ed_original,
            es_original_index=es_original,
            es_reindexed_index=temporal_map.to_reindexed(es_original),
            frame_count=frame_count,
            original_shape=original_shape,
            original_spacing=original_spacing,
            processed_shape=tuple(int(value) for value in processed_cine.shape),
            processed_spacing=tuple(float(value) for value in voxel_sizes(target_affine)),
            original_intensity_range=original_range,
            processed_intensity_range=processed_range,
            patient_info=dict(info),
        )
        return ACDCSubject(
            volume=processed_cine,
            ed_mask=processed_ed,
            es_mask=processed_es,
            metadata=metadata,
            temporal_map=temporal_map,
            original_affine=cine_affine,
            ed_mask_original_affine=ed_affine,
            es_mask_original_affine=es_affine,
            ed_mask_resampling_affine=ed_resampling_affine,
            es_mask_resampling_affine=es_resampling_affine,
            processed_affine=target_affine,
            segmentation_audits=segmentation_audits,
        )

    def _write_cache(
        self,
        path: Path,
        subject: ACDCSubject,
        fingerprint: Mapping[str, Mapping[str, int]],
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": CACHE_SCHEMA_VERSION,
            "metadata": asdict(subject.metadata),
            "temporal_map": asdict(subject.temporal_map),
            "source_fingerprint": fingerprint,
            "segmentation_audits": audits_to_jsonable(subject.segmentation_audits),
        }
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=f".{path.stem}-", suffix=".npz", delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
            np.savez_compressed(
                temporary_path,
                volume=subject.volume,
                ed_mask=subject.ed_mask,
                es_mask=subject.es_mask,
                original_affine=subject.original_affine,
                ed_mask_original_affine=subject.ed_mask_original_affine,
                es_mask_original_affine=subject.es_mask_original_affine,
                ed_mask_resampling_affine=subject.ed_mask_resampling_affine,
                es_mask_resampling_affine=subject.es_mask_resampling_affine,
                processed_affine=subject.processed_affine,
                metadata_json=np.asarray(json.dumps(payload, sort_keys=True)),
            )
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _read_cache(
        self,
        path: Path,
        fingerprint: Mapping[str, Mapping[str, int]],
    ) -> ACDCSubject | None:
        try:
            with np.load(path, allow_pickle=False) as archive:
                payload = json.loads(str(archive["metadata_json"].item()))
                if payload.get("schema") != CACHE_SCHEMA_VERSION:
                    return None
                if payload.get("source_fingerprint") != fingerprint:
                    return None
                metadata_payload = payload["metadata"]
                temporal_payload = payload["temporal_map"]
                metadata = SubjectMetadata(
                    **{
                        **metadata_payload,
                        "original_shape": tuple(metadata_payload["original_shape"]),
                        "original_spacing": tuple(metadata_payload["original_spacing"]),
                        "processed_shape": tuple(metadata_payload["processed_shape"]),
                        "processed_spacing": tuple(metadata_payload["processed_spacing"]),
                        "original_intensity_range": tuple(
                            metadata_payload["original_intensity_range"]
                        ),
                        "processed_intensity_range": tuple(
                            metadata_payload["processed_intensity_range"]
                        ),
                    }
                )
                temporal_map = TemporalIndexMap(
                    reindexed_to_original=tuple(temporal_payload["reindexed_to_original"]),
                    original_to_reindexed=tuple(temporal_payload["original_to_reindexed"]),
                )
                subject = ACDCSubject(
                    volume=np.asarray(archive["volume"], dtype=np.float32),
                    ed_mask=np.asarray(archive["ed_mask"], dtype=np.uint8),
                    es_mask=np.asarray(archive["es_mask"], dtype=np.uint8),
                    metadata=metadata,
                    temporal_map=temporal_map,
                    original_affine=np.asarray(archive["original_affine"], dtype=np.float64),
                    ed_mask_original_affine=np.asarray(
                        archive["ed_mask_original_affine"], dtype=np.float64
                    ),
                    es_mask_original_affine=np.asarray(
                        archive["es_mask_original_affine"], dtype=np.float64
                    ),
                    ed_mask_resampling_affine=np.asarray(
                        archive["ed_mask_resampling_affine"], dtype=np.float64
                    ),
                    es_mask_resampling_affine=np.asarray(
                        archive["es_mask_resampling_affine"], dtype=np.float64
                    ),
                    processed_affine=np.asarray(archive["processed_affine"], dtype=np.float64),
                    segmentation_audits=audits_to_jsonable(payload.get("segmentation_audits", {})),
                )
                self._validate_cached_subject(subject)
                return subject
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            return None

    def _validate_cached_subject(self, subject: ACDCSubject) -> None:
        """Reject cached arrays whose categorical or physical geometry contract is invalid."""

        validate_acdc_segmentation(
            subject.ed_mask,
            source="cached ED mask",
            require_foreground_classes=True,
        )
        _validate_mask(subject.es_mask, Path("cached ES mask"))
        expected_spatial = self.preprocessing.target_shape
        if (
            subject.volume.shape[:3] != expected_spatial
            or subject.ed_mask.shape != expected_spatial
        ):
            raise ValueError("Cached subject spatial shape does not match preprocessing config")
        if subject.es_mask.shape != expected_spatial:
            raise ValueError("Cached ES mask spatial shape does not match preprocessing config")
        if subject.volume.shape[-1] != subject.metadata.frame_count:
            raise ValueError("Cached cine frame count does not match metadata")
        spacing = tuple(float(value) for value in voxel_sizes(subject.processed_affine))
        if not np.allclose(spacing, self.preprocessing.target_spacing, rtol=1e-5, atol=1e-5):
            raise ValueError("Cached affine spacing does not match preprocessing config")
        if not subject.segmentation_audits:
            raise ValueError("Cached segmentation diagnostics are missing")
