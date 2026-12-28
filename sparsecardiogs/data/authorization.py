"""Fail-closed dataset authorization for development and frozen locked evaluation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

LOCKED_ROLE = "locked_evaluation"
DEVELOPMENT_ROLE = "development"
LOCKED_MANIFEST = "splits/acdc_eval80.json"
LOCKED_MANIFEST_SHA256 = "564c8a722bcda716351c69a8b505f81fa06c24d5bfed2341f5aa31eb975165a9"
LOCKED_SUBJECT_COUNT = 80
LOCKED_K = 6
LOCKED_SEED = 2026
TRAINING_SCIENTIFIC_FINGERPRINT = (
    "99d237a3f3ae6ab3c82644476ee65fc06c611e03d55d52ce5a917cf2fab6d6f8"
)

# These fingerprints are the immutable scientific views of the four locked stage
# configurations. Only the final training value is the conference scientific
# fingerprint; the other three authenticate their stage-specific config views.
LOCKED_STAGE_FINGERPRINTS = {
    "frozen_locked80_k6_stage1": "10f8bc738f9eda72d16e883ecd10d4a4f00fec6abdd6586fb9dbf0a92755c6b8",
    "frozen_locked80_k6_observed_registration": "2309ec5014170687fce819f16d9e6edfdaef4131aa56c5a436b1982f71fe7f63",
    "frozen_locked80_k6_fourier_initialization": "96e16139c7f1367bd22397846acb9c7108a7d5b7d748b3c0572fc62eb4684c75",
    "frozen_locked80_k6_final_evaluation": TRAINING_SCIENTIFIC_FINGERPRINT,
}


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_repository_path(value: str | Path, root: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _canonical_scientific_view(config: Mapping[str, Any]) -> dict[str, Any]:
    """Mirror the frozen fingerprint view while normalizing operational paths."""

    normalized = deepcopy(dict(config))
    loss = normalized.get("loss", {})
    registration = loss.get("registration_displacement", {})
    if "artifact" in registration:
        registration["artifact"] = "${SPARSITY_REGISTRATION_ARTIFACT}"
    motion = normalized.get("model", {}).get("motion", {})
    initialization = motion.get("fourier_initialization", {})
    if "artifact" in initialization:
        initialization["artifact"] = "${SPARSITY_FOURIER_INITIALIZATION}"
    if "stage1_source_run" in initialization:
        initialization["stage1_source_run"] = "${SPARSITY_STAGE1_SOURCE_RUN}"
    data = deepcopy(normalized.get("data", {}))
    data.pop("subject_manifest", None)
    dataset = deepcopy(normalized.get("dataset", {}))
    for key in ("raw_root", "cache_root", "subject_manifest"):
        dataset.pop(key, None)
    return {
        "scientific_seed": normalized.get("experiment", {}).get("seed"),
        "preprocessing": normalized.get("preprocessing"),
        "dataset": dataset,
        "data": data,
        "model": normalized.get("model"),
        "render": normalized.get("render"),
        "semantic_render": normalized.get("semantic_render"),
        "loss": normalized.get("loss"),
        "optimization": normalized.get("optimization"),
        "runtime_dtype": normalized.get("runtime", {}).get("dtype"),
        "evaluation": normalized.get("evaluation"),
    }


def locked_stage_scientific_fingerprint(config: Mapping[str, Any]) -> str:
    return _stable_hash(_canonical_scientific_view(config))


def _authenticate_locked_manifest(config: Mapping[str, Any], root: Path) -> tuple[Path, dict[str, Any]]:
    governance = config.get("governance", {})
    if governance.get("role") != LOCKED_ROLE:
        raise PermissionError("Locked dataset authorization requires role=locked_evaluation")
    if governance.get("automatic_hyperparameter_selection") is not False:
        raise PermissionError("Locked evaluation forbids automatic hyperparameter selection")
    expected = (root / LOCKED_MANIFEST).resolve()
    split_path = _resolve_repository_path(governance.get("split_manifest", ""), root)
    if split_path != expected:
        raise PermissionError("Locked evaluation requires the frozen acdc_eval80 manifest")
    if _sha256_file(split_path) != LOCKED_MANIFEST_SHA256:
        raise PermissionError("Locked evaluation manifest SHA256 mismatch")
    manifest = json.loads(split_path.read_text(encoding="utf-8"))
    subjects = manifest.get("subjects", [])
    identifiers = [item.get("subject_id") for item in subjects]
    if manifest.get("role") != LOCKED_ROLE:
        raise PermissionError("Locked evaluation manifest role is not authorized")
    if manifest.get("seed") != LOCKED_SEED:
        raise PermissionError("Locked evaluation manifest seed must be 2026")
    if len(subjects) != LOCKED_SUBJECT_COUNT or len(set(identifiers)) != LOCKED_SUBJECT_COUNT:
        raise PermissionError("Locked evaluation manifest must contain exactly 80 unique subjects")
    return split_path, manifest


def authorize_execution_role(
    config: Mapping[str, Any],
    *,
    operation: str,
    require_dataset_manifest: bool,
) -> None:
    """Permit development or the exact frozen locked stage; reject every other role."""

    governance = config.get("governance", {})
    role = governance.get("role")
    if role == DEVELOPMENT_ROLE:
        return
    if role != LOCKED_ROLE:
        raise PermissionError(f"{operation} requires an authorized development or locked role")
    root = _repository_root()
    split_path, _ = _authenticate_locked_manifest(config, root)
    if require_dataset_manifest:
        dataset_path = _resolve_repository_path(
            config.get("dataset", {}).get("subject_manifest", ""), root
        )
        if dataset_path != split_path:
            raise PermissionError("Locked dataset manifest differs from the frozen split manifest")
    data = config.get("data", {})
    if data:
        phase = data.get("phase_protocol", {})
        if data.get("observed_phases") != LOCKED_K:
            raise PermissionError("Locked evaluation is authorized only for K=6")
        if data.get("always_include_ed") is not True:
            raise PermissionError("Locked evaluation requires ED to be observed")
        if phase.get("unseen_es") is not True:
            raise PermissionError("Locked evaluation requires ES to remain hidden")
        if phase.get("seed") != LOCKED_SEED:
            raise PermissionError("Locked phase protocol seed must be 2026")
    if config.get("experiment", {}).get("seed") != LOCKED_SEED:
        raise PermissionError("Locked scientific seed must be 2026")
    profile = config.get("experiment", {}).get("profile")
    expected_fingerprint = LOCKED_STAGE_FINGERPRINTS.get(profile)
    if expected_fingerprint is None:
        raise PermissionError("Locked evaluation profile is not part of the frozen K=6 contract")
    actual_fingerprint = locked_stage_scientific_fingerprint(config)
    if actual_fingerprint != expected_fingerprint:
        raise PermissionError("Locked stage scientific fingerprint changed")


def authorize_subject_manifest(config: Mapping[str, Any]) -> tuple[Path, dict[str, Any]]:
    """Authorize and return the manifest used to constrain dataset subject IDs."""

    dataset = config.get("dataset", {})
    value = dataset.get("subject_manifest")
    if value is None:
        raise PermissionError("Dataset subject manifest is required for authorized cohort access")
    role = config.get("governance", {}).get("role")
    root = _repository_root()
    if role == LOCKED_ROLE:
        authorize_execution_role(
            config, operation="Dataset construction", require_dataset_manifest=True
        )
        path = _resolve_repository_path(value, root)
        return path, json.loads(path.read_text(encoding="utf-8"))
    if role != DEVELOPMENT_ROLE:
        raise PermissionError("Dataset subject manifest requires governance role=development")
    path = _resolve_repository_path(value, root)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("role") != "development_temporal_sparsity":
        raise PermissionError("Dataset subject manifest is not authorized for dev20 sparsity")
    if manifest.get("locked80_access_permitted") is not False:
        raise PermissionError("Dataset subject manifest permits locked80 access")
    return path, manifest
