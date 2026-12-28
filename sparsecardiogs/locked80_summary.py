"""Read-only aggregation for completed frozen locked80 K=6 result artifacts."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median, stdev
from typing import Any

import numpy as np
from scipy import stats

from sparsecardiogs.locked80_experiment import (
    ARRAY_TASK_COUNT,
    K,
    LOCKED_MANIFEST_SHA256,
    TRAINING_SCIENTIFIC_FINGERPRINT,
    array_mapping,
    stable_hash,
)

IMAGE_METRICS = ("mae", "mse", "rmse", "psnr", "ssim", "nmse")
TEMPORAL_METHODS = ("nearest_static_observed", "linear_periodic", "periodic_cubic")
INITIALIZATION_METHOD = "registration_fourier_initialization_only"


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _final_image_metrics(directory: Path) -> dict[str, dict[str, float]]:
    results = _read(directory / "results.json")
    with (directory / "phase_metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    es_rows = [row for row in rows if row.get("is_es") == "True"]
    if len(es_rows) != 1:
        raise ValueError("Final evaluation must identify exactly one hidden ES row")
    held = [row for row in rows if row.get("partition") == "held_out"]

    def temporal(selected: list[dict[str, str]]) -> float:
        return fmean(float(row["temporal_gradient_error_to_next"]) for row in selected)

    return {
        "held_out": {
            **{metric: float(results["held_out"][metric]) for metric in IMAGE_METRICS},
            "temporal_gradient_error": temporal(held),
        },
        "hidden_es": {
            **{metric: float(results["hidden_es"][metric]) for metric in IMAGE_METRICS},
            "temporal_gradient_error": temporal(es_rows),
        },
    }


def _numeric_leaves(value: Any, prefix: str = "") -> dict[str, float]:
    if isinstance(value, dict):
        result: dict[str, float] = {}
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            result.update(_numeric_leaves(item, child))
        return result
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {prefix: float(value)}
    return {}


def _descriptive(values: list[float]) -> dict[str, Any]:
    count = len(values)
    array = np.asarray(values, dtype=np.float64)
    sd = stdev(values) if count > 1 else 0.0
    mean = fmean(values)
    margin = float(stats.t.ppf(0.975, count - 1) * sd / math.sqrt(count)) if count > 1 else 0.0
    q1, q3 = np.percentile(array, [25, 75])
    return {
        "n": count,
        "mean": mean,
        "standard_deviation": sd,
        "median": median(values),
        "q1": float(q1),
        "q3": float(q3),
        "interquartile_range": float(q3 - q1),
        "confidence_interval_95": [mean - margin, mean + margin],
    }


def _subject_payload(root: Path, mapping: dict[str, Any]) -> dict[str, Any]:
    subject = root / f"patient{mapping['subject_id']}"
    state = _read(subject / "task_state.json")
    contract = _read(subject / "task_contract.json")
    if state.get("status") != "complete":
        raise ValueError(f"Incomplete locked task cannot be aggregated: {subject}")
    if state.get("contract_hash") != stable_hash(contract):
        raise ValueError(f"Locked task contract hash mismatch: {subject}")
    if contract.get("subject_id") != mapping["subject_id"] or contract.get(
        "array_index"
    ) != mapping["array_index"]:
        raise ValueError(f"Locked task mapping mismatch: {subject}")
    if contract.get("k") != K or contract.get("locked_manifest_sha256") != LOCKED_MANIFEST_SHA256:
        raise ValueError(f"Locked K/manifest contract mismatch: {subject}")
    if contract.get("scientific_fingerprint") != TRAINING_SCIENTIFIC_FINGERPRINT:
        raise ValueError(f"Locked scientific fingerprint mismatch: {subject}")

    evaluation = subject / "training" / "evaluation"
    final_results = _read(evaluation / "results.json")
    if final_results.get("observed_phases") != K or final_results.get("es_observed") is not False:
        raise ValueError(f"Final evaluation violates K=6 hidden-ES protocol: {subject}")
    temporal = _read(subject / "temporal_baselines" / "baseline_results.json")
    initialization = _read(
        subject
        / "registration_initialization_image_evaluation"
        / "registration_fourier_initialization_only.json"
    )
    observed = list(final_results["observed_indices"])
    if temporal.get("observed_indices") != observed:
        raise ValueError(f"Temporal baseline observed indices mismatch: {subject}")
    if initialization.get("provenance", {}).get("observed_indices") != observed:
        raise ValueError(f"Initialization baseline observed indices mismatch: {subject}")

    image = {
        method: {
            partition: {
                metric: float(temporal["baselines"][method][partition][metric])
                for metric in (*IMAGE_METRICS, "temporal_gradient_error")
            }
            for partition in ("held_out", "hidden_es")
        }
        for method in TEMPORAL_METHODS
    }
    image[INITIALIZATION_METHOD] = {
        partition: {
            metric: float(initialization["image_metrics"][partition][metric])
            for metric in (*IMAGE_METRICS, "temporal_gradient_error")
        }
        for partition in ("held_out", "hidden_es")
    }
    image["final_sparsecardiogs"] = _final_image_metrics(evaluation)
    clinical = {
        "static_ed_semantic_transport": temporal.get("static_semantic_baseline"),
        INITIALIZATION_METHOD: initialization.get("clinical_metrics"),
        "final_sparsecardiogs": _read(evaluation / "clinical_metrics.json"),
    }
    deformation = {
        INITIALIZATION_METHOD: {
            "hidden_es_gaussian_motion": initialization.get("hidden_es_gaussian_motion"),
            "deformation_diagnostics": initialization.get("deformation_diagnostics"),
        },
        "final_sparsecardiogs": _read(evaluation / "deformation_metrics.json"),
    }
    efficiency = {
        "final_sparsecardiogs": _read(evaluation / "efficiency.json"),
        "stage_wall_seconds": {
            stage: record.get("elapsed_wall_seconds")
            for stage, record in state.get("stage_records", {}).items()
        },
        "interpolation_training_required": False,
    }
    return {
        "array_index": mapping["array_index"],
        "subject_id": mapping["subject_id"],
        "diagnosis": mapping.get("diagnosis"),
        "k": K,
        "observed_indices": observed,
        "hidden_es_index": temporal.get("hidden_es_index"),
        "image_metrics": image,
        "clinical_metrics": clinical,
        "motion_plausibility": deformation,
        "efficiency": efficiency,
        "paired_statistical_inputs": {
            "primary_held_out_ssim": {
                "final_sparsecardiogs": image["final_sparsecardiogs"]["held_out"]["ssim"],
                INITIALIZATION_METHOD: image[INITIALIZATION_METHOD]["held_out"]["ssim"],
            },
            "secondary_static_semantic": {
                "final_sparsecardiogs": clinical["final_sparsecardiogs"],
                "static_ed_semantic_transport": clinical["static_ed_semantic_transport"],
            },
        },
    }


def aggregate_locked80(
    run_root: str | Path, output_directory: str | Path, *, project_root: str | Path
) -> dict[str, Any]:
    """Read all 80 completed artifacts and write immutable descriptive summaries."""

    mappings = array_mapping(project_root)
    if len(mappings) != ARRAY_TASK_COUNT:
        raise ValueError("Locked aggregation requires exactly 80 manifest mappings")
    rows = [_subject_payload(Path(run_root), mapping) for mapping in mappings]
    series: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for key, value in _numeric_leaves(row).items():
            if not key.startswith(("array_index", "k", "hidden_es_index")):
                series[key].append(value)
    descriptive = {key: _descriptive(values) for key, values in sorted(series.items())}
    result = {
        "schema_version": 1,
        "status": "complete",
        "scope": "locked80_k6_final_evaluation",
        "subject_count": len(rows),
        "locked_manifest_sha256": LOCKED_MANIFEST_SHA256,
        "scientific_fingerprint": TRAINING_SCIENTIFIC_FINGERPRINT,
        "qualitative_subject_ids": ["003", "004"],
        "subject_level": rows,
        "descriptive_statistics": descriptive,
        "statistics_status": "paired inputs preserved; predeclared tests not run by aggregator",
        "outcome_based_exclusions": [],
    }

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    (output / "locked80_k6_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    flat_rows = []
    for row in rows:
        flat_rows.append(
            {
                "array_index": row["array_index"],
                "subject_id": row["subject_id"],
                "diagnosis": row["diagnosis"],
                "k": row["k"],
                "observed_indices": json.dumps(row["observed_indices"]),
                **_numeric_leaves(row),
            }
        )
    fields = sorted({key for row in flat_rows for key in row})
    with (output / "locked80_k6_subject_level.csv").open(
        "x", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat_rows)
    with (output / "locked80_k6_summary.csv").open("x", encoding="utf-8", newline="") as stream:
        fields = [
            "metric", "n", "mean", "standard_deviation", "median", "q1", "q3",
            "interquartile_range", "confidence_interval_95_low", "confidence_interval_95_high",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for metric, values in descriptive.items():
            writer.writerow(
                {
                    "metric": metric,
                    **{key: values[key] for key in fields[1:-2]},
                    "confidence_interval_95_low": values["confidence_interval_95"][0],
                    "confidence_interval_95_high": values["confidence_interval_95"][1],
                }
            )
    (output / "locked80_k6_summary.md").write_text(
        "# Frozen locked80 K=6 summary\n\n"
        f"All {len(rows)} predeclared subjects completed. No outcome-based exclusions were made. "
        "Nearest, linear, and cubic interpolation require no per-subject neural-model training. "
        "Subject-level paired inputs are retained for the predeclared statistical analysis.\n",
        encoding="utf-8",
    )
    return {"output_directory": str(output), **result}
