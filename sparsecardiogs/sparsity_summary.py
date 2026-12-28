"""Strict aggregation for the completed frozen dev20 temporal-sparsity experiment."""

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

from sparsecardiogs.registration_fourier_baseline import BASELINE_NAME
from sparsecardiogs.sparsity_experiment import (
    SPARSITY_COUNTS,
    array_mapping,
    temporal_sampling_geometry,
)

METHODS = (
    "nearest_static_observed",
    "linear_periodic",
    "periodic_cubic",
    BASELINE_NAME,
    "final_sparsecardiogs",
)
PRIMARY_METRICS = ("mae", "psnr", "ssim", "nmse", "temporal_gradient_error")


def _final_metrics(directory: Path) -> dict[str, dict[str, float]]:
    results = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    with (directory / "phase_metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    def temporal(selected: list[dict[str, str]]) -> float:
        return fmean(float(row["temporal_gradient_error_to_next"]) for row in selected)

    es = int(next(row["normalized_phase_index"] for row in rows if row["is_es"] == "True"))
    held = [row for row in rows if row["partition"] == "held_out"]
    hidden_es = [row for row in rows if int(row["normalized_phase_index"]) == es]
    return {
        "held_out": {
            **{name: float(results["held_out"][name]) for name in PRIMARY_METRICS[:-1]},
            "temporal_gradient_error": temporal(held),
        },
        "hidden_es": {
            **{name: float(results["hidden_es"][name]) for name in PRIMARY_METRICS[:-1]},
            "temporal_gradient_error": temporal(hidden_es),
        },
    }


def _descriptive(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    count = len(values)
    standard_deviation = stdev(values) if count > 1 else 0.0
    sem = standard_deviation / math.sqrt(count) if count > 1 else 0.0
    margin = float(stats.t.ppf(0.975, count - 1) * sem) if count > 1 else 0.0
    q1, q3 = np.percentile(array, [25, 75])
    return {
        "count": count,
        "mean": fmean(values),
        "standard_deviation": standard_deviation,
        "median": median(values),
        "interquartile_range": float(q3 - q1),
        "q1": float(q1),
        "q3": float(q3),
        "confidence_interval_95": [fmean(values) - margin, fmean(values) + margin],
        "individual_values": values,
    }


def _optional_metrics(root: Path, method: str) -> dict[str, Any] | None:
    if method == BASELINE_NAME:
        payload = json.loads(
            (root / "registration_initialization_image_evaluation" /
             "registration_fourier_initialization_only.json").read_text(encoding="utf-8")
        )
        return {
            "clinical_metrics": payload.get("clinical_metrics"),
            "hidden_es_gaussian_motion": payload.get("hidden_es_gaussian_motion"),
            "deformation_diagnostics": payload.get("deformation_diagnostics"),
        }
    if method == "final_sparsecardiogs":
        evaluation = root / "training" / "evaluation"
        return {
            "clinical_metrics": json.loads(
                (evaluation / "clinical_metrics.json").read_text(encoding="utf-8")
            ),
            "deformation_diagnostics": json.loads(
                (evaluation / "deformation_metrics.json").read_text(encoding="utf-8")
            ),
        }
    return None


def _markdown(result: dict[str, Any]) -> str:
    rows = []
    for row in result["subject_level"]:
        rows.append(
            f"| patient{row['subject']} | {row['diagnosis']} | {row['method']} | "
            f"{row['K']} | {row['held_out.mae']:.6g} | {row['held_out.psnr']:.6g} | "
            f"{row['held_out.ssim']:.6g} | {row['held_out.nmse']:.6g} | "
            f"{row['held_out.temporal_gradient_error']:.6g} |"
        )
    return """# Frozen dev20 temporal-sparsity summary

Development-only paired results across the predeclared K=6 to K=4 to K=3 trajectory. No
automatic winner is selected. Subject-level values are retained in JSON and CSV.

| Subject | Diagnosis | Method | K | MAE | PSNR | SSIM | NMSE | Temporal-gradient error |
|---|---|---|---:|---:|---:|---:|---:|---:|
""" + "\n".join(rows) + "\n"


def aggregate_dev20_sparsity(
    run_root: str | Path, output_directory: str | Path, *, project_root: str | Path
) -> dict[str, Any]:
    """Aggregate exactly 60 completed task contracts; partial aggregation is forbidden."""

    run = Path(run_root)
    mappings = array_mapping(project_root)
    subject_rows = []
    for mapping in mappings:
        root = run / f"k{mapping['k']}" / f"patient{mapping['subject_id']}"
        state = json.loads((root / "task_state.json").read_text(encoding="utf-8"))
        if state.get("status") != "complete":
            raise ValueError(f"Incomplete task cannot be aggregated: {root}")
        contract = json.loads((root / "task_contract.json").read_text(encoding="utf-8"))
        if contract["manifest_hash"] != mapping["manifest_hash"]:
            raise ValueError(f"Task manifest hash mismatch: {root}")
        final_results = json.loads(
            (root / "training" / "evaluation" / "results.json").read_text(encoding="utf-8")
        )
        observed = tuple(int(value) for value in final_results["observed_indices"])
        if len(observed) != mapping["k"] or final_results.get("es_observed") is not False:
            raise ValueError(f"Task phase protocol violates frozen K/hidden-ES contract: {root}")
        geometry = temporal_sampling_geometry(int(final_results["total_phases"]), observed)
        temporal = json.loads(
            (root / "temporal_baselines" / "baseline_results.json").read_text(encoding="utf-8")
        )
        initialization = json.loads(
            (root / "registration_initialization_image_evaluation" /
             "registration_fourier_initialization_only.json").read_text(encoding="utf-8")
        )
        if tuple(temporal["observed_indices"]) != observed:
            raise ValueError("Interpolation baseline observed indices differ from final model")
        if tuple(initialization["provenance"]["observed_indices"]) != observed:
            raise ValueError("Initialization baseline observed indices differ from final model")
        method_metrics = {
            name: {
                partition: {
                    metric: float(temporal["baselines"][name][partition][metric])
                    for metric in PRIMARY_METRICS
                }
                for partition in ("held_out", "hidden_es")
            }
            for name in METHODS[:3]
        }
        method_metrics[BASELINE_NAME] = {
            partition: {
                metric: float(initialization["image_metrics"][partition][metric])
                for metric in PRIMARY_METRICS
            }
            for partition in ("held_out", "hidden_es")
        }
        method_metrics["final_sparsecardiogs"] = _final_metrics(
            root / "training" / "evaluation"
        )
        for method in METHODS:
            row: dict[str, Any] = {
                "method": method,
                "K": mapping["k"],
                "subject": mapping["subject_id"],
                "diagnosis": mapping["diagnosis"],
                "observed_indices": list(observed),
                "observed_count": len(observed),
                "hidden_ES": int(initialization["hidden_es_index"]),
                **geometry,
                "optional_secondary_metrics": _optional_metrics(root, method),
            }
            for partition in ("held_out", "hidden_es"):
                for metric, value in method_metrics[method][partition].items():
                    row[f"{partition}.{metric}"] = value
            subject_rows.append(row)
    series: dict[str, list[float]] = defaultdict(list)
    for row in subject_rows:
        for partition in ("held_out", "hidden_es"):
            for metric in PRIMARY_METRICS:
                series[f"{row['method']}.K{row['K']}.{partition}.{metric}"].append(
                    row[f"{partition}.{metric}"]
                )
    descriptive = {key: _descriptive(values) for key, values in sorted(series.items())}
    by_key = {(row["subject"], row["method"], row["K"]): row for row in subject_rows}
    paired_sparsity = []
    for subject in sorted({row["subject"] for row in subject_rows}):
        for method in METHODS:
            for destination in (4, 3):
                source = by_key[(subject, method, 6)]
                target = by_key[(subject, method, destination)]
                paired_sparsity.append(
                    {
                        "subject": subject,
                        "method": method,
                        "contrast": f"K{destination}_minus_K6",
                        **{
                            f"delta_{metric}": target[f"held_out.{metric}"]
                            - source[f"held_out.{metric}"]
                            for metric in ("ssim", "mae", "psnr")
                        },
                    }
                )
    paired_methods = []
    for subject in sorted({row["subject"] for row in subject_rows}):
        for k in SPARSITY_COUNTS:
            final = by_key[(subject, "final_sparsecardiogs", k)]
            for comparator in METHODS[:-1]:
                baseline = by_key[(subject, comparator, k)]
                paired_methods.append(
                    {
                        "subject": subject,
                        "K": k,
                        "contrast": f"final_sparsecardiogs_minus_{comparator}",
                        **{
                            f"held_out.delta_{metric}": final[f"held_out.{metric}"]
                            - baseline[f"held_out.{metric}"]
                            for metric in PRIMARY_METRICS
                        },
                        **{
                            f"hidden_es.delta_{metric}": final[f"hidden_es.{metric}"]
                            - baseline[f"hidden_es.{metric}"]
                            for metric in PRIMARY_METRICS[:-1]
                        },
                    }
                )
    result = {
        "schema_version": 1,
        "status": "complete",
        "scope": "development_only",
        "k_trajectory": [6, 4, 3],
        "methods": list(METHODS),
        "subject_level": subject_rows,
        "descriptive_statistics": descriptive,
        "paired_sparsity_differences": paired_sparsity,
        "paired_method_differences": paired_methods,
        "automatic_winner_declared": False,
        "locked80_accessed": False,
    }
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    stem = "dev20_sparsity_summary"
    (output / f"{stem}.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    csv_rows = []
    for row in subject_rows:
        csv_rows.append(
            {
                key: json.dumps(value, sort_keys=True) if isinstance(value, (list, dict)) else value
                for key, value in row.items()
            }
        )
    with (output / f"{stem}.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    (output / f"{stem}.md").write_text(_markdown(result), encoding="utf-8")
    return {"output_directory": str(output), **result}
