"""Image-domain comparison of frozen initialization and final SparseCardioGS states."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import fmean, median
from typing import Any

from sparsecardiogs.registration_fourier_baseline import BASELINE_NAME, _write_json

PARTITIONS = ("all", "observed", "held_out", "hidden_es")
IMAGE_METRICS = (
    "mae",
    "mse",
    "rmse",
    "psnr",
    "ssim",
    "nmse",
    "reconstruction",
    "temporal_gradient_error",
)
METHODS = (BASELINE_NAME, "final_sparsecardiogs")


def _final_phase_rows(evaluation: Path) -> list[dict[str, Any]]:
    with (evaluation / "phase_metrics.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _final_partition_metrics(results: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    es_index = next(int(row["normalized_phase_index"]) for row in rows if row["is_es"] == "True")

    def temporal(selected: list[dict[str, Any]]) -> float:
        return fmean(float(row["temporal_gradient_error_to_next"]) for row in selected)

    selections = {
        "all": rows,
        "observed": [row for row in rows if row["partition"] == "observed"],
        "held_out": [row for row in rows if row["partition"] == "held_out"],
        "hidden_es": [row for row in rows if int(row["normalized_phase_index"]) == es_index],
    }
    return {
        partition: {
            **{metric: float(results[partition][metric]) for metric in IMAGE_METRICS[:-1]},
            "temporal_gradient_error": temporal(selections[partition]),
        }
        for partition in PARTITIONS
    }


def _markdown(result: dict[str, Any]) -> str:
    rows = []
    for subject in result["subjects"]:
        for method in METHODS:
            for partition in PARTITIONS:
                values = subject["methods"][method][partition]
                rows.append(
                    f"| patient{subject['subject_id']} | {subject['diagnosis']} | {method} | "
                    f"{partition} | {values['mae']:.6g} | {values['psnr']:.6g} | "
                    f"{values['ssim']:.6g} | {values['nmse']:.6g} | "
                    f"{values['temporal_gradient_error']:.6g} |"
                )
    return """# Registration/Fourier initialization image comparison

This evaluation compares frozen, zero-step motion initialization with the final optimized
SparseCardioGS state. Predictions are constructed before targets are accessed. No automatic
winner is declared.

| Subject | Diagnosis | Method | Partition | MAE | PSNR | SSIM | NMSE | Temporal-gradient error |
|---|---|---|---|---:|---:|---:|---:|---:|
""" + "\n".join(rows) + "\n"


def compare_initialization_images(
    gate_directory: str | Path, output_directory: str | Path
) -> dict[str, Any]:
    """Compare only legitimately completed five-subject development-gate artifacts."""

    gate = Path(gate_directory)
    manifest = json.loads((gate / "gate_manifest.json").read_text(encoding="utf-8"))
    state = json.loads((gate / "gate_state.json").read_text(encoding="utf-8"))
    subjects = []
    for item in manifest["subjects"]:
        subject_id = item["subject_id"]
        if state["subjects"][subject_id].get("status") != "summary_complete":
            raise ValueError(f"patient{subject_id} is not a completed frozen-gate subject")
        root = gate / f"patient{subject_id}"
        initialization_path = (
            root / "registration_initialization_image_evaluation"
            / "registration_fourier_initialization_only.json"
        )
        initialization = json.loads(initialization_path.read_text(encoding="utf-8"))
        if initialization.get("subject_id") != subject_id:
            raise ValueError("Initialization image artifact subject mismatch")
        provenance = initialization.get("provenance", {})
        if provenance.get("optimizer_steps") != 0 or provenance.get(
            "stage2_or_stage3_checkpoint_read"
        ) is not False:
            raise ValueError("Initialization image artifact violates the zero-step contract")
        evaluation = root / "training" / "evaluation"
        final = json.loads((evaluation / "results.json").read_text(encoding="utf-8"))
        methods = {
            BASELINE_NAME: {
                partition: {
                    metric: float(initialization["image_metrics"][partition][metric])
                    for metric in IMAGE_METRICS
                }
                for partition in PARTITIONS
            },
            "final_sparsecardiogs": _final_partition_metrics(
                final, _final_phase_rows(evaluation)
            ),
        }
        initialization_motion = initialization.get("hidden_es_gaussian_motion", {}).get(
            "compact_summary"
        )
        final_motion = final.get("motion_identifiability_hidden_es")
        subjects.append(
            {
                "subject_id": subject_id,
                "diagnosis": item["group"],
                "methods": methods,
                "hidden_es_motion": {
                    BASELINE_NAME: initialization_motion,
                    "final_sparsecardiogs": final_motion,
                },
                "initialization_provenance": provenance,
            }
        )
    series: dict[str, list[float]] = {}
    for subject in subjects:
        for method in METHODS:
            for partition in PARTITIONS:
                for metric in IMAGE_METRICS:
                    key = f"{method}.{partition}.{metric}"
                    series.setdefault(key, []).append(
                        subject["methods"][method][partition][metric]
                    )
    descriptive = {
        key: {
            "mean": fmean(values),
            "median": median(values),
            "minimum": min(values),
            "maximum": max(values),
            "individual_values": values,
        }
        for key, values in sorted(series.items())
    }
    result = {
        "schema_version": 1,
        "status": "complete",
        "manifest_hash": manifest["manifest_hash"],
        "methods": list(METHODS),
        "subjects": subjects,
        "descriptive_statistics": descriptive,
        "scientific_question": (
            "Does Stage-2/Stage-3 optimization materially improve image appearance relative "
            "to motion initialization while approximately preserving motion?"
        ),
        "automatic_winner_declared": False,
    }
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    stem = "registration_initialization_image_comparison"
    _write_json(output / f"{stem}.json", result)
    flat = []
    for subject in subjects:
        for method in METHODS:
            for partition in PARTITIONS:
                flat.append(
                    {
                        "subject_id": subject["subject_id"],
                        "diagnosis": subject["diagnosis"],
                        "method": method,
                        "partition": partition,
                        **subject["methods"][method][partition],
                    }
                )
    with (output / f"{stem}.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    (output / f"{stem}.md").write_text(_markdown(result), encoding="utf-8")
    return {"output_directory": str(output), **result}
