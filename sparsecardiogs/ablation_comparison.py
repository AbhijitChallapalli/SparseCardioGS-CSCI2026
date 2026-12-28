"""Evaluation-artifact-only comparison for the dynamic-scale identifiability ablation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import yaml

EXPECTED_MODES = ("unconstrained", "translation_only", "volume_preserving")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required completed-evaluation artifact is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "complete":
        raise ValueError(f"Evaluation artifact is not complete: {path}")
    return value


def _resolve_artifacts(value: str | Path) -> tuple[Path, Path]:
    supplied = Path(value)
    if (supplied / "results.json").is_file():
        evaluation = supplied
        run = supplied.parent
    elif (supplied / "evaluation_scale_mode_ablation" / "results.json").is_file():
        run = supplied
        evaluation = supplied / "evaluation_scale_mode_ablation"
    elif (supplied / "evaluation" / "results.json").is_file():
        run = supplied
        evaluation = supplied / "evaluation"
    else:
        raise FileNotFoundError(
            f"{supplied} is neither an evaluation directory nor a run with completed "
            "scale-mode evaluation artifacts"
        )
    if not (run / "resolved_config.yaml").is_file():
        raise FileNotFoundError(f"Resolved run configuration is missing: {run}")
    return run, evaluation


def _mode_from_config(run: Path) -> str:
    config = yaml.safe_load((run / "resolved_config.yaml").read_text(encoding="utf-8"))
    return str(config.get("model", {}).get("motion", {}).get("scale_mode", "unconstrained"))


def _row(expected_mode: str, value: str | Path) -> dict[str, Any]:
    run, evaluation = _resolve_artifacts(value)
    mode = _mode_from_config(run)
    if mode != expected_mode:
        raise ValueError(f"Expected {expected_mode} run, but {run} records scale_mode={mode}")
    results = _read_json(evaluation / "results.json")
    clinical = _read_json(evaluation / "clinical_metrics.json")
    deformation = _read_json(evaluation / "deformation_metrics.json")
    efficiency = _read_json(evaluation / "efficiency.json")
    if results.get("scale_mode") != mode:
        raise ValueError("Evaluation result scale_mode disagrees with its resolved configuration")
    try:
        motion = deformation["gaussian_motion_identifiability"]["hidden_es"]
        motion_all = motion["groups"]["all"]
        ed = clinical["ed_segmentation"]
        hidden_es = clinical["hidden_es_segmentation"]
    except KeyError as error:
        raise ValueError(
            "Evaluation artifacts predate the scale-mode diagnostics; rerun evaluation only"
        ) from error
    row = {
        "scale_mode": mode,
        "run_directory": str(run),
        "observed_mae": results["observed"]["mae"],
        "observed_psnr": results["observed"]["psnr"],
        "observed_ssim": results["observed"]["ssim"],
        "held_out_mae": results["held_out"]["mae"],
        "held_out_psnr": results["held_out"]["psnr"],
        "held_out_ssim": results["held_out"]["ssim"],
        "held_out_nmse": results["held_out"]["nmse"],
        "hidden_es_mae": results["hidden_es"]["mae"],
        "hidden_es_psnr": results["hidden_es"]["psnr"],
        "hidden_es_ssim": results["hidden_es"]["ssim"],
    }
    for structure in ("rv", "myo", "lv"):
        row[f"ed_{structure}_dice"] = ed[structure]["dice"]
        row[f"hidden_es_{structure}_dice"] = hidden_es[structure]["dice"]
        row[f"hidden_es_{structure}_hd95_mm"] = hidden_es[structure]["hd95_mm"]
    for ventricle in ("lv", "rv"):
        function = clinical[ventricle]
        row[f"{ventricle}_edv_error_ml"] = function["absolute_edv_error_ml"]
        row[f"{ventricle}_esv_error_ml"] = function["absolute_esv_error_ml"]
        row[f"{ventricle}_ef_error_percentage_points"] = function[
            "absolute_ef_error_percentage_points"
        ]
    row.update(
        {
            "hidden_es_translation_p95_mm": motion_all["translation_magnitude_mm"]["p95"],
            "hidden_es_mean_scale_volume_factor": motion_all["gaussian_scale_volume_factor"][
                "mean"
            ],
            "training_wall_time_seconds": efficiency["training_wall_time_seconds"],
            "peak_training_vram_bytes": efficiency["peak_training_vram_bytes"],
        }
    )
    return row


def _markdown(rows: list[dict[str, Any]], fieldnames: list[str]) -> str:
    def display(value: Any) -> str:
        if value is None:
            return "N/A"
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    lines = [
        "# Dynamic-Scale Motion-Identifiability Ablation",
        "",
        "Evaluation-only side-by-side table. Rows are listed in prespecified mode order; no "
        "winner is selected or ranked.",
        "",
        "| " + " | ".join(fieldnames) + " |",
        "| " + " | ".join("---" for _ in fieldnames) + " |",
    ]
    lines.extend(
        "| " + " | ".join(display(row[name]) for name in fieldnames) + " |" for row in rows
    )
    return "\n".join(lines) + "\n"


def compare_scale_mode_runs(
    *,
    unconstrained: str | Path,
    translation_only: str | Path,
    volume_preserving: str | Path,
    output_directory: str | Path,
) -> dict[str, Any]:
    """Compare three completed evaluations without loading data, models, or checkpoints."""

    inputs = {
        "unconstrained": unconstrained,
        "translation_only": translation_only,
        "volume_preserving": volume_preserving,
    }
    rows = [_row(mode, inputs[mode]) for mode in EXPECTED_MODES]
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    fieldnames = list(rows[0])
    csv_path = output / "scale_mode_comparison.csv"
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    json_path = output / "scale_mode_comparison.json"
    with json_path.open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "status": "complete",
                "comparison": "prespecified_side_by_side_no_ranking",
                "automatic_selection": False,
                "rows": rows,
            },
            stream,
            indent=2,
            sort_keys=True,
        )
    markdown_path = output / "scale_mode_comparison.md"
    markdown_path.write_text(_markdown(rows, fieldnames), encoding="utf-8")
    return {
        "status": "complete",
        "automatic_selection": False,
        "output_directory": str(output),
        "csv": str(csv_path),
        "json": str(json_path),
        "markdown": str(markdown_path),
    }
