from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from sparsecardiogs.data.phases import create_phase_protocol
from sparsecardiogs.registration_fourier_baseline import (
    BASELINE_NAME,
    COMPARISON_METHODS,
    _directional_delta,
    _evaluate_initialized_images,
    compare_registration_baselines,
    construct_registration_fourier_baseline,
    evaluate_registration_fourier_baseline,
    render_initialized_intensities,
    render_initialized_semantics,
)


def _clinical(dice: float, hd95: float, ef_error: float) -> dict:
    return {
        "hidden_es_segmentation": {
            name: {"dice": dice, "hd95_mm": hd95}
            for name in ("lv", "myo", "rv")
        },
        "lv": {"absolute_ef_error_percentage_points": ef_error},
        "rv": {"absolute_ef_error_percentage_points": ef_error},
    }


def _write_subject(root: Path, subject_id: str, *, mismatched: bool = False) -> None:
    subject = root / f"patient{subject_id}"
    (subject / "baselines").mkdir(parents=True)
    (subject / BASELINE_NAME).mkdir()
    (subject / "training" / "evaluation").mkdir(parents=True)
    static = _clinical(0.2, 10.0, 20.0)
    static["ventricular_function"] = {"lv": static.pop("lv"), "rv": static.pop("rv")}
    (subject / "baselines" / "baseline_results.json").write_text(
        json.dumps({"static_semantic_baseline": static}), encoding="utf-8"
    )
    recorded_subject = "001" if mismatched else subject_id
    (subject / BASELINE_NAME / "registration_fourier_initialization_only.json").write_text(
        json.dumps(
            {
                "subject_id": recorded_subject,
                "clinical_metrics": _clinical(0.5, 7.0, 12.0),
                "provenance": {
                    "subject_id": recorded_subject,
                    "registration_artifact_hash": f"registration-{recorded_subject}",
                    "fourier_artifact_hash": f"fourier-{recorded_subject}",
                },
            }
        ),
        encoding="utf-8",
    )
    (subject / "training" / "evaluation" / "clinical_metrics.json").write_text(
        json.dumps(_clinical(0.6, 6.0, 9.0)), encoding="utf-8"
    )


def test_initialization_baseline_source_has_no_optimizer_or_final_restore() -> None:
    source = inspect.getsource(construct_registration_fourier_baseline)
    assert "torch.optim" not in source
    assert "PatientSpecificTrainer" not in source
    assert "restore_subject_run" not in source
    assert "authenticate_subject_segmentation=False" in source
    evaluation_source = inspect.getsource(evaluate_registration_fourier_baseline)
    assert "_clinical_metrics" in evaluation_source
    assert "optimizer_steps" in evaluation_source


def test_semantic_construction_interface_accepts_no_hidden_target() -> None:
    signature = inspect.signature(render_initialized_semantics)
    assert tuple(signature.parameters) == ("restored", "phases")
    assert "es_mask" not in inspect.getsource(render_initialized_semantics)
    assert "subject.volume" not in inspect.getsource(render_initialized_semantics)


def test_image_construction_interface_accepts_no_target_and_uses_zero_optimizer_steps() -> None:
    signature = inspect.signature(render_initialized_intensities)
    assert tuple(signature.parameters) == ("restored",)
    source = inspect.getsource(render_initialized_intensities)
    assert "subject.volume" not in source
    assert "target" not in source
    assert "optimizer" not in source
    construction = inspect.getsource(construct_registration_fourier_baseline)
    assert "restore_subject_run" not in construction
    assert '"stage2_or_stage3_checkpoint_read": False' in construction
    assert '"optimizer_steps": 0' in construction


def test_initialized_image_evaluation_reports_all_required_partitions() -> None:
    cine = np.linspace(0, 1, 4 * 4 * 4 * 6, dtype=np.float32).reshape(4, 4, 4, 6)
    protocol = create_phase_protocol(6, 0, 3, 3, unseen_es=True, seed=2026)
    restored = type("Restored", (), {})()
    restored.subject = type("Subject", (), {"volume": cine, "ed_mask": np.ones((4, 4, 4))})()
    restored.protocol = protocol
    restored.config = {"loss": {"reconstruction": {"ssim_window_size": 3}}}
    prediction = np.moveaxis(cine.copy(), -1, 0)
    result = _evaluate_initialized_images(restored, prediction)
    assert result["prediction_frozen_before_target_access"] is True
    assert result["observed"]["count"] == 3
    assert result["held_out"]["count"] == 3
    assert result["hidden_es"]["count"] == 1
    assert result["all"]["mae"] == pytest.approx(0)
    assert result["all"]["temporal_gradient_error"] == pytest.approx(0)


def test_directional_deltas_use_improvement_signs() -> None:
    before = {
        "lv_dice": 0.2,
        "myo_dice": 0.2,
        "rv_dice": 0.2,
        "lv_hd95_mm": 10.0,
        "myo_hd95_mm": 10.0,
        "rv_hd95_mm": 10.0,
        "lv_ef_error_percentage_points": 20.0,
        "rv_ef_error_percentage_points": 20.0,
    }
    after = {key: value + 0.1 for key, value in before.items()}
    after.update({key: before[key] - 1.0 for key in before if "hd95" in key or "ef_error" in key})
    delta = _directional_delta(after, before)
    assert delta["lv_dice"] == pytest.approx(0.1)
    assert delta["lv_hd95_mm"] == pytest.approx(1.0)
    assert delta["rv_ef_error_percentage_points"] == pytest.approx(1.0)


def test_three_methods_are_distinct_and_subject_specific(tmp_path: Path) -> None:
    gate = tmp_path / "gate"
    gate.mkdir()
    manifest = {
        "manifest_hash": "frozen",
        "subjects": [{"subject_id": "022", "group": "HCM"}],
    }
    state = {"subjects": {"022": {"status": "summary_complete"}}}
    (gate / "gate_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (gate / "gate_state.json").write_text(json.dumps(state), encoding="utf-8")
    _write_subject(gate, "022")
    result = compare_registration_baselines(gate, tmp_path / "comparison")
    assert tuple(result["methods"]) == COMPARISON_METHODS
    assert result["subjects_evaluated"] == 1
    assert result["automatic_winner_declared"] is False
    row = result["subjects"][0]
    assert row["initialization_provenance"]["registration_artifact_hash"] == "registration-022"
    assert row["directional_delta_initialization_minus_static"]["lv_dice"] == pytest.approx(0.3)
    assert row["directional_delta_final_minus_initialization"]["lv_hd95_mm"] == pytest.approx(1)
    for suffix in ("json", "csv", "md"):
        assert (tmp_path / "comparison" / f"registration_baseline_comparison.{suffix}").is_file()


def test_other_subject_initialization_artifact_cannot_be_substituted(tmp_path: Path) -> None:
    gate = tmp_path / "gate"
    gate.mkdir()
    (gate / "gate_manifest.json").write_text(
        json.dumps(
            {"manifest_hash": "frozen", "subjects": [{"subject_id": "022", "group": "HCM"}]}
        ),
        encoding="utf-8",
    )
    (gate / "gate_state.json").write_text(
        json.dumps({"subjects": {"022": {"status": "summary_complete"}}}),
        encoding="utf-8",
    )
    _write_subject(gate, "022", mismatched=True)
    with pytest.raises(ValueError, match="subject does not match"):
        compare_registration_baselines(gate, tmp_path / "comparison")
