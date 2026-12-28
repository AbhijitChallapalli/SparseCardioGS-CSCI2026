"""Observed-only masked-denoising feature pretraining and immutable artifacts."""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import Tensor

from sparsecardiogs.data.phases import ObservedPhaseDataset
from sparsecardiogs.environment import environment_report
from sparsecardiogs.models.features import (
    FEATURE_ARCHITECTURE,
    ObservedFeatureAutoencoder3D,
    ObservedFeatureEncoder3D,
)
from sparsecardiogs.optimization import configuration_hash, configure_determinism

FEATURE_ARTIFACT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class FeaturePretrainingConfig:
    steps: int = 1000
    batch_size: int = 1
    optimizer: str = "AdamW"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    noise_standard_deviation: float = 0.03
    intensity_scale_range: tuple[float, float] = (0.9, 1.1)
    intensity_bias_range: tuple[float, float] = (-0.05, 0.05)
    mask_fraction: float = 0.25
    mask_block_size: tuple[int, int, int] = (8, 8, 4)
    seed: int = 2026

    def __post_init__(self) -> None:
        if self.steps <= 0 or self.batch_size != 1:
            raise ValueError("Feature pretraining requires positive steps and batch_size=1")
        if self.optimizer != "AdamW":
            raise ValueError("Feature pretraining optimizer must be AdamW")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("Feature pretraining optimizer values are invalid")
        if self.noise_standard_deviation < 0:
            raise ValueError("Noise standard deviation must be non-negative")
        if not 0 < self.mask_fraction < 1:
            raise ValueError("Mask fraction must lie strictly between zero and one")
        if len(self.mask_block_size) != 3 or min(self.mask_block_size) <= 0:
            raise ValueError("Mask block size must contain three positive values")


def feature_pretraining_config_from_mapping(config: dict[str, Any]) -> FeaturePretrainingConfig:
    settings = config.get("feature_pretraining")
    if not isinstance(settings, dict):
        raise ValueError("Feature configuration requires feature_pretraining")
    required = {
        "steps",
        "batch_size",
        "optimizer",
        "learning_rate",
        "weight_decay",
        "noise_standard_deviation",
        "intensity_scale_range",
        "intensity_bias_range",
        "mask_fraction",
        "mask_block_size",
        "seed",
    }
    missing = required - settings.keys()
    if missing:
        raise ValueError(f"Feature pretraining configuration is missing: {sorted(missing)}")
    architecture = settings.get("architecture", {})
    if architecture.get("name") != FEATURE_ARCHITECTURE:
        raise ValueError(f"Feature architecture must be {FEATURE_ARCHITECTURE}")
    expected = ObservedFeatureEncoder3D.architecture_record()
    for field in ("input_channels", "feature_channels", "downsampling_strides"):
        if architecture.get(field) != expected[field]:
            raise ValueError(f"Feature architecture field {field} is not the controlled value")
    if architecture.get("normalization") != "GroupNorm":
        raise ValueError("Feature architecture normalization must be GroupNorm")
    if architecture.get("activation") != "SiLU":
        raise ValueError("Feature architecture activation must be SiLU")
    if architecture.get("decoder") != "trilinear_interpolation_conv3d":
        raise ValueError("Feature decoder must use trilinear interpolation and Conv3d")
    return FeaturePretrainingConfig(
        steps=int(settings["steps"]),
        batch_size=int(settings["batch_size"]),
        optimizer=str(settings["optimizer"]),
        learning_rate=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
        noise_standard_deviation=float(settings["noise_standard_deviation"]),
        intensity_scale_range=tuple(float(value) for value in settings["intensity_scale_range"]),
        intensity_bias_range=tuple(float(value) for value in settings["intensity_bias_range"]),
        mask_fraction=float(settings["mask_fraction"]),
        mask_block_size=tuple(int(value) for value in settings["mask_block_size"]),
        seed=int(settings["seed"]),
    )


def _stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def observed_data_hash(observed: ObservedPhaseDataset) -> str:
    """Hash only the immutable images actually owned by the training view."""

    digest = hashlib.sha256()
    digest.update(np.asarray(observed.normalized_indices, dtype=np.int64).tobytes())
    for sample in observed:
        frame = np.ascontiguousarray(sample.frame, dtype=np.float32)
        digest.update(np.asarray(frame.shape, dtype=np.int64).tobytes())
        digest.update(frame.tobytes())
    return digest.hexdigest()


def preprocessing_fingerprint(
    config: dict[str, Any], *, processed_affine: np.ndarray, processed_shape: tuple[int, ...]
) -> str:
    return _stable_hash(
        {
            "preprocessing": config["preprocessing"],
            "processed_affine": np.asarray(processed_affine, dtype=np.float64).tolist(),
            "processed_shape": list(processed_shape),
        }
    )


def encoder_state_hash(state: dict[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _random_uniform(
    bounds: tuple[float, float], *, generator: torch.Generator, device: torch.device
) -> Tensor:
    return torch.empty((), device=device).uniform_(bounds[0], bounds[1], generator=generator)


def block_mask(
    shape: tuple[int, int, int],
    *,
    block_size: tuple[int, int, int],
    fraction: float,
    generator: torch.Generator,
    device: torch.device,
) -> Tensor:
    """Select a deterministic fraction of non-overlapping spatial blocks."""

    grid = tuple((size + block - 1) // block for size, block in zip(shape, block_size, strict=True))
    total_blocks = int(np.prod(grid))
    selected_count = max(1, round(fraction * total_blocks))
    selected = torch.randperm(total_blocks, generator=generator, device=device)[:selected_count]
    mask = torch.zeros(shape, dtype=torch.bool, device=device)
    for flat in selected.tolist():
        gx = flat // (grid[1] * grid[2])
        remainder = flat % (grid[1] * grid[2])
        gy, gz = divmod(remainder, grid[2])
        starts = (gx * block_size[0], gy * block_size[1], gz * block_size[2])
        ends = tuple(
            min(start + block, size)
            for start, block, size in zip(starts, block_size, shape, strict=True)
        )
        mask[starts[0] : ends[0], starts[1] : ends[1], starts[2] : ends[2]] = True
    return mask


def corrupt_observed_volume(
    volume: Tensor,
    config: FeaturePretrainingConfig,
    *,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """Apply scale, bias, Gaussian noise, then zero-valued spatial block masking."""

    if volume.ndim != 5 or volume.shape[0:2] != (1, 1):
        raise ValueError("Pretraining corruption expects one [1,1,X,Y,Z] volume")
    device = volume.device
    scale = _random_uniform(config.intensity_scale_range, generator=generator, device=device)
    bias = _random_uniform(config.intensity_bias_range, generator=generator, device=device)
    noise = torch.randn(volume.shape, generator=generator, device=device, dtype=volume.dtype)
    corrupted = volume * scale + bias + config.noise_standard_deviation * noise
    mask = block_mask(
        tuple(volume.shape[-3:]),
        block_size=config.mask_block_size,
        fraction=config.mask_fraction,
        generator=generator,
        device=device,
    )
    return corrupted.masked_fill(mask[None, None], 0), mask


def masked_l1_reconstruction(
    prediction: Tensor, target: Tensor, roi_mask: Tensor | None
) -> Tensor:
    absolute = (prediction - target).abs()
    if roi_mask is None:
        return absolute.mean()
    mask = roi_mask.to(device=prediction.device, dtype=prediction.dtype)[None, None]
    denominator = mask.sum()
    if denominator.item() <= 0:
        raise ValueError("Feature-pretraining ROI must contain positive voxels")
    return (absolute * mask).sum() / denominator


def pretrain_observed_feature_encoder(
    observed: ObservedPhaseDataset,
    *,
    config: FeaturePretrainingConfig,
    resolved_config: dict[str, Any],
    subject_id: str,
    processed_affine: np.ndarray,
    roi_mask: Tensor,
    output_directory: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    """Train from the restricted observed view and write one exclusive artifact directory."""

    directory = Path(output_directory)
    if directory.exists():
        raise FileExistsError(f"Refusing to overwrite feature artifact: {directory}")
    if tuple(observed.normalized_indices) != tuple(
        resolved_config["feature_pretraining"]["observed_normalized_indices"]
    ):
        raise ValueError("Resolved feature phase list differs from ObservedPhaseDataset")
    if observed.protocol.es_normalized_index in observed.normalized_indices:
        raise RuntimeError("Feature pretraining requires hidden ES")
    configure_determinism(config.seed, deterministic=True)
    generator = torch.Generator(device=device.type).manual_seed(config.seed)
    model = ObservedFeatureAutoencoder3D().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    roi = roi_mask.to(device=device, dtype=torch.float32)
    history: list[dict[str, float | int]] = []
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        for step in range(config.steps):
            sample = observed.at_position(step % len(observed))
            target = torch.tensor(sample.frame, device=device, dtype=torch.float32)[None, None]
            corrupted, mask = corrupt_observed_volume(target, config, generator=generator)
            prediction, _ = model(corrupted)
            loss = masked_l1_reconstruction(prediction, target, roi)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            history.append(
                {
                    "step": step,
                    "normalized_phase_index": sample.normalized_index,
                    "loss": float(loss.detach().cpu()),
                    "masked_fraction_actual": float(mask.float().mean().cpu()),
                }
            )
    deterministic_warnings = [
        str(item.message)
        for item in caught_warnings
        if "determin" in str(item.message).lower()
    ]

    directory.mkdir(parents=True, exist_ok=False)
    state = {name: value.detach().cpu() for name, value in model.encoder.state_dict().items()}
    state_hash = encoder_state_hash(state)
    config_hash = configuration_hash(resolved_config)
    data_hash = observed_data_hash(observed)
    preprocessing_hash = preprocessing_fingerprint(
        resolved_config,
        processed_affine=processed_affine,
        processed_shape=tuple(next(iter(observed)).frame.shape),
    )
    identity = _stable_hash(
        {
            "subject_id": subject_id,
            "seed": config.seed,
            "configuration_hash": config_hash,
            "preprocessing_fingerprint": preprocessing_hash,
            "observed_data_hash": data_hash,
            "observed_normalized_indices": list(observed.normalized_indices),
        }
    )
    torch.save(
        {
            "schema_version": FEATURE_ARTIFACT_SCHEMA_VERSION,
            "architecture": ObservedFeatureEncoder3D.architecture_record(),
            "state_dict": state,
        },
        directory / "encoder.pt",
    )
    with (directory / "resolved_config.yaml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump(resolved_config, stream, sort_keys=True)
    history_summary = {
        "steps": config.steps,
        "initial_loss": history[0]["loss"],
        "final_loss": history[-1]["loss"],
        "minimum_loss": min(float(record["loss"]) for record in history),
        "history": history,
    }
    (directory / "training_history.json").write_text(
        json.dumps(history_summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    runtime = environment_report()
    manifest_core = {
        "schema_version": FEATURE_ARTIFACT_SCHEMA_VERSION,
        "artifact_identity": identity,
        "subject_id": subject_id,
        "seed": config.seed,
        "observed_normalized_indices": list(observed.normalized_indices),
        "held_out_targets_accessed": False,
        "encoder_architecture": ObservedFeatureEncoder3D.architecture_record(),
        "configuration_hash": config_hash,
        "preprocessing_fingerprint": preprocessing_hash,
        "observed_data_hash": data_hash,
        "encoder_state_hash": state_hash,
        "git_commit": runtime["git_commit"],
        "environment": runtime,
        "deterministic_algorithms_warn_only": True,
        "pytorch_deterministic_warnings": deterministic_warnings,
    }
    manifest = {**manifest_core, "artifact_hash": _stable_hash(manifest_core)}
    (directory / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return {"artifact_directory": str(directory), **manifest}


def load_feature_encoder_artifact(
    directory: str | Path,
    *,
    device: torch.device,
    expected_subject_id: str | None = None,
    expected_observed_indices: tuple[int, ...] | None = None,
    expected_seed: int | None = None,
    expected_observed_data_hash: str | None = None,
    expected_preprocessing_fingerprint: str | None = None,
) -> tuple[ObservedFeatureEncoder3D, dict[str, Any]]:
    """Load and verify an immutable feature encoder without any fallback or pretraining."""

    artifact = Path(directory)
    manifest_path = artifact / "artifact_manifest.json"
    weights_path = artifact / "encoder.pt"
    if not manifest_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Feature encoder artifact is incomplete: {artifact}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != FEATURE_ARTIFACT_SCHEMA_VERSION:
        raise ValueError("Feature artifact schema is unsupported")
    artifact_hash = manifest.pop("artifact_hash", None)
    if artifact_hash != _stable_hash(manifest):
        raise ValueError("Feature artifact manifest hash mismatch")
    manifest["artifact_hash"] = artifact_hash
    checks = {
        "subject_id": expected_subject_id,
        "observed_normalized_indices": (
            None if expected_observed_indices is None else list(expected_observed_indices)
        ),
        "seed": expected_seed,
        "observed_data_hash": expected_observed_data_hash,
        "preprocessing_fingerprint": expected_preprocessing_fingerprint,
    }
    for field, expected in checks.items():
        if expected is not None and manifest.get(field) != expected:
            raise ValueError(f"Feature artifact {field} does not match the requested run")
    payload = torch.load(weights_path, map_location="cpu", weights_only=True)
    if payload.get("schema_version") != FEATURE_ARTIFACT_SCHEMA_VERSION:
        raise ValueError("Feature encoder weights schema is unsupported")
    if payload.get("architecture") != ObservedFeatureEncoder3D.architecture_record():
        raise ValueError("Feature encoder architecture does not match the controlled model")
    state = payload["state_dict"]
    if encoder_state_hash(state) != manifest["encoder_state_hash"]:
        raise ValueError("Feature encoder state hash mismatch")
    encoder = ObservedFeatureEncoder3D()
    encoder.load_state_dict(state, strict=True)
    encoder.to(device)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder, manifest
