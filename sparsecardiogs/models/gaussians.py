"""Canonical ED anisotropic Gaussian representation in physical millimetres."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

CARDIAC_LABELS = frozenset({1, 2, 3})


def quaternion_to_rotation_matrix(quaternion: Tensor) -> Tensor:
    """Convert normalized-on-use ``[w, x, y, z]`` quaternions to rotation matrices."""

    q = functional.normalize(quaternion, dim=-1, eps=1e-12)
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def _sample_intensity(volume: Tensor, voxel_coordinates: Tensor) -> Tensor:
    shape = torch.tensor(volume.shape, dtype=voxel_coordinates.dtype, device=volume.device)
    denominator = torch.clamp(shape - 1, min=1)
    normalized = 2 * voxel_coordinates / denominator - 1
    # grid_sample calls the input dimensions D/H/W but the ACDC array is X/Y/Z.
    grid = normalized[:, [2, 1, 0]].reshape(1, 1, 1, -1, 3)
    values = functional.grid_sample(
        volume.reshape(1, 1, *volume.shape),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return values.reshape(-1, 1)


def _mean_three_neighbor_distance(points: Tensor, chunk_size: int = 1024) -> Tensor:
    if points.shape[0] < 4:
        raise ValueError("At least four Gaussian centers are needed for three-neighbor scale")
    means: list[Tensor] = []
    for start in range(0, points.shape[0], chunk_size):
        distances = torch.cdist(points[start : start + chunk_size], points)
        nearest = distances.topk(k=4, dim=-1, largest=False).values[:, 1:]
        means.append(nearest.mean(dim=-1))
    positive = torch.cat(means).clamp_min(torch.finfo(points.dtype).eps)
    return positive


class CanonicalGaussians(nn.Module):
    """Trainable ED Gaussian parameters with immutable source semantic labels."""

    def __init__(
        self,
        mu: Tensor,
        log_scale: Tensor,
        quaternion: Tensor,
        intensity: Tensor,
        semantic_label: Tensor,
        source_voxel: Tensor,
    ) -> None:
        super().__init__()
        count = mu.shape[0]
        expected = {
            "mu": (count, 3),
            "log_scale": (count, 3),
            "quaternion": (count, 4),
            "intensity": (count, 1),
            "semantic_label": (count,),
            "source_voxel": (count, 3),
        }
        actual = {
            "mu": tuple(mu.shape),
            "log_scale": tuple(log_scale.shape),
            "quaternion": tuple(quaternion.shape),
            "intensity": tuple(intensity.shape),
            "semantic_label": tuple(semantic_label.shape),
            "source_voxel": tuple(source_voxel.shape),
        }
        if actual != expected:
            raise ValueError(
                f"Invalid Gaussian tensor shapes: expected {expected}, received {actual}"
            )
        self.mu = nn.Parameter(mu)
        self.log_scale = nn.Parameter(log_scale)
        self.quaternion = nn.Parameter(quaternion)
        self.intensity = nn.Parameter(intensity)
        self.register_buffer("semantic_label", semantic_label.to(torch.int64))
        self.register_buffer("source_voxel", source_voxel)

    @classmethod
    def from_ed(
        cls,
        volume: Tensor,
        mask: Tensor,
        affine: Tensor,
        *,
        count: int = 8192,
        seed: int = 2026,
    ) -> CanonicalGaussians:
        """Initialize within the ED cardiac mask using affine world coordinates in mm."""

        volume = torch.as_tensor(volume, dtype=torch.float32, device="cpu")
        mask = torch.as_tensor(mask, dtype=torch.int64, device="cpu")
        affine = torch.as_tensor(affine, dtype=torch.float32, device="cpu")
        if volume.ndim != 3 or mask.shape != volume.shape:
            raise ValueError("ED volume and mask must have the same three-dimensional shape")
        if affine.shape != (4, 4):
            raise ValueError("affine must have shape [4, 4]")
        if count < 4:
            raise ValueError("count must be at least four")
        support = torch.nonzero((mask == 1) | (mask == 2) | (mask == 3), as_tuple=False).to(
            torch.float32
        )
        if support.shape[0] == 0:
            raise ValueError("ED mask has no RV, myocardium, or LV voxels")

        generator = torch.Generator(device="cpu").manual_seed(seed)
        if support.shape[0] >= count:
            selected = torch.randperm(support.shape[0], generator=generator)[:count]
        else:
            selected = torch.randint(support.shape[0], (count,), generator=generator)
        source_voxel = support[selected]
        jitter = torch.rand((count, 3), generator=generator) * 0.9 - 0.45
        maximum = torch.tensor(volume.shape, dtype=torch.float32) - 1
        voxel_coordinates = torch.minimum(
            torch.maximum(source_voxel + jitter, torch.zeros(3)), maximum
        )

        homogeneous = torch.cat((voxel_coordinates, torch.ones(count, 1)), dim=-1)
        mu = (homogeneous @ affine.T)[:, :3]
        local_scale = _mean_three_neighbor_distance(mu)
        log_scale = local_scale[:, None].expand(-1, 3).log().clone()
        quaternion = torch.zeros((count, 4), dtype=torch.float32)
        quaternion[:, 0] = 1
        intensity = _sample_intensity(volume, voxel_coordinates)
        source_indices = source_voxel.to(torch.int64).unbind(dim=-1)
        semantic_label = mask[source_indices]
        return cls(
            mu,
            log_scale,
            quaternion,
            intensity,
            semantic_label,
            source_voxel,
        )

    @property
    def scale(self) -> Tensor:
        return self.log_scale.exp()

    @property
    def normalized_quaternion(self) -> Tensor:
        return functional.normalize(self.quaternion, dim=-1, eps=1e-12)

    def covariance(self) -> Tensor:
        """Construct ``R(q) diag(scale**2) R(q)^T`` for every Gaussian."""

        rotation = quaternion_to_rotation_matrix(self.quaternion)
        diagonal = torch.diag_embed(self.scale.square())
        return rotation @ diagonal @ rotation.transpose(-1, -2)
