"""Periodic ED-anchored deformation graph for canonical cardiac Gaussians."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from sparsecardiogs.models.gaussians import CanonicalGaussians

SCALE_MODES = frozenset({"unconstrained", "translation_only", "volume_preserving"})
TRANSLATION_MODES = frozenset({"shared_mlp", "global_local_residual", "node_fourier"})


def farthest_point_sample(points: Tensor, count: int) -> Tensor:
    """Return deterministic farthest-point indices, starting farthest from the centroid."""

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape [N, 3]")
    if not 1 <= count <= points.shape[0]:
        raise ValueError("count must be between one and the number of points")
    indices = torch.empty(count, dtype=torch.long, device=points.device)
    first = (points - points.mean(dim=0)).square().sum(dim=-1).argmax()
    indices[0] = first
    minimum_distance = (points - points[first]).square().sum(dim=-1)
    for position in range(1, count):
        next_index = minimum_distance.argmax()
        indices[position] = next_index
        distance = (points - points[next_index]).square().sum(dim=-1)
        minimum_distance = torch.minimum(minimum_distance, distance)
    return indices


class PeriodicTimeEncoding(nn.Module):
    """Integer-frequency Fourier features that identify normalized times zero and one."""

    def __init__(self, frequencies: int = 6) -> None:
        super().__init__()
        if frequencies <= 0:
            raise ValueError("frequencies must be positive")
        self.frequencies = frequencies
        self.register_buffer("harmonics", torch.arange(1, frequencies + 1, dtype=torch.float32))

    def forward(self, time: Tensor) -> Tensor:
        time = torch.as_tensor(time, device=self.harmonics.device, dtype=self.harmonics.dtype)
        angle = 2 * torch.pi * torch.remainder(time, 1.0)[..., None] * self.harmonics
        return torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(start_dim=-2)


class MotionMLP(nn.Module):
    """Four-hidden-layer SiLU network with a zero-initialized output."""

    def __init__(
        self,
        input_dimension: int,
        hidden_dimension: int = 128,
        output_dimension: int = 6,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = input_dimension
        for _ in range(4):
            layers.extend((nn.Linear(width, hidden_dimension), nn.SiLU()))
            width = hidden_dimension
        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(hidden_dimension, output_dimension)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features: Tensor) -> Tensor:
        return self.output(self.hidden(features))


@dataclass(frozen=True)
class DynamicGaussians:
    mu: Tensor
    log_scale: Tensor
    scale: Tensor
    quaternion: Tensor
    intensity: Tensor
    semantic_label: Tensor


@dataclass(frozen=True)
class TranslationComponents:
    """ED-anchored global, zero-mean local, and total control-node translations."""

    global_translation: Tensor
    local_residual: Tensor
    total_translation: Tensor


def evaluate_node_fourier_translation(
    time: Tensor,
    time_encoding: PeriodicTimeEncoding,
    sine_coefficients: Tensor,
    cosine_coefficients: Tensor,
) -> Tensor:
    """Evaluate the repository's ED-anchored node-Fourier translation basis.

    This functional entry point is shared by the model and analytical diagnostics so basis
    ordering and the ``cosine - 1`` anchoring convention cannot diverge.
    """

    if sine_coefficients.shape != cosine_coefficients.shape:
        raise ValueError("Sine and cosine coefficient shapes must match")
    if sine_coefficients.ndim != 3 or sine_coefficients.shape[-1] != 3:
        raise ValueError("Fourier coefficients must have shape [nodes, harmonics, 3]")
    if sine_coefficients.shape[1] != time_encoding.frequencies:
        raise ValueError("Coefficient harmonic count differs from the time encoding")
    time = torch.as_tensor(time, device=sine_coefficients.device, dtype=sine_coefficients.dtype)
    encoded = time_encoding(time)
    sine = encoded[..., 0::2]
    cosine_minus_one = encoded[..., 1::2] - 1
    return torch.einsum("...m,jmc->...jc", sine, sine_coefficients) + torch.einsum(
        "...m,jmc->...jc", cosine_minus_one, cosine_coefficients
    )


class PeriodicGaussianDeformation(nn.Module):
    """Deform canonical Gaussians through an ED-anchored control-node graph."""

    def __init__(
        self,
        canonical: CanonicalGaussians,
        *,
        node_count: int = 1024,
        neighbors: int = 8,
        time_frequencies: int = 6,
        hidden_dimension: int = 128,
        scale_mode: str = "unconstrained",
        translation_mode: str = "shared_mlp",
        node_embedding_dim: int = 8,
        node_embedding_seed: int = 2026,
    ) -> None:
        super().__init__()
        if neighbors != 8:
            raise ValueError("Version 1 requires exactly eight control-node neighbors")
        if node_count <= neighbors:
            raise ValueError(
                "node_count must be greater than neighbors because radius estimation "
                "includes each node and its nearest neighbors"
            )
        if scale_mode not in SCALE_MODES:
            raise ValueError(f"scale_mode must be one of {sorted(SCALE_MODES)}")
        if translation_mode not in TRANSLATION_MODES:
            raise ValueError(f"translation_mode must be one of {sorted(TRANSLATION_MODES)}")
        if node_embedding_dim <= 0:
            raise ValueError("node_embedding_dim must be positive")
        self.canonical = canonical
        self.neighbors = neighbors
        self.scale_mode = scale_mode
        self.translation_mode = translation_mode
        self.node_embedding_dim = node_embedding_dim
        with torch.no_grad():
            node_indices = farthest_point_sample(canonical.mu.detach(), node_count)
            nodes = canonical.mu.detach()[node_indices].clone()
            distances = torch.cdist(canonical.mu.detach(), nodes)
            neighbor_indices = distances.topk(k=neighbors, largest=False).indices
            node_distances = torch.cdist(nodes, nodes)
            radius = node_distances.topk(k=neighbors + 1, largest=False).values[:, 1:].mean(-1)
            radius = radius.clamp_min(torch.finfo(nodes.dtype).eps)
            lower = canonical.mu.detach().amin(dim=0)
            upper = canonical.mu.detach().amax(dim=0)

        self.control_nodes = nn.Parameter(nodes)
        self.log_radius = nn.Parameter(radius.log())
        self.register_buffer("neighbor_indices", neighbor_indices)
        self.register_buffer("spatial_center", (lower + upper) / 2)
        self.register_buffer("spatial_half_extent", ((upper - lower) / 2).clamp_min(1e-6))
        self.time_encoding = PeriodicTimeEncoding(time_frequencies)
        local_input_dimension = 3 + 2 * time_frequencies
        if translation_mode == "global_local_residual":
            generator = torch.Generator(device=nodes.device).manual_seed(node_embedding_seed)
            embeddings = torch.randn(
                node_count,
                node_embedding_dim,
                generator=generator,
                device=nodes.device,
                dtype=nodes.dtype,
            )
            self.node_embeddings = nn.Parameter(0.01 * embeddings)
            local_input_dimension += node_embedding_dim
            self.global_motion_mlp: MotionMLP | None = MotionMLP(
                2 * time_frequencies, hidden_dimension, output_dimension=3
            )
        else:
            self.register_parameter("node_embeddings", None)
            self.global_motion_mlp = None
        if translation_mode == "node_fourier":
            coefficient_shape = (node_count, time_frequencies, 3)
            self.fourier_sine_coefficients = nn.Parameter(
                torch.zeros(coefficient_shape, device=nodes.device, dtype=nodes.dtype)
            )
            self.fourier_cosine_coefficients = nn.Parameter(
                torch.zeros(coefficient_shape, device=nodes.device, dtype=nodes.dtype)
            )
        else:
            self.register_parameter("fourier_sine_coefficients", None)
            self.register_parameter("fourier_cosine_coefficients", None)
        self.motion_mlp = MotionMLP(local_input_dimension, hidden_dimension)

    def _raw_node_motion(self, time: Tensor) -> Tensor:
        encoded = self.time_encoding(time)
        prefix = encoded.shape[:-1]
        spatial = (self.control_nodes - self.spatial_center) / self.spatial_half_extent
        spatial = spatial.reshape((1,) * len(prefix) + spatial.shape).expand(
            *prefix, *spatial.shape
        )
        temporal = encoded[..., None, :].expand(*prefix, self.control_nodes.shape[0], -1)
        features = [spatial, temporal]
        if self.translation_mode == "global_local_residual":
            embeddings = self.node_embeddings.reshape(
                (1,) * len(prefix) + self.node_embeddings.shape
            ).expand(*prefix, *self.node_embeddings.shape)
            features.append(embeddings)
        return self.motion_mlp(torch.cat(features, dim=-1))

    def _anchored_motion(self, time: Tensor) -> tuple[TranslationComponents, Tensor]:
        raw = self._raw_node_motion(time)
        raw_ed = self._raw_node_motion(torch.zeros_like(time))
        anchored = raw - raw_ed
        if self.translation_mode == "node_fourier":
            total_translation = self.node_fourier_translation(time)
            global_translation = total_translation.mean(dim=-2)
            local_residual = total_translation - global_translation[..., None, :]
        elif self.translation_mode == "global_local_residual":
            encoded = self.time_encoding(time)
            encoded_ed = self.time_encoding(torch.zeros_like(time))
            if self.global_motion_mlp is None:
                raise RuntimeError("global_local_residual mode requires a global motion branch")
            global_translation = self.global_motion_mlp(encoded) - self.global_motion_mlp(
                encoded_ed
            )
            raw_local = anchored[..., :3]
            local_residual = raw_local - raw_local.mean(dim=-2, keepdim=True)
            total_translation = global_translation[..., None, :] + local_residual
        else:
            total_translation = anchored[..., :3]
            global_translation = total_translation.mean(dim=-2)
            local_residual = total_translation - global_translation[..., None, :]
        return (
            TranslationComponents(global_translation, local_residual, total_translation),
            anchored[..., 3:],
        )

    def node_fourier_translation(self, time: Tensor) -> Tensor:
        """Evaluate direct node-specific periodic translation in physical millimetres."""

        if self.translation_mode != "node_fourier":
            raise RuntimeError("node_fourier_translation requires translation_mode=node_fourier")
        if self.fourier_sine_coefficients is None or self.fourier_cosine_coefficients is None:
            raise RuntimeError("node_fourier mode requires sine and cosine coefficients")
        return evaluate_node_fourier_translation(
            time,
            self.time_encoding,
            self.fourier_sine_coefficients,
            self.fourier_cosine_coefficients,
        )

    def translation_components(self, time: Tensor) -> TranslationComponents:
        """Return an exact architectural or diagnostic global/local decomposition."""

        time = torch.as_tensor(
            time, device=self.control_nodes.device, dtype=self.control_nodes.dtype
        )
        return self._anchored_motion(time)[0]

    def motion_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return every learned temporal-motion parameter under the selected mode."""

        parameters = list(self.motion_mlp.parameters())
        if self.global_motion_mlp is not None:
            parameters.extend(self.global_motion_mlp.parameters())
        if self.node_embeddings is not None:
            parameters.append(self.node_embeddings)
        if self.fourier_sine_coefficients is not None:
            parameters.append(self.fourier_sine_coefficients)
        if self.fourier_cosine_coefficients is not None:
            parameters.append(self.fourier_cosine_coefficients)
        return tuple(parameters)

    def node_delta(self, time: Tensor) -> Tensor:
        """Return ED-anchored node deltas under the configured dynamic-scale mode."""

        time = torch.as_tensor(
            time, device=self.control_nodes.device, dtype=self.control_nodes.dtype
        )
        translation, raw_log_scale = self._anchored_motion(time)
        if self.scale_mode == "translation_only":
            delta_log_scale = torch.zeros_like(raw_log_scale)
        elif self.scale_mode == "volume_preserving":
            delta_log_scale = raw_log_scale - raw_log_scale.mean(dim=-1, keepdim=True)
        else:
            delta_log_scale = raw_log_scale
        return torch.cat((translation.total_translation, delta_log_scale), dim=-1)

    def _blend_weights(self, gaussian_means: Tensor) -> Tensor:
        neighbors = self.control_nodes[self.neighbor_indices]
        squared_distance = (gaussian_means[:, None, :] - neighbors).square().sum(dim=-1)
        radius = self.log_radius.exp()[self.neighbor_indices]
        log_affinity = -squared_distance / (2 * radius.square().clamp_min(1e-12))
        return functional.softmax(log_affinity, dim=-1)

    def blend_weights(self) -> Tensor:
        """Compute normalized Gaussian weights over each fixed eight-node neighborhood."""

        return self._blend_weights(self.canonical.mu)

    def translation_only_auxiliary(self, time: Tensor) -> DynamicGaussians:
        """Return a motion-only render state with detached canonical appearance.

        Fourier coefficients, control-node coordinates, and node radii remain differentiable.
        Canonical means are detached both as rendered centers and as inputs to skinning weights;
        canonical scale, intensity, and rotation are also detached. Dynamic scale is not
        evaluated into the returned state.
        """

        if self.translation_mode != "node_fourier":
            raise RuntimeError(
                "translation-only auxiliary rendering requires translation_mode=node_fourier"
            )
        time = torch.as_tensor(
            time, device=self.control_nodes.device, dtype=self.control_nodes.dtype
        )
        prefix = time.shape
        node_translation = self.node_fourier_translation(time)
        local_translation = node_translation[..., self.neighbor_indices, :]
        detached_means = self.canonical.mu.detach()
        weights = self._blend_weights(detached_means).reshape(
            (1,) * len(prefix) + (-1, self.neighbors, 1)
        )
        blended_translation = (weights * local_translation).sum(dim=-2)
        canonical_shape = (1,) * len(prefix) + detached_means.shape
        means = detached_means.reshape(canonical_shape) + blended_translation
        detached_log_scale = self.canonical.log_scale.detach().reshape(canonical_shape).expand(
            *prefix, *self.canonical.log_scale.shape
        )
        detached_quaternion = self.canonical.normalized_quaternion.detach().reshape(
            (1,) * len(prefix) + self.canonical.quaternion.shape
        ).expand(*prefix, *self.canonical.quaternion.shape)
        detached_intensity = self.canonical.intensity.detach().reshape(
            (1,) * len(prefix) + self.canonical.intensity.shape
        ).expand(*prefix, *self.canonical.intensity.shape)
        semantic_label = self.canonical.semantic_label.reshape(
            (1,) * len(prefix) + self.canonical.semantic_label.shape
        ).expand(*prefix, *self.canonical.semantic_label.shape)
        return DynamicGaussians(
            mu=means,
            log_scale=detached_log_scale,
            scale=detached_log_scale.exp(),
            quaternion=detached_quaternion,
            intensity=detached_intensity,
            semantic_label=semantic_label,
        )

    def forward(self, time: Tensor) -> DynamicGaussians:
        time = torch.as_tensor(
            time, device=self.control_nodes.device, dtype=self.control_nodes.dtype
        )
        prefix = time.shape
        node_delta = self.node_delta(time)
        local_delta = node_delta[..., self.neighbor_indices, :]
        weights = self.blend_weights().reshape((1,) * len(prefix) + (-1, self.neighbors, 1))
        blended = (weights * local_delta).sum(dim=-2)

        canonical_shape = (1,) * len(prefix) + self.canonical.mu.shape
        mu = self.canonical.mu.reshape(canonical_shape) + blended[..., :3]
        base_log_scale = self.canonical.log_scale.reshape(canonical_shape)
        log_scale = base_log_scale + blended[..., 3:]
        quaternion = self.canonical.normalized_quaternion.reshape(
            (1,) * len(prefix) + self.canonical.quaternion.shape
        ).expand(*prefix, *self.canonical.quaternion.shape)
        intensity = self.canonical.intensity.reshape(
            (1,) * len(prefix) + self.canonical.intensity.shape
        ).expand(*prefix, *self.canonical.intensity.shape)
        semantic_label = self.canonical.semantic_label.reshape(
            (1,) * len(prefix) + self.canonical.semantic_label.shape
        ).expand(*prefix, *self.canonical.semantic_label.shape)
        return DynamicGaussians(
            mu=mu,
            log_scale=log_scale,
            scale=log_scale.exp(),
            quaternion=quaternion,
            intensity=intensity,
            semantic_label=semantic_label,
        )
