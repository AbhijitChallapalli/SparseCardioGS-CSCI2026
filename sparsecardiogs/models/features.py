"""Small three-dimensional feature autoencoder for observed-only self-supervision."""

from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor, nn
from torch.nn import functional as F

FEATURE_LEVELS = ("F1", "F2", "F3")
FEATURE_ARCHITECTURE = "observed_cine_3d_groupnorm_v1"


def _block(input_channels: int, output_channels: int) -> nn.Sequential:
    groups = 4 if output_channels == 16 else 8
    return nn.Sequential(
        nn.Conv3d(input_channels, output_channels, kernel_size=3, padding=1),
        nn.GroupNorm(groups, output_channels),
        nn.SiLU(),
        nn.Conv3d(output_channels, output_channels, kernel_size=3, padding=1),
        nn.GroupNorm(groups, output_channels),
        nn.SiLU(),
    )


class ObservedFeatureEncoder3D(nn.Module):
    """Fully convolutional 1->16->32->64 encoder with three returned feature scales."""

    architecture_name = FEATURE_ARCHITECTURE

    def __init__(self) -> None:
        super().__init__()
        self.block1 = _block(1, 16)
        self.down1 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=3, stride=(2, 2, 1), padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.down2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, stride=(2, 2, 2), padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.block3 = nn.Sequential(
            nn.Conv3d(64, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )

    def forward(self, volume: Tensor) -> dict[str, Tensor]:
        if volume.ndim != 5 or volume.shape[1] != 1:
            raise ValueError("Feature encoder expects [B,1,X,Y,Z]")
        f1 = self.block1(volume)
        f2 = self.block2(self.down1(f1))
        f3 = self.block3(self.down2(f2))
        return {"F1": f1, "F2": f2, "F3": f3}

    @classmethod
    def architecture_record(cls) -> dict[str, object]:
        return {
            "name": cls.architecture_name,
            "input_channels": 1,
            "feature_channels": [16, 32, 64],
            "downsampling_strides": [[2, 2, 1], [2, 2, 2]],
            "normalization": "GroupNorm",
            "activation": "SiLU",
            "feature_levels": list(FEATURE_LEVELS),
            "decoder": "trilinear_interpolation_conv3d",
        }


class ObservedFeatureDecoder3D(nn.Module):
    """Lightweight interpolation-and-convolution decoder from F3 to the input grid."""

    def __init__(self) -> None:
        super().__init__()
        self.refine2 = nn.Sequential(
            nn.Conv3d(64, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.refine1 = nn.Sequential(
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
        )
        self.output = nn.Conv3d(16, 1, kernel_size=3, padding=1)

    def forward(
        self,
        feature: Tensor,
        *,
        intermediate_shape: tuple[int, int, int],
        output_shape: tuple[int, int, int],
    ) -> Tensor:
        value = F.interpolate(
            feature, size=intermediate_shape, mode="trilinear", align_corners=False
        )
        value = self.refine2(value)
        value = F.interpolate(value, size=output_shape, mode="trilinear", align_corners=False)
        return self.output(self.refine1(value))


class ObservedFeatureAutoencoder3D(nn.Module):
    """Pretraining-only encoder/decoder composition."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = ObservedFeatureEncoder3D()
        self.decoder = ObservedFeatureDecoder3D()

    def forward(self, volume: Tensor) -> tuple[Tensor, Mapping[str, Tensor]]:
        features = self.encoder(volume)
        reconstruction = self.decoder(
            features["F3"],
            intermediate_shape=tuple(features["F2"].shape[-3:]),
            output_shape=tuple(volume.shape[-3:]),
        )
        return reconstruction, features


def freeze_feature_encoder(encoder: ObservedFeatureEncoder3D) -> ObservedFeatureEncoder3D:
    """Put an artifact encoder in its immutable SparseCardioGS inference state."""

    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    return encoder


def feature_parameters_are_frozen(encoder: nn.Module) -> bool:
    return not encoder.training and all(
        not parameter.requires_grad and parameter.grad is None
        for parameter in encoder.parameters()
    )
