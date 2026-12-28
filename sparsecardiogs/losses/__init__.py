"""Version-1 SparseCardioGS observed-image and motion regularization losses."""

from sparsecardiogs.losses.correspondence import (
    LocalNormalizedCrossCorrelationLoss,
    local_normalized_cross_correlation_loss,
    local_normalized_cross_correlation_metrics,
)
from sparsecardiogs.losses.feature_correspondence import (
    FeatureCorrespondenceConfig,
    FrozenFeatureCorrespondence,
    MultiScaleFeatureLoss,
    multiscale_cosine_feature_loss,
)
from sparsecardiogs.losses.objective import (
    LossComponents,
    LossWeights,
    control_node_edges,
    myocardial_incompressibility_loss,
    reconstruction_loss,
    reconstruction_metrics,
    scale_regularization_loss,
    spatial_motion_smoothness_loss,
    temporal_acceleration_loss,
    total_objective,
)
from sparsecardiogs.losses.registration_displacement import registration_displacement_loss
from sparsecardiogs.losses.temporal_variation import (
    ObservedTemporalVariationWeights,
    build_observed_temporal_variation_weights,
)

__all__ = [
    "LocalNormalizedCrossCorrelationLoss",
    "FeatureCorrespondenceConfig",
    "FrozenFeatureCorrespondence",
    "LossComponents",
    "LossWeights",
    "MultiScaleFeatureLoss",
    "ObservedTemporalVariationWeights",
    "build_observed_temporal_variation_weights",
    "control_node_edges",
    "local_normalized_cross_correlation_loss",
    "local_normalized_cross_correlation_metrics",
    "myocardial_incompressibility_loss",
    "multiscale_cosine_feature_loss",
    "reconstruction_loss",
    "reconstruction_metrics",
    "registration_displacement_loss",
    "scale_regularization_loss",
    "spatial_motion_smoothness_loss",
    "temporal_acceleration_loss",
    "total_objective",
]
