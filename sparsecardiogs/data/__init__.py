"""ACDC data discovery and deterministic full-cine preprocessing."""

from sparsecardiogs.data.acdc import (
    ACDCDataset,
    ACDCSubject,
    SubjectMetadata,
    TemporalIndexMap,
    discover_training_subjects,
    parse_info_cfg,
)
from sparsecardiogs.data.phases import (
    EvaluationPhaseDataset,
    ObservedPhaseDataset,
    PhaseProtocol,
    PhaseSample,
    create_phase_protocol,
)
from sparsecardiogs.data.preprocessing import PreprocessingConfig
from sparsecardiogs.data.segmentation import segmentation_audit, validate_acdc_segmentation

__all__ = [
    "ACDCDataset",
    "ACDCSubject",
    "EvaluationPhaseDataset",
    "ObservedPhaseDataset",
    "PhaseProtocol",
    "PhaseSample",
    "PreprocessingConfig",
    "segmentation_audit",
    "validate_acdc_segmentation",
    "SubjectMetadata",
    "TemporalIndexMap",
    "create_phase_protocol",
    "discover_training_subjects",
    "parse_info_cfg",
]
