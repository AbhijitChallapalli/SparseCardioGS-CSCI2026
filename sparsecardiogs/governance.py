"""Run-cohort guardrails that prevent tuning on locked evaluation results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class CohortRole(str, Enum):
    DEVELOPMENT = "development"
    LOCKED_EVALUATION = "locked_evaluation"


class LockedEvaluationViolation(RuntimeError):
    """Raised when locked evaluation data is requested for a tuning operation."""


@dataclass(frozen=True)
class CohortRunGuard:
    role: CohortRole
    split_manifest: Path
    automatic_hyperparameter_selection: bool

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> CohortRunGuard:
        """Require every run configuration to declare its cohort and tuning policy."""

        try:
            governance = config["governance"]
            role_value = governance["role"]
            split_manifest = governance["split_manifest"]
            automatic_selection = governance["automatic_hyperparameter_selection"]
        except KeyError as error:
            raise ValueError(f"Missing run governance configuration key: {error}") from error
        try:
            role = CohortRole(role_value)
        except ValueError as error:
            raise ValueError("governance.role must identify a supported cohort") from error
        if not isinstance(automatic_selection, bool):
            raise ValueError("governance.automatic_hyperparameter_selection must be a boolean")
        guard = cls(
            role=role,
            split_manifest=Path(split_manifest),
            automatic_hyperparameter_selection=automatic_selection,
        )
        if guard.role is CohortRole.LOCKED_EVALUATION and guard.automatic_hyperparameter_selection:
            raise LockedEvaluationViolation(
                "Automatic hyperparameter selection is forbidden for locked evaluation runs"
            )
        return guard

    def require_hyperparameter_selection(self) -> None:
        """Permit automatic selection only for explicitly declared development runs."""

        if self.role is not CohortRole.DEVELOPMENT:
            raise LockedEvaluationViolation(
                "Locked evaluation results must never be used for hyperparameter selection"
            )
        if not self.automatic_hyperparameter_selection:
            raise RuntimeError("Automatic hyperparameter selection is disabled for this run")

    def validate_manifest_role(self, manifest: Mapping[str, Any]) -> None:
        if manifest.get("role") != self.role.value:
            raise ValueError(
                f"Run role {self.role.value!r} does not match manifest role "
                f"{manifest.get('role')!r}"
            )
