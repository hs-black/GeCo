"""Detector that performs no OOD detection."""
from __future__ import annotations

from typing import Any, Optional

import torch

from .base_detector import BaseDetector, DetectorOutput


class NullDetector(BaseDetector):
    name = "null"

    def __init__(self) -> None:
        super().__init__(threshold=None)

    def finalize(
        self,
        *,
        trajectory: torch.Tensor,
        model: Any,
        condition: Optional[Any],
        active_mask: Optional[torch.Tensor] = None,
    ) -> DetectorOutput:
        batch = trajectory.shape[0]
        scores = torch.zeros(batch, device=trajectory.device)
        decisions = torch.zeros(batch, dtype=torch.bool, device=trajectory.device)
        return DetectorOutput(
            method=self.name,
            scores=scores,
            threshold=self.threshold,
            direction=self.direction,
            is_ood=decisions,
            details={"notes": "No OOD detection performed."},
        )

