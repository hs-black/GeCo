"""Gradient-norm based OOD detector."""
from __future__ import annotations

from typing import Any, Optional

import torch

from .base_detector import BaseDetector, DetectorOutput


class GradientNormDetector(BaseDetector):
    name = "gradient_norm"

    def __init__(
        self,
        *,
        threshold: float = 5.0,
        reduction: str = "max",
        direction: str = "greater",
    ) -> None:
        super().__init__(threshold=threshold, direction=direction)
        self.reduction = reduction
        self._history: list[torch.Tensor] = []
        self.step_idx = 0

    def reset_state(self, trajectory: torch.Tensor) -> None:
        self._history.clear()
    def observe(
        self,
        *,
        trajectory: torch.Tensor,
        update: torch.Tensor,
        model: Any,
        condition: Optional[Any],
        step_idx: int,
        active_mask: torch.Tensor,
    ) -> None:
        norms = update.norm().detach()
        self._history.append(norms.cpu())
        self.step_idx += 1

    def finalize(
        self,
        *,
        trajectory: torch.Tensor,
        model: Any,
        condition: Optional[Any],
        active_mask: Optional[torch.Tensor] = None,
    ) -> DetectorOutput:

        stacked = torch.stack(self._history, dim=0).to(trajectory.device)
        
        t = torch.zeros(trajectory.shape[0], device=trajectory.device, dtype=trajectory.dtype)
        scores = torch.tensor([model(trajectory, t, condition).norm().detach()])
        decisions = self._compare(scores)
        # print (f"norms: {stacked}")
        # print (f"last scores: {scores}, \
        #        , mean score: {stacked.mean(dim=0)}, min score: {stacked.median(dim=0).values}")
        details = {
            "history": stacked.cpu().tolist(),
        }
        return DetectorOutput(
            method=self.name,
            scores=scores,
            threshold=self.threshold,
            direction=self.direction,
            is_ood=decisions,
            details=details,
        )

