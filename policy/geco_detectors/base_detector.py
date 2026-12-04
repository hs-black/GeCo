"""Base classes for GeCO OOD detectors."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

import torch


@dataclass
class DetectorOutput:
    """Structured detection output returned by detectors."""

    method: str
    scores: torch.Tensor
    threshold: Optional[float]
    direction: str
    is_ood: torch.Tensor
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "scores": self._to_list(self.scores),
            "threshold": self.threshold,
            "direction": self.direction,
            "is_ood": [bool(v) for v in self._to_list(self.is_ood)],
            "details": {
                key: self._maybe_tensor_to_list(value)
                for key, value in self.details.items()
            },
        }

    @staticmethod
    def _maybe_tensor_to_list(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return DetectorOutput._to_list(value)
        if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
            return [DetectorOutput._maybe_tensor_to_list(v) for v in value]
        return value

    @staticmethod
    def _to_list(tensor: torch.Tensor) -> list[float]:
        return tensor.detach().cpu().tolist()


class BaseDetector:
    """Interface for GeCO OOD detectors."""

    name: str = "base"
    requires_grad: bool = False

    def __init__(
        self,
        *,
        threshold: Optional[float] = None,
        direction: str = "greater",
    ) -> None:
        if direction not in {"greater", "less"}:
            raise ValueError("direction must be 'greater' or 'less'")
        self.threshold = threshold
        self.direction = direction

    def reset_state(self, trajectory: torch.Tensor) -> None:
        """Reset any detector internal state before sampling begins."""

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
        """Observe a sampler update during rollout."""

    def finalize(
        self,
        *,
        trajectory: torch.Tensor,
        model: Any,
        condition: Optional[Any],
        active_mask: Optional[torch.Tensor] = None,
    ) -> DetectorOutput:
        """Compute final detection decisions after sampling completes."""
        batch = trajectory.shape[0]
        scores = torch.zeros(batch, device=trajectory.device)
        decision = torch.zeros(batch, dtype=torch.bool, device=trajectory.device)
        return DetectorOutput(
            method=self.name,
            scores=scores,
            threshold=self.threshold,
            direction=self.direction,
            is_ood=decision,
            details={},
        )

    def _compare(self, scores: torch.Tensor) -> torch.Tensor:
        if self.threshold is None:
            return torch.zeros_like(scores, dtype=torch.bool)
        if self.direction == "greater":
            return scores > self.threshold
        return scores < self.threshold

