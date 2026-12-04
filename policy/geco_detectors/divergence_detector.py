"""Divergence-based detector using Hutchinson's estimator."""
from __future__ import annotations

from typing import Any, Optional

import torch

from .base_detector import BaseDetector, DetectorOutput


def _normalize(vec: torch.Tensor) -> torch.Tensor:
    flat = vec.reshape(vec.shape[0], -1)
    norms = flat.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return (flat / norms).reshape_as(vec)


class DivergenceDetector(BaseDetector):
    name = "divergence"
    requires_grad = True

    def __init__(
        self,
        *,
        num_probes: int = 4,
        threshold: float = 0.0,
        direction: str = "greater",
    ) -> None:
        super().__init__(threshold=threshold, direction=direction)
        self.num_probes = int(num_probes)
        if self.num_probes <= 0:
            raise ValueError("num_probes must be positive")

    def reset_state(self, trajectory: torch.Tensor) -> None:
        return None

    def _estimate_divergence(
        self,
        *,
        x: torch.Tensor,
        model: Any,
        condition: Optional[Any],
    ) -> torch.Tensor:
        scores = torch.zeros(x.shape[0], device=x.device)
        x_local = x.clone().detach().requires_grad_(True)
        for _ in range(self.num_probes):
            z = _normalize(torch.randn_like(x_local))
            t = torch.zeros(x_local.shape[0], device=x_local.device, dtype=x_local.dtype)
            f = model(x_local, t, condition)
            dot = (f * z).reshape(x_local.shape[0], -1).sum(dim=1)
            total = dot.sum()
            grads = torch.autograd.grad(total, x_local, retain_graph=False)[0]
            contribution = (grads * z).reshape(x_local.shape[0], -1).sum(dim=1)
            scores += contribution
            x_local.grad = None
        scores /= float(self.num_probes)
        return scores

    def finalize(
        self,
        *,
        trajectory: torch.Tensor,
        model: Any,
        condition: Optional[Any],
        active_mask: Optional[torch.Tensor] = None,
    ) -> DetectorOutput:
        with torch.enable_grad():
            scores = self._estimate_divergence(x=trajectory, model=model, condition=condition)
        print ("scores:", scores)
        decisions = self._compare(scores)
        details = {"num_probes": self.num_probes}
        return DetectorOutput(
            method=self.name,
            scores=scores.detach(),
            threshold=self.threshold,
            direction=self.direction,
            is_ood=decisions.detach(),
            details=details,
        )

