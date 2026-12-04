"""Closed-loop residual based detector."""
from __future__ import annotations

from typing import Any, Optional

import torch

from .base_detector import BaseDetector, DetectorOutput


def _normalize(vec: torch.Tensor) -> torch.Tensor:
    flat = vec.reshape(vec.shape[0], -1)
    norms = flat.norm(dim=1, keepdim=True).clamp_min(1e-8)
    flat = flat / norms
    return flat.reshape_as(vec)


def _inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).reshape(a.shape[0], -1).sum(dim=1)


class LoopResidualDetector(BaseDetector):
    name = "loop_residual"

    def __init__(
        self,
        *,
        delta: float = 5e-2,
        num_probes: int = 4,
        threshold: float = 0.5,
        direction: str = "greater",
    ) -> None:
        super().__init__(threshold=threshold, direction=direction)
        self.delta = float(delta)
        self.num_probes = int(num_probes)
        if self.num_probes <= 0:
            raise ValueError("num_probes must be positive")

    def reset_state(self, trajectory: torch.Tensor) -> None:
        # No persistent state across steps.
        return None

    def _eval_field(
        self,
        model: Any,
        x: torch.Tensor,
        condition: Optional[Any],
    ) -> torch.Tensor:
        with torch.no_grad():
            t = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
            return model(x, t, condition)

    def finalize(
        self,
        *,
        trajectory: torch.Tensor,
        model: Any,
        condition: Optional[Any],
        active_mask: Optional[torch.Tensor] = None,
    ) -> DetectorOutput:
        base = trajectory.detach()
        field_base = self._eval_field(model, base, condition)
        scores = torch.zeros(base.shape[0], device=base.device)

        for _ in range(self.num_probes):
            u = _normalize(torch.randn_like(base))
            v_raw = torch.randn_like(base)
            v_raw = v_raw - _inner(v_raw, u).unsqueeze(1) * u  # remove the component along u
            v = _normalize(v_raw)
            delta_u = self.delta * u
            delta_v = self.delta * v

            field_u = self._eval_field(model, base + delta_u, condition)
            field_v = self._eval_field(model, base + delta_v, condition)
            field_uv = self._eval_field(model, base + delta_u + delta_v, condition)

            loop_residual = self.delta * (
                _inner(field_base, u)
                + _inner(field_u, v)
                - _inner(field_uv, u)
                - _inner(field_v, v)
            )
            scores += loop_residual.abs()

        scores = scores / float(self.num_probes)
        print ("scores:", scores)
        decisions = self._compare(scores)
        details = {
            "delta": self.delta,
            "num_probes": self.num_probes,
        }
        return DetectorOutput(
            method=self.name,
            scores=scores,
            threshold=self.threshold,
            direction=self.direction,
            is_ood=decisions,
            details=details,
        )

