"""Factory for GeCO OOD detectors."""
from __future__ import annotations

from typing import Any, Dict, Optional

from .base_detector import BaseDetector
from .divergence_detector import DivergenceDetector
from .gradient_norm_detector import GradientNormDetector
from .loop_residual_detector import LoopResidualDetector
from .null_detector import NullDetector


def create_detector(detector_config: Optional[Dict[str, Any]]) -> BaseDetector:
    if not detector_config:
        return NullDetector()

    name = str(detector_config.get("name", "null")).lower()
    params = dict(detector_config)
    params.pop("name", None)

    if name == "null":
        return NullDetector()
    if name in {"gradient_norm", "grad_norm", "norm"}:
        return GradientNormDetector(**params)
    if name in {"loop", "loop_residual", "curl"}:
        return LoopResidualDetector(**params)
    if name in {"divergence", "div"}:
        return DivergenceDetector(**params)

    raise ValueError(f"Unknown detector name: {name}")


__all__ = [
    "BaseDetector",
    "create_detector",
]

