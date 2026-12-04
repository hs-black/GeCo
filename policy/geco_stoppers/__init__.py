import torch

from .base_stopper import BaseStopper
from .norm_stopper import NormStopper
from .null_stopper import NullStopper
from .stall_stopper import StallStopper


def create_stopper(stopper_config: dict) -> BaseStopper:
    """Factory that builds a stopper instance from a config dict."""
    # No config or name == 'null' -> NullStopper.
    if not stopper_config or stopper_config.get('name') == 'null':
        return NullStopper()

    name = stopper_config.get('name')
    params = stopper_config

    if name == 'norm':
        return NormStopper(gmin=params.get('gmin', 0.005))

    elif name == 'stall':
        return StallStopper(
            atol=params.get('atol', 1e-4),
            patience=params.get('patience', 5),
        )

    else:
        raise ValueError(f"Unknown stopper name: {name}")
