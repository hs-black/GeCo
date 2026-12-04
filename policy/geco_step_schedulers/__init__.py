from typing import Optional

from .base_scheduler import BaseStepScheduler
from .fixed_scheduler import FixedStepScheduler
from .linear_scheduler import LinearStepScheduler
from .custom_scheduler import CustomStepScheduler

def create_step_scheduler(
    config: Optional[dict],
    *,
    default_stepsize: float,
) -> BaseStepScheduler:
    """Factory to build step-size schedulers.

    Args:
        config: Scheduler configuration. If ``None``, a fixed scheduler is created.
        fallback_steps: Number of steps to use when the config omits it.
        default_stepsize: Base step size used when the config does not specify one.
    """
    name = config["name"].lower()
    params = config["params"]
    num_steps = params["steps"]

    if name == "fixed":
        return FixedStepScheduler(num_steps=num_steps, stepsize=params.get("stepsize", default_stepsize))

    elif name in {"linear", "linear_decay", "linear_increase"}:
        start_stepsize = float(params.get("start_stepsize", params.get("stepsize", default_stepsize)))
        end_stepsize = float(
            params.get(
                "end_stepsize",
                params.get(
                    "target_stepsize",
                    default_stepsize * 0.1 if name == "linear_decay" else default_stepsize,
                ),
            )
        )
        return LinearStepScheduler(
            num_steps=num_steps,
            start_stepsize=start_stepsize,
            end_stepsize=end_stepsize,
        )    
    elif name in {"custom"}:
        return CustomStepScheduler(num_steps=num_steps, stepsize_list=params.get("stepsize_list", [default_stepsize]))

    else:
        raise ValueError(f"Unknown step-size scheduler name: {name}")


__all__ = [
    "BaseStepScheduler",
    "FixedStepScheduler",
    "LinearStepScheduler",
    "create_step_scheduler",
]
