from typing import List

from .base_scheduler import BaseStepScheduler


class FixedStepScheduler(BaseStepScheduler):
    """Always uses the same step size for a fixed number of steps."""

    def __init__(self, num_steps: int, stepsize: float):
        super().__init__(num_steps=num_steps, base_stepsize=stepsize)

    def get_schedule(self) -> List[float]:
        return [self.base_stepsize for _ in range(self.num_steps)]
