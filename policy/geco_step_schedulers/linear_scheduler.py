from typing import List

import torch

from .base_scheduler import BaseStepScheduler


class LinearStepScheduler(BaseStepScheduler):
    """Linearly interpolates step sizes between a start and end value."""

    def __init__(self, num_steps: int, start_stepsize: float, end_stepsize: float):
        super().__init__(num_steps=num_steps, base_stepsize=start_stepsize)
        self.end_stepsize = float(end_stepsize)

    def get_schedule(self) -> List[float]:
        if self.num_steps <= 1:
            return [self.end_stepsize]
        schedule = torch.linspace(
            self.base_stepsize, self.end_stepsize, steps=self.num_steps, dtype=torch.float32
        )
        return schedule.tolist()
