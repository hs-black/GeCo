import torch
from .base_sampler import BaseSampler


class GDSampler(BaseSampler):
    """Vanilla gradient descent on the stationary velocity field.

    x_{t+1} = x_t + eta * v(x_t)
    """

    def __init__(self):
        super().__init__()

    def step(self, stepsize, trajectory, model, global_cond=None):
        velocity = model(trajectory, torch.zeros(trajectory.shape[0], device=trajectory.device), global_cond)
        update = velocity * stepsize
        return update, velocity
