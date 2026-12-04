import torch
from typing import Optional
from .base_sampler import BaseSampler

class BFGSSampler(BaseSampler):
    """Simplified BFGS sampler using a scalar approximation of the inverse Hessian."""

    def __init__(self, epsilon: float = 1e-8):
        super().__init__()
        self.epsilon = epsilon

    def reset_state(self, initial_trajectory: torch.Tensor):
        self.state['prev_traj'] = None
        self.state['prev_grad'] = None
        self.state['scaling'] = 1.0

    def step(self, stepsize, trajectory: torch.Tensor, model: callable, global_cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        grad = model(trajectory, torch.zeros(trajectory.shape[0], device=trajectory.device), global_cond)
        grad_flat = grad.reshape(-1)
        traj_flat = trajectory.detach().reshape(-1)

        scaling = self.state.get('scaling', 1.0)
        direction = -scaling * grad

        if self.state.get('prev_traj') is not None and self.state.get('prev_grad') is not None:
            s = traj_flat - self.state['prev_traj']
            y = grad_flat - self.state['prev_grad']
            sy = torch.dot(s, y)
            if torch.abs(sy) > self.epsilon:
                scaling = sy / (torch.dot(y, y) + self.epsilon)
                scaling = torch.clamp(scaling, min=self.epsilon)
                self.state['scaling'] = scaling

        self.state['prev_traj'] = traj_flat.clone().detach()
        self.state['prev_grad'] = grad_flat.clone().detach()

        return direction * stepsize
