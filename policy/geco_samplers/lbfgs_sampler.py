import torch
from typing import Optional, List, Tuple
from .base_sampler import BaseSampler

class LBFGSSampler(BaseSampler):
    """L-BFGS sampler: two-loop recursion with bounded history approximating Newton."""

    def __init__(self, history_size: int = 10, epsilon: float = 1e-8):
        super().__init__()
        self.history_size = history_size
        self.epsilon = epsilon

    def reset_state(self, initial_trajectory: torch.Tensor):
        self.state['s_list']: List[torch.Tensor] = []
        self.state['y_list']: List[torch.Tensor] = []
        self.state['prev_traj'] = None
        self.state['prev_grad'] = None

    def _two_loop(self, grad_flat: torch.Tensor) -> torch.Tensor:
        s_list: List[torch.Tensor] = self.state['s_list']
        y_list: List[torch.Tensor] = self.state['y_list']
        q = grad_flat
        alphas = []

        for s, y in zip(reversed(s_list), reversed(y_list)):
            rho = 1.0 / (torch.dot(y, s) + self.epsilon)
            alpha = rho * torch.dot(s, q)
            alphas.append(alpha)
            q = q - alpha * y

        if s_list:
            s_last, y_last = s_list[-1], y_list[-1]
            gamma = torch.dot(s_last, y_last) / (torch.dot(y_last, y_last) + self.epsilon)
            r = gamma * q
        else:
            r = q

        for (s, y), alpha in zip(zip(s_list, y_list), reversed(alphas)):
            rho = 1.0 / (torch.dot(y, s) + self.epsilon)
            beta = rho * torch.dot(y, r)
            r = r + s * (alpha - beta)

        return r

    def step(self, stepsize, trajectory: torch.Tensor, model: callable, global_cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        grad = model(trajectory, torch.zeros(trajectory.shape[0], device=trajectory.device), global_cond)
        grad_flat = grad.reshape(-1)
        traj_flat = trajectory.detach().reshape(-1)

        if self.state.get('prev_traj') is not None and self.state.get('prev_grad') is not None:
            s = traj_flat - self.state['prev_traj']
            y = grad_flat - self.state['prev_grad']
            if torch.dot(s, y) > self.epsilon:
                self.state['s_list'].append(s)
                self.state['y_list'].append(y)
                if len(self.state['s_list']) > self.history_size:
                    self.state['s_list'].pop(0)
                    self.state['y_list'].pop(0)

        direction = -self._two_loop(grad_flat)

        self.state['prev_traj'] = traj_flat.clone().detach()
        self.state['prev_grad'] = grad_flat.clone().detach()

        return direction.reshape_as(trajectory) * stepsize
