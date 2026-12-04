import torch
from typing import Optional
from .base_sampler import BaseSampler


class SVRGSampler(BaseSampler):
    """Stochastic Variance Reduced Gradient (SVRG) sampler.

    Uses a snapshot gradient as a control variate to reduce variance in the
    gradient estimate.
    """

    def __init__(self, epoch_length: int = 10):
        super().__init__()
        self.epoch_length = max(1, epoch_length)

    def reset_state(self, initial_trajectory: torch.Tensor):
        self.state['step'] = 0
        self.state['snapshot_traj'] = initial_trajectory.detach().clone()
        self.state['snapshot_grad'] = None

    def _refresh_snapshot(self, model: callable, global_cond: Optional[torch.Tensor]):
        traj = self.state['snapshot_traj']
        self.state['snapshot_grad'] = model(
            traj,
            torch.zeros(traj.shape[0], device=traj.device),
            global_cond,
        )

    def step(self, stepsize, trajectory: torch.Tensor, model: callable, global_cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Refresh the snapshot at the start of each epoch.
        if self.state.get('step', 0) % self.epoch_length == 0 or self.state.get('snapshot_grad') is None:
            self.state['snapshot_traj'] = trajectory.detach().clone()
            self._refresh_snapshot(model, global_cond)

        current_grad = model(trajectory, torch.zeros(trajectory.shape[0], device=trajectory.device), global_cond)
        snapshot_traj = self.state['snapshot_traj']
        snapshot_grad = self.state['snapshot_grad']

        # Re-evaluate the snapshot model on the current trajectory as a control variate.
        control_grad = model(snapshot_traj, torch.zeros(snapshot_traj.shape[0], device=snapshot_traj.device), global_cond)
        variance_reduced_grad = current_grad - control_grad + snapshot_grad

        self.state['step'] += 1
        return variance_reduced_grad * stepsize
