import torch
from .base_sampler import BaseSampler


class NGDSampler(BaseSampler):
    """Nesterov accelerated gradient (NGD) refinement step.

    v_lookahead = v(x_t + mu * m_{t-1})
    m_t = mu * m_{t-1} + eta * v_lookahead
    x_{t+1} = x_t + m_t
    """

    def __init__(self, mu):
        super().__init__()
        self.mu = mu

    def reset_state(self, initial_trajectory: torch.Tensor):
        self.state['m'] = torch.zeros_like(initial_trajectory,
                                           device=initial_trajectory.device)

    def step(self, stepsize, trajectory, model, global_cond=None):
        m = self.state['m']

        # Nesterov lookahead
        lookahead_traj = trajectory + self.mu * m
        velocity = model(lookahead_traj, torch.zeros(lookahead_traj.shape[0], device=lookahead_traj.device), global_cond)

        # Update momentum buffer.
        m = self.mu * m + velocity * stepsize
        self.state['m'] = m

        # In Nesterov the update equals the new momentum.
        update = m
        return update, velocity
