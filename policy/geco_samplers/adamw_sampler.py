import torch
from .base_sampler import BaseSampler


class AdamWSampler(BaseSampler):
    """AdamW-style refinement step with decoupled weight decay."""

    def __init__(self,
                 stepsize,
                 beta1=0.9,
                 beta2=0.999,
                 epsilon=1e-8,
                 weight_decay=1e-2,
                 normalize_velocity=True,
                 normalization_eps=1e-8):
        super().__init__(stepsize)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.normalize_velocity = normalize_velocity
        self.normalization_eps = normalization_eps

    def reset_state(self, initial_trajectory: torch.Tensor):
        self.state['t_step'] = 0  # optimizer step counter
        self.state['m'] = torch.zeros_like(initial_trajectory,
                                           device=initial_trajectory.device)
        self.state['v'] = torch.zeros_like(initial_trajectory,
                                           device=initial_trajectory.device)

    def step(self, stepsize, trajectory, model, global_cond=None):
        # 1. Velocity "gradient".
        g = model(trajectory, torch.zeros(trajectory.shape[0], device=trajectory.device), global_cond)

        if self.normalize_velocity:
            dims = tuple(range(1, g.ndim))
            if dims:
                norm = torch.linalg.norm(g, dim=dims, keepdim=True)
            else:
                norm = g.abs()
            g = g / (norm + self.normalization_eps)

        # 2. Advance optimizer step.
        self.state['t_step'] += 1
        m = self.state['m']
        v = self.state['v']

        # 3. First and second moments.
        m = self.beta1 * m + (1 - self.beta1) * g
        v = self.beta2 * v + (1 - self.beta2) * (g ** 2)

        # 4. Bias correction.
        m_hat = m / (1 - self.beta1 ** self.state['t_step'])
        v_hat = v / (1 - self.beta2 ** self.state['t_step'])

        # 5. Persist updated moments.
        self.state['m'] = m
        self.state['v'] = v

        # 6. Adam part of the update.
        adam_update = stepsize * m_hat / (torch.sqrt(v_hat) + self.epsilon)

        # 7. Decoupled weight decay.
        # The outer loop applies x = x + update, so to mimic AdamW's
        # x = x - (adam_update + lr * decay * x) we return adam_update - lr * decay * x.
        decay_update = stepsize * self.weight_decay * trajectory

        return adam_update - decay_update, g
