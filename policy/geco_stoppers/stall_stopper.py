import torch

from .base_stopper import BaseStopper


class StallStopper(BaseStopper):
    """Stop a sample when its trajectory barely changes for `patience` steps.

    Concretely: stop once the per-step update norm has stayed below `atol`
    for `patience` consecutive iterations.
    """

    def __init__(self, atol=1e-4, patience=5, **kwargs):
        super().__init__(**kwargs)
        self.atol = atol
        self.patience = patience

    def reset_state(self, initial_trajectory: torch.Tensor):
        # Number of consecutive stalled steps per sample.
        self.state['stall_count'] = torch.zeros(
            initial_trajectory.shape[0],
            device=initial_trajectory.device,
            dtype=torch.int32,
        )

    def check(self,
              update: torch.Tensor,
              trajectory: torch.Tensor,
              active_mask: torch.Tensor,
              ) -> torch.Tensor:
        # Per-sample update norm.
        update_norm = update.norm(dim=(-2, -1), keepdim=False)  # (B,)

        # Mark samples whose update has barely moved this step.
        has_stalled = (update_norm < self.atol)

        # Increment the stall counter for stalled samples; reset it otherwise.
        self.state['stall_count'][has_stalled] += 1
        self.state['stall_count'][~has_stalled] = 0

        # A sample stops once it has stalled for more than `patience` steps.
        should_stop = (self.state['stall_count'] > self.patience)

        # Stay active only if previously active AND not stopped this step.
        return active_mask & (~should_stop)
