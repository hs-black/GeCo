import torch

from .base_stopper import BaseStopper


class NormStopper(BaseStopper):
    """Stop refining a sample once its update has L2 norm below `gmin`.

    Implements the convergence criterion ||f_theta(a_k, s)|| < tau_opt
    described in Section 3.3 of the paper.
    """

    def __init__(self, gmin=0.005, **kwargs):
        super().__init__(**kwargs)
        self.gmin = gmin

    def check(self,
              update: torch.Tensor,
              trajectory: torch.Tensor,
              active_mask: torch.Tensor,
              ) -> torch.Tensor:
        # update has shape (B, T, Da). Compute per-sample L2 norm.
        update_norm = update.norm(dim=(-2, -1), keepdim=False)  # (B,)

        # Keep refining while the norm is still above the threshold.
        is_active = (update_norm > self.gmin)

        # Stay active only if previously active AND not yet converged.
        return active_mask & is_active
