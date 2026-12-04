import torch
from typing import Optional
from .base_sampler import BaseSampler


class MuonSampler(BaseSampler):
    """Muon (MomentUm Orthogonalized by Newton-Schulz) sampler.

    Combines Nesterov-style momentum with Newton-Schulz iteration to
    orthogonalize the update before applying it. Adapted from the original
    Muon optimizer (designed for weight updates) to action-space refinement.
    """

    def __init__(self,
                 stepsize,
                 mu=0.95,          # momentum coefficient typical of Muon
                 epsilon=1e-12,
                 **kwargs):
        super().__init__(stepsize)
        self.mu = mu
        self.epsilon = epsilon

        # Muon-5 (5-iter Newton-Schulz) coefficients from Keller Jordan's blog.
        self.c1 = 3.4445
        self.c2 = 4.7750
        self.c3 = 2.0315

    def reset_state(self, initial_trajectory: torch.Tensor):
        self.state['m'] = torch.zeros_like(initial_trajectory,
                                           device=initial_trajectory.device)

    def _newton_schulz5(self, X: torch.Tensor) -> torch.Tensor:
        """Apply 5-iteration Newton-Schulz to a batch of 2D matrices [B, T, Da].

        Approximates X @ (X^T X)^(-1/2), i.e. orthogonalizes X.
        """

        # 1. Per-sample Frobenius normalization.
        # X shape: [B, T, Da]
        frob_norm = torch.norm(X, p='fro', dim=(-2, -1), keepdim=True)
        X_norm = X / (frob_norm + self.epsilon)

        # 2. Polynomial terms via batched matmul.
        # X_norm: [B, T, Da]
        X_T = X_norm.transpose(-1, -2)  # [B, Da, T]

        # X_2 = X.T @ X
        X_2 = torch.bmm(X_T, X_norm)    # [B, Da, Da]

        # X_3 = X @ X_2
        X_3 = torch.bmm(X_norm, X_2)    # [B, T, Da]

        # X_5 = X_3 @ X_2
        X_5 = torch.bmm(X_3, X_2)       # [B, T, Da]

        # 3. Combine using the Muon-5 coefficients:
        #    M_ortho = c1*X_norm - c2*X_3 + c3*X_5
        # We multiply back by the original Frobenius norm so the returned vector
        # only changes direction, not magnitude.
        return (self.c1 * X_norm -
                self.c2 * X_3 +
                self.c3 * X_5) * (frob_norm + self.epsilon)

    def step(self, stepsize,
             trajectory: torch.Tensor,
             model: callable,
             global_cond: Optional[torch.Tensor] = None
             ) -> torch.Tensor:

        m = self.state['m']

        # 1. Nesterov-style: evaluate velocity at the lookahead point.
        #    (`m` already absorbs the previous step size.)
        lookahead_traj = trajectory + self.mu * m
        velocity = model(lookahead_traj, torch.zeros(lookahead_traj.shape[0], device=lookahead_traj.device), global_cond)

        # 2. Raw Nesterov momentum update:
        #    m_t = mu * m_{t-1} + stepsize * velocity(x_t + mu * m_{t-1})
        raw_update = self.mu * m + velocity * stepsize

        # 3. Persist the raw momentum for the next lookahead.
        self.state['m'] = raw_update

        # 4. Orthogonalize the update direction (Muon's core idea).
        final_update = self._newton_schulz5(raw_update)

        # 5. Return the orthogonalized update.
        return final_update
