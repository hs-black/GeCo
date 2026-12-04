import torch
from typing import Optional
from .base_sampler import BaseSampler
from torch.func import jacrev, vmap


class NewtonSampler(BaseSampler):

    def __init__(self, damping: float = 1e-3):
        super().__init__()
        # `damping` plays the role of lambda in Levenberg-Marquardt: it
        # prevents numerical blow-up when the Jacobian is near-singular.
        self.damping = damping

    def step(self, stepsize, trajectory: torch.Tensor, model: callable, global_cond=None) -> torch.Tensor:
        B, N, D = trajectory.shape
        flat_dim = N * D

        # Need grad enabled to compute the Jacobian.
        trajectory = trajectory.detach().requires_grad_(True)

        # 1. Forward pass (kept inside enable_grad so we can differentiate the outputs).
        with torch.enable_grad():
            v_out = model(trajectory, torch.zeros(B, device=trajectory.device), global_cond)  # [B, N, D]
            v_flat = v_out.view(B, -1)  # [B, flat_dim]

            # 2. Per-row batched Jacobian via vector-Jacobian products.
            jac_rows = []
            for i in range(flat_dim):
                # One-hot selector that picks out the i-th output dimension.
                grad_output = torch.zeros_like(v_flat)
                grad_output[:, i] = 1.0

                # Need retain_graph=True because we backprop multiple times.
                grad_input = torch.autograd.grad(
                    outputs=v_flat,
                    inputs=trajectory,
                    grad_outputs=grad_output,
                    create_graph=False,
                    retain_graph=True,
                )[0]

                # grad_input: [B, N, D] -> [B, flat_dim]
                jac_rows.append(grad_input.view(B, -1))

            # Stack along dim=1 to get the Jacobian: [B, flat_dim, flat_dim].
            J_batch = torch.stack(jac_rows, dim=1)

        # 3. Solve the damped Newton system (no grad needed).
        with torch.no_grad():
            eye = torch.eye(flat_dim, device=trajectory.device).unsqueeze(0)
            J_damped = J_batch + self.damping * eye

            # [B, flat_dim, flat_dim] @ [B, flat_dim, 1] = [B, flat_dim, 1]
            delta = torch.linalg.solve(J_damped, -v_flat.unsqueeze(-1)).squeeze(-1)

            return delta.view(B, N, D) * stepsize
