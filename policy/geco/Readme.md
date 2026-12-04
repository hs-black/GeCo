# `policy/geco/` — time-unconditional transport

This subpackage implements the time-unconditional transport used by the
GeCO policy. The interpolant API exposed here (`Transport`, `ICPlan` /
`GVPCPlan` / `VPCPlan`, `Transport.path_sampler.plan(...)`, the
`ModelType` / `WeightType` / `PathType` enums, etc.) is **adapted from prior
work**:

- The path-sampler / interpolant scaffolding (linear, GVP, VP couplings;
  the `Transport` class; `compute_drift`, `compute_sigma_t`,
  `compute_diffusion`, the `ode` / `sde` integrators, ...) follows the
  Flow Matching / Stochastic Interpolants formulation [1] and the SiT
  (Scalable Interpolant Transformer) implementation [2].
- The time-unconditional training principle and the velocity-rescaling
  target `c(gamma)` (`Transport.get_ct`) are from Equilibrium Matching [3].

Our contribution in this directory is limited:

- We use the stationary field exposed by this transport for **action-space
  optimization** rather than image generation. At inference time GeCO refines
  an action chunk by following `f_theta(., t = 0)` until its norm drops below
  a convergence threshold (see [`policy/geco_samplers/`](../geco_samplers)
  and [`policy/geco_stoppers/`](../geco_stoppers)).
- The truncated-linear `c(gamma)` schedule is wired through `get_ct` and
  `training_losses` so that demonstrated actions form stable attractors of
  the learned field. The rescaling parameters (`alpha_0 = 0.1`, `lambda = 4`)
  are described in Section 3.2 / Appendix C.3 of the paper.

The files in `transport/` (`path.py`, `transport.py`, `integrators.py`,
`utils.py`) are largely unchanged from the upstream implementations and are
vendored here so this repository stays self-contained.

## References

[1] Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le.
    *Flow Matching for Generative Modeling.* ICLR, 2023.

[2] N. Ma, M. Goldstein, M. S. Albergo, N. M. Boffi, E. Vanden-Eijnden,
    S. Xie. *SiT: Exploring Flow and Diffusion-based Generative Models with
    Scalable Interpolant Transformers.* ECCV, 2024.

[3] R. Wang et al. *Equilibrium Matching: Generative Modeling with Implicit
    Energy-based Models.* 2025.
