"""PyTorch autograd physics module for the 3D scalar advection-diffusion PDE residual."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


class AdvectionDiffusionLoss(nn.Module):
    """Exact autograd-based scalar advection-diffusion PDE residual loss.

    Computes:
        r(x, t) = d(sigma)/dt + v . grad_x(sigma) - D * div^2(sigma)
    across N_c collocation points sampled uniformly in the spatiotemporal domain,
    returning L_pde = mean(r^2).
    """

    def __init__(
        self,
        velocity: Tuple[float, float, float],
        diffusivity: float,
        num_collocation: int = 4096,
        domain_min: float = -1.0,
        domain_max: float = 1.0,
        t_min: float = 0.0,
        t_max: float = 1.0,
    ) -> None:
        super().__init__()
        self.register_buffer("velocity", torch.tensor(velocity, dtype=torch.float32).view(1, 3))
        self.diffusivity = float(diffusivity)
        self.num_collocation = int(num_collocation)
        self.domain_min = float(domain_min)
        self.domain_max = float(domain_max)
        self.t_min = float(t_min)
        self.t_max = float(t_max)

    def sample_collocation_points(
        self,
        device: torch.device,
        num_points: int | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample uniform spatiotemporal collocation points in [domain_min, domain_max]^3 x [t_min, t_max]."""
        n_c = num_points or self.num_collocation
        x = torch.empty((n_c, 3), dtype=torch.float32, device=device).uniform_(self.domain_min, self.domain_max)
        t = torch.empty((n_c, 1), dtype=torch.float32, device=device).uniform_(self.t_min, self.t_max)
        return x, t

    def compute_derivatives(
        self,
        density_fn,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute sigma, d_sigma/dt, grad_x(sigma), and spatial Laplacian div^2(sigma)."""
        x = x.detach().requires_grad_(True)
        t = t.detach().requires_grad_(True)

        sigma = density_fn(x, t)
        if sigma.ndim == 1:
            sigma = sigma.unsqueeze(-1)

        ones = torch.ones_like(sigma)
        grad_x, grad_t = torch.autograd.grad(
            outputs=sigma,
            inputs=(x, t),
            grad_outputs=ones,
            create_graph=True,
            retain_graph=True,
        )

        laplacian = torch.zeros_like(sigma)
        for dim in range(3):
            grad_dim = grad_x[:, dim : dim + 1]
            second_deriv = torch.autograd.grad(
                outputs=grad_dim,
                inputs=x,
                grad_outputs=torch.ones_like(grad_dim),
                create_graph=True,
                retain_graph=True,
            )[0][:, dim : dim + 1]
            laplacian = laplacian + second_deriv

        return sigma, grad_t, grad_x, laplacian

    def forward(
        self,
        model: nn.Module,
        x: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Evaluate scalar advection-diffusion PDE residual loss across collocation points."""
        device = self.velocity.device
        if x is None or t is None:
            x, t = self.sample_collocation_points(device=device)

        density_fn = model.density if hasattr(model, "density") else (lambda px, pt: model(px, pt)[0])
        sigma, dsigma_dt, grad_sigma, laplacian = self.compute_derivatives(density_fn, x, t)

        advection = torch.sum(grad_sigma * self.velocity, dim=-1, keepdim=True)
        residual = dsigma_dt + advection - self.diffusivity * laplacian
        pde_loss = torch.mean(residual * residual)

        stats = {
            "pde_rms": float(torch.sqrt(pde_loss.detach().clamp_min(1e-12)).item()),
            "sigma_mean": float(sigma.detach().mean().item()),
            "laplacian_rms": float(torch.sqrt(torch.mean(laplacian.detach() ** 2)).item()),
        }
        return pde_loss, stats
