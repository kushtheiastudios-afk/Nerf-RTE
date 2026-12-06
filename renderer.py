"""Differentiable emission-absorption Radiative Transfer Equation (RTE) volume renderer."""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def sample_stratified_rays(
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    near: float,
    far: float,
    num_samples: int = 64,
    perturb: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample points along rays using stratified sampling in [near, far].

    Args:
        rays_o: Ray origins of shape (B, 3).
        rays_d: Unit ray directions of shape (B, 3).
        near: Near integration bound.
        far: Far integration bound.
        num_samples: Number of stratified samples per ray (N_s).
        perturb: Whether to add uniform jitter within each stratum.

    Returns:
        pts: Sampled 3D world coordinates of shape (B, N_s, 3).
        z_vals: Ray distances of shape (B, N_s).
        deltas: Step lengths along the ray of shape (B, N_s).
    """
    batch_size = rays_o.shape[0]
    device = rays_o.device
    dtype = rays_o.dtype

    edges = torch.linspace(near, far, num_samples + 1, device=device, dtype=dtype)
    lower = edges[:-1].unsqueeze(0).expand(batch_size, num_samples)
    upper = edges[1:].unsqueeze(0).expand(batch_size, num_samples)

    if perturb:
        u = torch.rand(batch_size, num_samples, device=device, dtype=dtype)
        z_vals = lower + u * (upper - lower)
    else:
        z_vals = 0.5 * (lower + upper)

    bin_width = (far - near) / float(num_samples)
    deltas = torch.empty_like(z_vals)
    if num_samples > 1:
        deltas[:, :-1] = z_vals[:, 1:] - z_vals[:, :-1]
    deltas[:, -1] = bin_width

    pts = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * z_vals.unsqueeze(-1)
    return pts, z_vals, deltas


def composite_emission_absorption(
    sigma: torch.Tensor,
    rgb: torch.Tensor,
    deltas: torch.Tensor,
    z_vals: torch.Tensor,
    bg_color: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Integrate emission-absorption RTE along sampled rays via Beer-Lambert quadrature.

    RTE integral:
        I(r) = integral_{near}^{far} T(s) * sigma(s) * c(s) ds + T(far) * c_bg
        T(s) = exp(-integral_{near}^{s} sigma(u) du)

    Args:
        sigma: Predicted volume density of shape (B, N_s, 1).
        rgb: Predicted RGB emission of shape (B, N_s, 3).
        deltas: Ray step sizes of shape (B, N_s).
        z_vals: Ray sample distances of shape (B, N_s).
        bg_color: Optional background RGB color tensor broadcastable to (B, 3).

    Returns:
        Dictionary with 'rgb' (B, 3), 'acc' (B, 1), 'depth' (B, 1), and 'weights' (B, N_s).
    """
    tau = sigma.squeeze(-1).clamp_min(0.0) * deltas  # (B, N_s)
    alpha = 1.0 - torch.exp(-tau)  # (B, N_s)

    zeros = torch.zeros_like(tau[:, :1])
    accum_tau = torch.cat([zeros, torch.cumsum(tau[:, :-1], dim=-1)], dim=-1)
    transmittance = torch.exp(-accum_tau)  # (B, N_s)

    weights = transmittance * alpha  # (B, N_s)
    rgb_map = torch.sum(weights.unsqueeze(-1) * rgb, dim=-2)  # (B, 3)
    acc_map = torch.sum(weights, dim=-1, keepdim=True)  # (B, 1)
    depth_map = torch.sum(weights * z_vals, dim=-1, keepdim=True)  # (B, 1)

    if bg_color is not None:
        rgb_map = rgb_map + (1.0 - acc_map) * bg_color

    return {
        "rgb": rgb_map,
        "acc": acc_map,
        "depth": depth_map,
        "weights": weights,
    }


def render_rays(
    field_fn: Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    rays_t: torch.Tensor,
    near: float,
    far: float,
    num_samples: int = 64,
    perturb: bool = True,
    bg_color: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Render a batch of dynamic rays through a radiance/density field.

    Args:
        field_fn: Callable mapping (pts, ts) -> (sigma, rgb).
        rays_o: Ray origins of shape (B, 3).
        rays_d: Unit ray directions of shape (B, 3).
        rays_t: Ray timestamps of shape (B, 1).
        near: Near ray bound.
        far: Far ray bound.
        num_samples: Stratified samples per ray (N_s=64).
        perturb: Stratified jitter flag.
        bg_color: Optional background color.

    Returns:
        Dictionary of rendered outputs ('rgb', 'acc', 'depth', 'weights').
    """
    pts, z_vals, deltas = sample_stratified_rays(
        rays_o=rays_o,
        rays_d=rays_d,
        near=near,
        far=far,
        num_samples=num_samples,
        perturb=perturb,
    )
    batch_size, n_s, _ = pts.shape
    if rays_t.ndim == 1:
        rays_t = rays_t.unsqueeze(-1)
    ts = rays_t.unsqueeze(1).expand(batch_size, n_s, 1)

    sigma, rgb = field_fn(pts.reshape(-1, 3), ts.reshape(-1, 1))
    sigma = sigma.reshape(batch_size, n_s, 1)
    rgb = rgb.reshape(batch_size, n_s, 3)

    return composite_emission_absorption(
        sigma=sigma,
        rgb=rgb,
        deltas=deltas,
        z_vals=z_vals,
        bg_color=bg_color,
    )


def photometric_l2_loss(pred_rgb: torch.Tensor, target_rgb: torch.Tensor) -> torch.Tensor:
    """Compute photometric L2 (MSE) loss between rendered and target RGB colors."""
    return F.mse_loss(pred_rgb, target_rgb)
