"""Closed-form 3D 4-puff advection-diffusion ground-truth generator and sparse ray sampler."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from renderer import render_rays


SUPPORTED_SPARSE_VIEWS = (3, 5, 10)


@dataclass
class AdvectionDiffusionConfig:
    """Physical and camera parameters for the 4-puff advection-diffusion benchmark."""

    velocity: Tuple[float, float, float] = (0.35, 0.15, 0.25)
    diffusivity: float = 0.015
    puff_centers_0: Tuple[Tuple[float, float, float], ...] = (
        (-0.45, -0.25, -0.30),
        (0.15, -0.35, 0.15),
        (-0.25, 0.30, 0.20),
        (0.20, 0.20, -0.40),
    )
    puff_masses: Tuple[float, ...] = (0.32, 0.28, 0.30, 0.26)
    puff_init_stds: Tuple[float, ...] = (0.13, 0.14, 0.12, 0.15)
    puff_colors: Tuple[Tuple[float, float, float], ...] = (
        (0.95, 0.35, 0.15),  # warm orange-red
        (0.15, 0.70, 0.95),  # cyan-blue
        (0.25, 0.90, 0.45),  # emerald green
        (0.85, 0.75, 0.20),  # amber gold
    )
    domain_min: float = -1.0
    domain_max: float = 1.0
    t_min: float = 0.0
    t_max: float = 1.0
    cam_radius: float = 2.8
    fov_deg: float = 45.0
    near: float = 1.0
    far: float = 4.6
    gt_ray_samples: int = 128


class AnalyticalFourPuffField:
    """Exact closed-form 3D analytical solution for 4-puff scalar advection-diffusion.

    Satisfies:
        d(sigma)/dt + v . grad(sigma) - D * laplacian(sigma) = 0
    identically everywhere in R^3 x [0, inf).
    """

    def __init__(self, config: Optional[AdvectionDiffusionConfig] = None, device: Optional[torch.device] = None) -> None:
        self.cfg = config or AdvectionDiffusionConfig()
        self.device = device or torch.device("cpu")

        self.velocity = torch.tensor(self.cfg.velocity, dtype=torch.float32, device=self.device)  # (3,)
        self.diffusivity = float(self.cfg.diffusivity)
        self.centers_0 = torch.tensor(self.cfg.puff_centers_0, dtype=torch.float32, device=self.device)  # (4, 3)
        self.masses = torch.tensor(self.cfg.puff_masses, dtype=torch.float32, device=self.device)  # (4,)
        self.init_vars = torch.tensor(self.cfg.puff_init_stds, dtype=torch.float32, device=self.device) ** 2  # (4,)
        self.colors = torch.tensor(self.cfg.puff_colors, dtype=torch.float32, device=self.device)  # (4, 3)
        self.mean_color = self.colors.mean(dim=0)  # (3,)

    def to(self, device: torch.device) -> "AnalyticalFourPuffField":
        self.device = device
        self.velocity = self.velocity.to(device)
        self.centers_0 = self.centers_0.to(device)
        self.masses = self.masses.to(device)
        self.init_vars = self.init_vars.to(device)
        self.colors = self.colors.to(device)
        self.mean_color = self.mean_color.to(device)
        return self

    def _puff_densities(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Compute individual puff densities G_k(x, t) of shape (..., 4)."""
        if t.ndim == x.ndim - 1:
            t_exp = t.unsqueeze(-1)  # (..., 1)
        elif t.ndim == x.ndim:
            t_exp = t
        else:
            raise ValueError(f"Incompatible shapes for x {x.shape} and t {t.shape}")

        # Advected centers: (..., 4, 3)
        centers_t = self.centers_0 + t_exp.unsqueeze(-1) * self.velocity
        disp = x.unsqueeze(-2) - centers_t  # (..., 4, 3)
        sq_dist = torch.sum(disp * disp, dim=-1)  # (..., 4)

        # Diffusing variances: s_k^2(t) = s_{k,0}^2 + 2 * D * t
        vars_t = self.init_vars + 2.0 * self.diffusivity * t_exp  # (..., 4)
        norm_const = self.masses / torch.pow(2.0 * math.pi * vars_t, 1.5)
        return norm_const * torch.exp(-sq_dist / (2.0 * vars_t))

    def density(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Evaluate total analytical density sigma(x, t) of shape (..., 1)."""
        g = self._puff_densities(x, t)
        return g.sum(dim=-1, keepdim=True)

    def __call__(self, x: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate analytical density sigma (..., 1) and RGB emission (..., 3)."""
        g = self._puff_densities(x, t)  # (..., 4)
        sigma = g.sum(dim=-1, keepdim=True)  # (..., 1)
        eps = 1e-8
        weighted_rgb = torch.matmul(g, self.colors) + eps * self.mean_color  # (..., 3)
        rgb = weighted_rgb / (sigma + eps)
        return sigma, rgb


def look_at_c2w(cam_pos: torch.Tensor, target: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Build a 4x4 camera-to-world matrix using NeRF/OpenGL camera axes (+X right, +Y up, -Z forward)."""
    device = cam_pos.device
    if target is None:
        target = torch.zeros(3, dtype=cam_pos.dtype, device=device)

    forward = target - cam_pos
    forward = forward / torch.linalg.norm(forward).clamp_min(1e-8)

    world_up = torch.tensor([0.0, 1.0, 0.0], dtype=cam_pos.dtype, device=device)
    if torch.abs(torch.dot(forward, world_up)) > 0.999:
        world_up = torch.tensor([0.0, 0.0, 1.0], dtype=cam_pos.dtype, device=device)

    right = torch.linalg.cross(forward, world_up)
    right = right / torch.linalg.norm(right).clamp_min(1e-8)
    up = torch.linalg.cross(right, forward)

    c2w = torch.eye(4, dtype=cam_pos.dtype, device=device)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = -forward
    c2w[:3, 3] = cam_pos
    return c2w


def generate_camera_poses(
    num_views: int,
    radius: float,
    azimuth_offset_deg: float = 0.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Generate well-distributed 3D camera poses on a sphere around the origin."""
    device = device or torch.device("cpu")
    poses: List[torch.Tensor] = []

    # Alternating non-zero elevations ensure non-coplanar 3D triangulation even for 3 views.
    elev_pattern_deg = (18.0, -16.0, 24.0, -10.0, 8.0)
    for i in range(num_views):
        azim = math.radians(azimuth_offset_deg + (360.0 * i) / float(num_views))
        elev = math.radians(elev_pattern_deg[i % len(elev_pattern_deg)])
        cos_e = math.cos(elev)
        cam_pos = torch.tensor(
            [
                radius * cos_e * math.cos(azim),
                radius * math.sin(elev),
                radius * cos_e * math.sin(azim),
            ],
            dtype=torch.float32,
            device=device,
        )
        poses.append(look_at_c2w(cam_pos))

    return torch.stack(poses, dim=0)  # (V, 4, 4)


def get_camera_rays(
    height: int,
    width: int,
    fov_deg: float,
    c2w: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate world-space ray origins and unit directions for an (H, W) pinhole camera."""
    device = c2w.device
    dtype = c2w.dtype
    focal = 0.5 * width / math.tan(0.5 * math.radians(fov_deg))

    ys, xs = torch.meshgrid(
        torch.arange(height, dtype=dtype, device=device) + 0.5,
        torch.arange(width, dtype=dtype, device=device) + 0.5,
        indexing="ij",
    )
    dirs_cam = torch.stack(
        [
            (xs - 0.5 * width) / focal,
            -(ys - 0.5 * height) / focal,
            -torch.ones_like(xs),
        ],
        dim=-1,
    )
    dirs_cam = dirs_cam / torch.linalg.norm(dirs_cam, dim=-1, keepdim=True)

    rays_d = torch.matmul(dirs_cam, c2w[:3, :3].T)
    rays_d = rays_d / torch.linalg.norm(rays_d, dim=-1, keepdim=True)
    rays_o = c2w[:3, 3].expand_as(rays_d)
    return rays_o.reshape(-1, 3), rays_d.reshape(-1, 3)


class SparseAdvectionDiffusionDataset:
    """Synthetic sparse-view dynamic dataset for RTE-NeRF (supports 3, 5, and 10 views)."""

    def __init__(
        self,
        num_views: int = 5,
        num_times: int = 8,
        image_res: int = 64,
        config: Optional[AdvectionDiffusionConfig] = None,
        device: Optional[torch.device] = None,
        azimuth_offset_deg: float = 0.0,
        allow_any_views: bool = False,
    ) -> None:
        if not allow_any_views and num_views not in SUPPORTED_SPARSE_VIEWS:
            raise ValueError(
                f"num_views={num_views} not in supported sparse presets {SUPPORTED_SPARSE_VIEWS}. "
                "Pass allow_any_views=True to override."
            )

        self.cfg = config or AdvectionDiffusionConfig()
        self.device = device or torch.device("cpu")
        self.num_views = num_views
        self.num_times = num_times
        self.image_res = image_res

        self.field = AnalyticalFourPuffField(self.cfg, device=self.device)
        self.poses = generate_camera_poses(
            num_views=num_views,
            radius=self.cfg.cam_radius,
            azimuth_offset_deg=azimuth_offset_deg,
            device=self.device,
        )
        self.timestamps = torch.linspace(
            self.cfg.t_min, self.cfg.t_max, num_times, dtype=torch.float32, device=self.device
        )

        self.rays_o, self.rays_d, self.rays_t, self.target_rgb = self._prerender_views()

    @torch.no_grad()
    def _prerender_views(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        all_o, all_d, all_t, all_rgb = [], [], [], []
        chunk = 8192
        for v_idx in range(self.num_views):
            ro, rd = get_camera_rays(
                height=self.image_res,
                width=self.image_res,
                fov_deg=self.cfg.fov_deg,
                c2w=self.poses[v_idx],
            )
            num_pix = ro.shape[0]
            for t_val in self.timestamps:
                rt = torch.full((num_pix, 1), float(t_val.item()), dtype=torch.float32, device=self.device)
                rgb_chunks = []
                for start in range(0, num_pix, chunk):
                    end = min(start + chunk, num_pix)
                    out = render_rays(
                        field_fn=self.field,
                        rays_o=ro[start:end],
                        rays_d=rd[start:end],
                        rays_t=rt[start:end],
                        near=self.cfg.near,
                        far=self.cfg.far,
                        num_samples=self.cfg.gt_ray_samples,
                        perturb=False,
                    )
                    rgb_chunks.append(out["rgb"])
                all_o.append(ro)
                all_d.append(rd)
                all_t.append(rt)
                all_rgb.append(torch.cat(rgb_chunks, dim=0))

        return (
            torch.cat(all_o, dim=0),
            torch.cat(all_d, dim=0),
            torch.cat(all_t, dim=0),
            torch.cat(all_rgb, dim=0),
        )

    def __len__(self) -> int:
        return self.rays_o.shape[0]

    def sample_rays(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a random minibatch of training rays across sparse views and timestamps."""
        idx = torch.randint(0, self.rays_o.shape[0], (batch_size,), device=self.device)
        return self.rays_o[idx], self.rays_d[idx], self.rays_t[idx], self.target_rgb[idx]

    @torch.no_grad()
    def render_novel_views(
        self,
        num_novel_views: int = 4,
        timestamps: Sequence[float] = (0.0, 0.33, 0.67, 1.0),
        image_res: Optional[int] = None,
        azimuth_offset_deg: float = 37.5,
    ) -> List[Dict[str, object]]:
        """Generate novel camera poses and analytical ground-truth RGB images for evaluation."""
        res = image_res or self.image_res
        novel_poses = generate_camera_poses(
            num_views=num_novel_views,
            radius=self.cfg.cam_radius,
            azimuth_offset_deg=azimuth_offset_deg,
            device=self.device,
        )
        views: List[Dict[str, object]] = []
        chunk = 8192
        for v_idx in range(num_novel_views):
            ro, rd = get_camera_rays(res, res, self.cfg.fov_deg, novel_poses[v_idx])
            num_pix = ro.shape[0]
            for t_val in timestamps:
                rt = torch.full((num_pix, 1), float(t_val), dtype=torch.float32, device=self.device)
                rgb_chunks = []
                for start in range(0, num_pix, chunk):
                    end = min(start + chunk, num_pix)
                    out = render_rays(
                        field_fn=self.field,
                        rays_o=ro[start:end],
                        rays_d=rd[start:end],
                        rays_t=rt[start:end],
                        near=self.cfg.near,
                        far=self.cfg.far,
                        num_samples=self.cfg.gt_ray_samples,
                        perturb=False,
                    )
                    rgb_chunks.append(out["rgb"])
                gt_img = torch.cat(rgb_chunks, dim=0).reshape(res, res, 3)
                views.append(
                    {
                        "view_idx": v_idx,
                        "time": float(t_val),
                        "rays_o": ro,
                        "rays_d": rd,
                        "rays_t": rt,
                        "gt_rgb": gt_img,
                        "height": res,
                        "width": res,
                    }
                )
        return views

    @torch.no_grad()
    def sample_3d_grid(self, grid_res: int, time_val: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return flattened 3D grid coordinates in [-1, 1]^3 and analytical GT densities."""
        coords_1d = torch.linspace(self.cfg.domain_min, self.cfg.domain_max, grid_res, device=self.device)
        gx, gy, gz = torch.meshgrid(coords_1d, coords_1d, coords_1d, indexing="ij")
        pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
        ts = torch.full((pts.shape[0], 1), float(time_val), dtype=torch.float32, device=self.device)
        gt_sigma = self.field.density(pts, ts)
        return pts, gt_sigma
