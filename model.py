"""Compact Coordinate MLP for dynamic density and radiance fields in RTE-NeRF."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierEncoding(nn.Module):
    """Sinusoidal Fourier positional encoding with C-infinity smoothness.

    Maps an input vector u of shape (..., D) to:
        [u, sin(2^0 * pi * u), cos(2^0 * pi * u), ..., sin(2^(L-1) * pi * u), cos(2^(L-1) * pi * u)]
    when include_input=True.
    """

    def __init__(self, in_dims: int, num_freqs: int, include_input: bool = True) -> None:
        super().__init__()
        self.in_dims = in_dims
        self.num_freqs = num_freqs
        self.include_input = include_input

        freqs = (2.0 ** torch.arange(num_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=True)

        self.out_dims = (in_dims if include_input else 0) + 2 * in_dims * num_freqs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode coordinates of shape (..., in_dims)."""
        # x_freq shape: (..., in_dims, num_freqs)
        x_freq = x.unsqueeze(-1) * self.freqs
        sin_feat = torch.sin(x_freq).reshape(*x.shape[:-1], self.in_dims * self.num_freqs)
        cos_feat = torch.cos(x_freq).reshape(*x.shape[:-1], self.in_dims * self.num_freqs)
        if self.include_input:
            return torch.cat([x, sin_feat, cos_feat], dim=-1)
        return torch.cat([sin_feat, cos_feat], dim=-1)


class RTENeRFModel(nn.Module):
    """Compact Coordinate MLP for dynamic 3D density and RGB emission fields.

    Architecture:
    - Separate spatial (L_s=6) and temporal (L_t=4) Fourier positional encodings.
    - 5 hidden linear layers x 128 units with smooth C-infinity SiLU activations
      so first- and second-order spatial/temporal derivatives remain non-zero.
    - Shifted Softplus density head (sigma >= 0) and Sigmoid RGB head (rgb in [0, 1]).
    """

    def __init__(
        self,
        spatial_freqs: int = 6,
        temporal_freqs: int = 4,
        hidden_dim: int = 128,
        num_layers: int = 5,
        density_shift: float = -2.0,
        include_input: bool = True,
    ) -> None:
        super().__init__()
        self.spatial_enc = FourierEncoding(in_dims=3, num_freqs=spatial_freqs, include_input=include_input)
        self.temporal_enc = FourierEncoding(in_dims=1, num_freqs=temporal_freqs, include_input=include_input)
        self.density_shift = density_shift
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        in_dim = self.spatial_enc.out_dims + self.temporal_enc.out_dims

        layers = []
        curr_dim = in_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(curr_dim, hidden_dim))
            layers.append(nn.SiLU())
            curr_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)

        self.density_head = nn.Linear(hidden_dim, 1)
        self.rgb_head = nn.Linear(hidden_dim, 3)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def _encode_features(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.ndim < x.ndim:
            t = t.unsqueeze(-1)
        enc_x = self.spatial_enc(x)
        enc_t = self.temporal_enc(t)
        h = torch.cat([enc_x, enc_t], dim=-1)
        return self.backbone(h)

    def density(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Compute only volume density sigma(x, t) to avoid unnecessary RGB graph ops in PDE loss."""
        feat = self._encode_features(x, t)
        raw_sigma = self.density_head(feat)
        return F.softplus(raw_sigma + self.density_shift, beta=1.0)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict volume density sigma (..., 1) and RGB emission (..., 3) at (x, t)."""
        feat = self._encode_features(x, t)
        sigma = F.softplus(self.density_head(feat) + self.density_shift, beta=1.0)
        rgb = torch.sigmoid(self.rgb_head(feat))
        return sigma, rgb

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def param_size_mb(self) -> float:
        """Return parameter memory footprint in megabytes (float32)."""
        total_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        return total_bytes / (1024.0 ** 2)
