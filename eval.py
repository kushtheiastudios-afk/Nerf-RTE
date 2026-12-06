"""Evaluation script for RTE-NeRF: novel-view PSNR/SSIM, 3D L2 density error, and PNGs."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import zlib
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from dataset import AdvectionDiffusionConfig, SparseAdvectionDiffusionDataset
from model import RTENeRFModel
from renderer import render_rays


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) for images in [0, 1]."""
    mse = F.mse_loss(pred, target).item()
    return -10.0 * math.log10(max(mse, 1e-10))


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g)
    return kernel_2d.view(1, 1, window_size, window_size).expand(channels, 1, window_size, window_size).contiguous()


def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Compute structural similarity (SSIM) on (H, W, 3) images in [0, 1]."""
    x = pred.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    y = target.permute(2, 0, 1).unsqueeze(0)
    channels = x.shape[1]
    window = _gaussian_window(window_size, sigma, channels, x.device)
    pad = window_size // 2

    mu_x = F.conv2d(x, window, padding=pad, groups=channels)
    mu_y = F.conv2d(y, window, padding=pad, groups=channels)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.conv2d(x * x, window, padding=pad, groups=channels) - mu_x_sq
    sigma_y_sq = F.conv2d(y * y, window, padding=pad, groups=channels) - mu_y_sq
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=channels) - mu_xy

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = num / den.clamp_min(1e-12)
    return float(ssim_map.mean().item())


def _write_png_stdlib(rgb_uint8: torch.Tensor, path: str) -> None:
    """Minimal pure-Python PNG writer for (H, W, 3) uint8 CPU tensors if PIL/matplotlib are unavailable."""
    h, w, c = rgb_uint8.shape
    if c != 3:
        raise ValueError("Expected (H, W, 3) tensor")
    raw_rows = []
    data = rgb_uint8.contiguous().tolist()
    for row in data:
        flat_row = bytearray([0])  # filter type 0
        for px in row:
            flat_row.extend(px)
        raw_rows.append(bytes(flat_row))
    raw = b"".join(raw_rows)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
    with open(path, "wb") as f:
        f.write(png_bytes)


def save_side_by_side_png(
    panels: Sequence[Tuple[str, torch.Tensor]],
    path: str,
    suptitle: str = "",
) -> None:
    """Save horizontal side-by-side comparison PNG into results/."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 4.0), dpi=150)
        if len(panels) == 1:
            axes = [axes]
        for ax, (title, img) in zip(axes, panels):
            arr = img.detach().clamp(0.0, 1.0).cpu().numpy()
            ax.imshow(arr)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        if suptitle:
            fig.suptitle(suptitle, fontsize=11)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return
    except ImportError:
        pass

    # Fallback: concatenate RGB panels horizontally with a 2-pixel white divider.
    cpu_panels = []
    h = panels[0][1].shape[0]
    divider = torch.ones((h, 2, 3), dtype=torch.float32)
    for idx, (_, img) in enumerate(panels):
        cpu_panels.append(img.detach().clamp(0.0, 1.0).cpu())
        if idx < len(panels) - 1:
            cpu_panels.append(divider)
    concat = (torch.cat(cpu_panels, dim=1) * 255.0).round().to(torch.uint8)

    try:
        from PIL import Image

        Image.fromarray(concat.numpy()).save(path)
    except ImportError:
        _write_png_stdlib(concat, path)


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> Dict[str, object]:
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    ckpt_args = ckpt.get("args", {})
    cfg_dict = ckpt.get("config", {})
    cfg = AdvectionDiffusionConfig(**cfg_dict) if cfg_dict else AdvectionDiffusionConfig()

    model = RTENeRFModel(
        spatial_freqs=6,
        temporal_freqs=4,
        hidden_dim=128,
        num_layers=5,
        density_shift=-2.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    num_views = ckpt_args.get("num_views", args.num_views)
    dataset = SparseAdvectionDiffusionDataset(
        num_views=num_views,
        num_times=ckpt_args.get("num_times", 8),
        image_res=args.image_res,
        config=cfg,
        device=device,
        allow_any_views=True,
    )

    eval_times = [float(t) for t in torch.linspace(cfg.t_min, cfg.t_max, args.num_eval_times).tolist()]
    novel_views = dataset.render_novel_views(
        num_novel_views=args.num_novel_views,
        timestamps=eval_times,
        image_res=args.image_res,
    )

    os.makedirs(args.results_dir, exist_ok=True)

    psnr_list: List[float] = []
    ssim_list: List[float] = []
    chunk = 8192

    for item in novel_views:
        ro = item["rays_o"]
        rd = item["rays_d"]
        rt = item["rays_t"]
        gt_rgb = item["gt_rgb"]
        h = int(item["height"])
        w = int(item["width"])

        pred_chunks = []
        for start in range(0, ro.shape[0], chunk):
            end = min(start + chunk, ro.shape[0])
            out = render_rays(
                field_fn=model,
                rays_o=ro[start:end],
                rays_d=rd[start:end],
                rays_t=rt[start:end],
                near=cfg.near,
                far=cfg.far,
                num_samples=args.n_samples,
                perturb=False,
            )
            pred_chunks.append(out["rgb"])

        pred_rgb = torch.cat(pred_chunks, dim=0).reshape(h, w, 3)
        psnr_val = compute_psnr(pred_rgb, gt_rgb)
        ssim_val = compute_ssim(pred_rgb, gt_rgb)
        psnr_list.append(psnr_val)
        ssim_list.append(ssim_val)

        err_vis = (torch.abs(pred_rgb - gt_rgb) * 3.0).clamp(0.0, 1.0)
        png_name = f"novel_v{item['view_idx']}_t{item['time']:.2f}.png"
        save_side_by_side_png(
            panels=[
                ("Analytical GT", gt_rgb),
                ("RTE-NeRF Pred", pred_rgb),
                ("|Pred - GT| x3", err_vis),
            ],
            path=os.path.join(args.results_dir, png_name),
            suptitle=f"Novel View {item['view_idx']} | t={item['time']:.2f} | PSNR={psnr_val:.2f} dB | SSIM={ssim_val:.4f}",
        )

    # Evaluate true 3D volumetric L2 density error against analytical ground truth
    vol_rmse_list: List[float] = []
    vol_rel_l2_list: List[float] = []
    slice_idx = args.grid_res // 2

    for t_val in eval_times:
        pts, gt_sigma = dataset.sample_3d_grid(args.grid_res, t_val)
        ts = torch.full((pts.shape[0], 1), t_val, dtype=torch.float32, device=device)

        pred_chunks = []
        for start in range(0, pts.shape[0], 32768):
            end = min(start + 32768, pts.shape[0])
            pred_chunks.append(model.density(pts[start:end], ts[start:end]))
        pred_sigma = torch.cat(pred_chunks, dim=0)

        diff = pred_sigma - gt_sigma
        rmse = float(torch.sqrt(torch.mean(diff * diff)).item())
        rel_l2 = float((torch.linalg.norm(diff) / torch.linalg.norm(gt_sigma).clamp_min(1e-8)).item())
        vol_rmse_list.append(rmse)
        vol_rel_l2_list.append(rel_l2)

        # Save mid-plane z=0 density slice side-by-side PNG
        g3_gt = gt_sigma.reshape(args.grid_res, args.grid_res, args.grid_res)[:, :, slice_idx]
        g3_pred = pred_sigma.reshape(args.grid_res, args.grid_res, args.grid_res)[:, :, slice_idx]
        vmax = float(g3_gt.max().clamp_min(1e-4).item())

        gt_slice_rgb = (g3_gt / vmax).clamp(0.0, 1.0).unsqueeze(-1).expand(-1, -1, 3)
        pred_slice_rgb = (g3_pred / vmax).clamp(0.0, 1.0).unsqueeze(-1).expand(-1, -1, 3)
        err_slice_rgb = (torch.abs(g3_pred - g3_gt) / vmax).clamp(0.0, 1.0).unsqueeze(-1).expand(-1, -1, 3)

        save_side_by_side_png(
            panels=[
                ("GT Density (z=0)", gt_slice_rgb),
                ("Pred Density (z=0)", pred_slice_rgb),
                ("Abs Density Error", err_slice_rgb),
            ],
            path=os.path.join(args.results_dir, f"density_slice_t{t_val:.2f}.png"),
            suptitle=f"3D Density Slice (z=0) | t={t_val:.2f} | L2 RMSE={rmse:.4f} | Rel L2={rel_l2:.4f}",
        )

    summary = {
        "checkpoint": args.checkpoint,
        "num_views": num_views,
        "mean_psnr_db": sum(psnr_list) / len(psnr_list),
        "mean_ssim": sum(ssim_list) / len(ssim_list),
        "mean_volumetric_l2_rmse": sum(vol_rmse_list) / len(vol_rmse_list),
        "mean_volumetric_rel_l2": sum(vol_rel_l2_list) / len(vol_rel_l2_list),
        "per_time_vol_l2_rmse": dict(zip([f"{t:.2f}" for t in eval_times], vol_rmse_list)),
        "per_time_vol_rel_l2": dict(zip([f"{t:.2f}" for t in eval_times], vol_rel_l2_list)),
    }

    metrics_path = os.path.join(args.results_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[Eval] Novel-View PSNR={summary['mean_psnr_db']:.2f} dB | "
        f"SSIM={summary['mean_ssim']:.4f} | "
        f"3D Density L2 RMSE={summary['mean_volumetric_l2_rmse']:.5f} | "
        f"Rel L2={summary['mean_volumetric_rel_l2']:.4f}"
    )
    print(f"[Eval] Saved side-by-side PNGs and metrics to {args.results_dir}/")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RTE-NeRF on novel views and 3D density.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/rte_nerf_views5.pt", help="Model checkpoint.")
    parser.add_argument("--num_views", type=int, default=5, help="Fallback sparse view count if absent in ckpt.")
    parser.add_argument("--num_novel_views", type=int, default=4, help="Number of held-out novel camera views.")
    parser.add_argument("--num_eval_times", type=int, default=4, help="Number of evaluation timestamps in [0, 1].")
    parser.add_argument("--image_res", type=int, default=64, help="Novel-view render resolution.")
    parser.add_argument("--grid_res", type=int, default=48, help="3D voxel grid resolution per axis.")
    parser.add_argument("--n_samples", type=int, default=64, help="Ray samples N_s for rendering.")
    parser.add_argument("--results_dir", type=str, default="results", help="Output directory for PNGs and metrics.")
    parser.add_argument("--device", type=str, default="auto", help="'cuda', 'cpu', or 'auto'.")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
