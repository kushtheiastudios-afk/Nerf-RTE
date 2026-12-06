"""End-to-end training script for RTE-NeRF with cosine LR decay and physics warm-up."""

from __future__ import annotations

import argparse
import os
import time
from typing import Dict, List

import torch

from dataset import AdvectionDiffusionConfig, SparseAdvectionDiffusionDataset
from model import RTENeRFModel
from physics import AdvectionDiffusionLoss
from renderer import photometric_l2_loss, render_rays


def compute_physics_weight(step: int, max_steps: int, lambda_max: float) -> float:
    """Linearly warm up physics weight lambda over the first 20% of iterations."""
    warmup_steps = max(1, int(0.2 * max_steps))
    progress = min(1.0, float(step) / float(warmup_steps))
    return lambda_max * progress


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RTE-NeRF on 4-puff advection-diffusion.")
    parser.add_argument("--num_views", type=int, default=5, choices=[3, 5, 10], help="Sparse camera views.")
    parser.add_argument("--num_times", type=int, default=8, help="Number of training timestamps in [0, 1].")
    parser.add_argument("--image_res", type=int, default=64, help="Training view resolution (H=W).")
    parser.add_argument("--max_steps", type=int, default=2000, help="Total training iterations.")
    parser.add_argument("--batch_size", type=int, default=1024, help="Rays sampled per iteration.")
    parser.add_argument("--n_samples", type=int, default=64, help="Stratified ray samples N_s.")
    parser.add_argument("--n_collocation", type=int, default=4096, help="PDE collocation points N_c.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial Adam learning rate.")
    parser.add_argument("--eta_min", type=float, default=1e-5, help="Minimum cosine-decayed learning rate.")
    parser.add_argument("--lambda_max", type=float, default=1e-2, help="Target physics residual weight.")
    parser.add_argument("--log_every", type=int, default=10, help="Logging frequency in steps.")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Checkpoint output directory.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", type=str, default="auto", help="'cuda', 'cpu', or 'auto'.")
    return parser.parse_args()


def train(args: argparse.Namespace) -> Dict[str, object]:
    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    cfg = AdvectionDiffusionConfig()
    dataset = SparseAdvectionDiffusionDataset(
        num_views=args.num_views,
        num_times=args.num_times,
        image_res=args.image_res,
        config=cfg,
        device=device,
    )

    model = RTENeRFModel(
        spatial_freqs=6,
        temporal_freqs=4,
        hidden_dim=128,
        num_layers=5,
        density_shift=-2.0,
    ).to(device)

    physics_loss_fn = AdvectionDiffusionLoss(
        velocity=cfg.velocity,
        diffusivity=cfg.diffusivity,
        num_collocation=args.n_collocation,
        domain_min=cfg.domain_min,
        domain_max=cfg.domain_max,
        t_min=cfg.t_min,
        t_max=cfg.t_max,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.max_steps, eta_min=args.eta_min
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"[RTE-NeRF] Device={device} | Views={args.num_views} | Rays={len(dataset)} | "
        f"Params={model.count_parameters():,} ({model.param_size_mb():.3f} MB)"
    )

    history: List[Dict[str, float]] = []
    start_time = time.time()

    model.train()
    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)

        rays_o, rays_d, rays_t, target_rgb = dataset.sample_rays(args.batch_size)
        render_out = render_rays(
            field_fn=model,
            rays_o=rays_o,
            rays_d=rays_d,
            rays_t=rays_t,
            near=cfg.near,
            far=cfg.far,
            num_samples=args.n_samples,
            perturb=True,
        )
        loss_photo = photometric_l2_loss(render_out["rgb"], target_rgb)

        lam = compute_physics_weight(step, args.max_steps, args.lambda_max)
        loss_pde, pde_stats = physics_loss_fn(model)

        total_loss = loss_photo + lam * loss_pde
        total_loss.backward()
        optimizer.step()
        scheduler.step()

        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            if device.type == "cuda"
            else 0.0
        )

        record = {
            "step": float(step),
            "loss_total": float(total_loss.item()),
            "loss_photo": float(loss_photo.item()),
            "loss_pde": float(loss_pde.item()),
            "lambda": float(lam),
            "lr": float(scheduler.get_last_lr()[0]),
            "peak_vram_mb": float(peak_vram_mb),
            "pde_rms": pde_stats["pde_rms"],
        }
        history.append(record)

        if step == 1 or step % args.log_every == 0 or step == args.max_steps:
            elapsed = time.time() - start_time
            print(
                f"Step {step:4d}/{args.max_steps} | "
                f"Total={record['loss_total']:.6f} | "
                f"Photo={record['loss_photo']:.6f} | "
                f"PDE={record['loss_pde']:.6f} | "
                f"lam={lam:.5f} | "
                f"lr={record['lr']:.2e} | "
                f"PeakVRAM={peak_vram_mb:.1f} MB | "
                f"t={elapsed:.1f}s"
            )

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, f"rte_nerf_views{args.num_views}.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "args": vars(args),
            "config": cfg.__dict__,
            "history": history,
            "peak_vram_mb": history[-1]["peak_vram_mb"] if history else 0.0,
        },
        ckpt_path,
    )
    print(f"[RTE-NeRF] Saved checkpoint to {ckpt_path}")
    return {"checkpoint": ckpt_path, "history": history}


if __name__ == "__main__":
    train(parse_args())
