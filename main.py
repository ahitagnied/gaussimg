# SPDX-FileCopyrightText: Copyright 2023-2026 the Regents of the University of California,
# Nerfstudio Team and contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import tyro
from PIL import Image
from torch import Tensor, optim

from gsplat import rasterization, rasterization_2dgs


class SimpleTrainer:
    """Fixed-budget 2DGS reallocation experiment.

    Same renderer, optimizer, and atom budget for both spawn modes.
    Only the reallocation rule changes: 'gradient' vs 'spectral'.
    """

    def __init__(
        self,
        gt_image: Tensor,
        num_points: int = 128,
        model_type: str = "2dgs",
        patch_size: int = 16,
        spectral_loss_weight: float = 0.0,
        spectral_alpha: float = 2.0,
    ):
        self.device = torch.device("cuda:0")
        self.gt_image = gt_image.to(device=self.device)
        self.num_points = num_points
        self.model_type = model_type
        self.patch_size = patch_size
        self.spectral_loss_weight = spectral_loss_weight
        self.spectral_alpha = spectral_alpha

        fov_x = math.pi / 2.0
        self.H, self.W = gt_image.shape[0], gt_image.shape[1]
        self.focal = 0.5 * float(self.W) / math.tan(0.5 * fov_x)

        self.K = torch.tensor(
            [[self.focal, 0, self.W / 2], [0, self.focal, self.H / 2], [0, 0, 1]],
            device=self.device,
        )
        self.viewmat = torch.tensor(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 8], [0, 0, 0, 1]],
            dtype=torch.float32,
            device=self.device,
        )
        self.background = torch.zeros(3, device=self.device)
        self.optimizer: Optional[optim.Adam] = None
        self._init_gaussians()

    def _init_gaussians(self):
        bd = 2
        self.means = bd * (torch.rand(self.num_points, 3, device=self.device) - 0.5)
        self.scales = torch.rand(self.num_points, 3, device=self.device)

        u = torch.rand(self.num_points, 1, device=self.device)
        v = torch.rand(self.num_points, 1, device=self.device)
        w = torch.rand(self.num_points, 1, device=self.device)
        self.quats = torch.cat([
            torch.sqrt(1.0 - u) * torch.sin(2.0 * math.pi * v),
            torch.sqrt(1.0 - u) * torch.cos(2.0 * math.pi * v),
            torch.sqrt(u) * torch.sin(2.0 * math.pi * w),
            torch.sqrt(u) * torch.cos(2.0 * math.pi * w),
        ], dim=-1)
        self.rgbs = torch.rand(self.num_points, 3, device=self.device)
        self.opacities = torch.ones(self.num_points, device=self.device)

        for p in (self.means, self.scales, self.quats, self.rgbs, self.opacities):
            p.requires_grad_(True)

    def _build_optimizer(self, lr: float):
        self.optimizer = optim.Adam(
            [self.rgbs, self.means, self.scales, self.opacities, self.quats], lr=lr
        )

    def render(self) -> Tensor:
        quats_n = self.quats / self.quats.norm(dim=-1, keepdim=True)
        if self.model_type == "2dgs":
            # gsplat 1.5.3 packed=False requires colors [C, N, D]; broadcast is
            # commented out internally, so we add the camera dim explicitly.
            renders, *_ = rasterization_2dgs(
                self.means, quats_n, self.scales,
                torch.sigmoid(self.opacities),
                torch.sigmoid(self.rgbs)[None],  # [1, N, 3]
                self.viewmat[None], self.K[None],
                self.W, self.H,
                packed=False,
                backgrounds=self.background[None],
            )
        else:
            renders, *_ = rasterization(
                self.means, quats_n, self.scales,
                torch.sigmoid(self.opacities),
                torch.sigmoid(self.rgbs),
                self.viewmat[None], self.K[None],
                self.W, self.H,
                packed=False,
            )
        return renders[0]  # [H, W, 3]

    def compute_loss(self, out_img: Tensor) -> Tensor:
        mse = F.mse_loss(out_img, self.gt_image)
        if self.spectral_loss_weight <= 0.0:
            return mse

        def _log_fft_mag(img):
            lum = img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114
            return torch.log(torch.abs(torch.fft.fft2(lum)) + 1e-6)

        return mse + self.spectral_loss_weight * F.mse_loss(
            _log_fft_mag(out_img), _log_fft_mag(self.gt_image)
        )

    def compute_residual(self, out_img: Tensor) -> Tensor:
        return (self.gt_image - out_img).detach()

    def _collect_grad_norms(self) -> Tensor:
        parts = [p.grad.detach().norm(dim=-1)
                 for p in (self.means, self.scales, self.rgbs)
                 if p.grad is not None]
        if not parts:
            return torch.zeros(self.num_points, device=self.device)
        return torch.stack(parts).mean(dim=0)

    def score_gaussians(self) -> Tensor:
        """importance = sigmoid(opacity) * grad_norm; lowest gets recycled."""
        return torch.sigmoid(self.opacities.detach()) * self._collect_grad_norms()

    def select_recycle_indices(self, scores: Tensor, n: int) -> Tensor:
        return torch.argsort(scores)[:n]

    def _patch_centers(self, pi: Tensor, pj: Tensor, stride: int, P: int) -> Tensor:
        py = (pi * stride + P // 2).clamp(0, self.H - 1)
        px = (pj * stride + P // 2).clamp(0, self.W - 1)
        return torch.stack([py, px], dim=-1)

    def _unfold_lum(self, residual: Tensor, P: int, stride: int) -> tuple:
        """Signed luminance residual → overlapping patches [ph, pw, P, P]."""
        lum = (residual[..., 0] * 0.299
               + residual[..., 1] * 0.587
               + residual[..., 2] * 0.114)  # signed, no .abs()
        patches = lum.unfold(0, P, stride).unfold(1, P, stride)
        return patches, patches.shape[0], patches.shape[1]

    def _topk_patches(self, scores: Tensor, ph: int, pw: int, n: int) -> tuple:
        k = min(n, ph * pw)
        _, top_flat = torch.topk(scores.flatten(), k=k)
        pi, pj = top_flat // pw, top_flat % pw
        # Pad if image is too small to yield n patches
        if k < n:
            pi = torch.cat([pi, pi[-1:].expand(n - k)])
            pj = torch.cat([pj, pj[-1:].expand(n - k)])
        return pi, pj

    def select_spawn_locations_gradient(self, residual: Tensor, n: int) -> Tensor:
        """Patch-level baseline: top-n patches by mean absolute residual.

        Same granularity as spectral so the comparison is apples-to-apples.
        """
        P, stride = self.patch_size, self.patch_size // 2
        patches, ph, pw = self._unfold_lum(residual, P, stride)
        scores = patches.abs().reshape(ph, pw, -1).mean(dim=-1)
        pi, pj = self._topk_patches(scores, ph, pw, n)
        return self._patch_centers(pi, pj, stride, P)

    def select_spawn_locations_spectral(self, residual: Tensor, n: int) -> Tensor:
        """Concentration-based spectral scoring.

        score = total_energy * (peak / total_energy) ** alpha

        Selects patches where energy is *focused* (lines, texture, oriented
        structure) rather than diffuse (noise, smooth edges). Summing all FFT
        energy instead — as the naive version does — destroys this distinction.
        """
        P, stride = self.patch_size, self.patch_size // 2
        patches, ph, pw = self._unfold_lum(residual, P, stride)

        window = torch.hann_window(P, device=self.device)
        windowed = patches * window.outer(window)

        fft_shifted = torch.fft.fftshift(
            torch.abs(torch.fft.fft2(windowed)), dim=(-2, -1)
        )

        # Suppress DC so near-zero regions don't dominate
        cy, cx, r = P // 2, P // 2, max(1, P // 8)
        fft_shifted[..., cy - r:cy + r, cx - r:cx + r] = 0.0

        flat = fft_shifted.reshape(ph, pw, -1)
        total = flat.sum(dim=-1) + 1e-8
        peak  = flat.max(dim=-1).values
        # Concentration: high when energy is in one place, low when spread out
        scores = total * (peak / total) ** self.spectral_alpha

        pi, pj = self._topk_patches(scores, ph, pw, n)
        return self._patch_centers(pi, pj, stride, P)

    def _pixel_to_world(self, py: Tensor, px: Tensor) -> Tensor:
        """Unproject to world at z_cam=8 (z_world=0 plane)."""
        z_cam = 8.0
        x_w = (px.float() - self.W / 2.0) / self.focal * z_cam
        y_w = (py.float() - self.H / 2.0) / self.focal * z_cam
        return torch.stack([x_w, y_w, torch.zeros_like(x_w)], dim=-1)

    def respawn_gaussians(self, indices: Tensor, px_coords: Tensor):
        py, px = px_coords[:, 0], px_coords[:, 1]
        n = len(indices)

        gt_rgb = self.gt_image[py.clamp(0, self.H - 1), px.clamp(0, self.W - 1)]
        gt_rgb = gt_rgb.clamp(0.01, 0.99)
        rgb_init = torch.log(gt_rgb / (1.0 - gt_rgb))  # inverse sigmoid

        spawn_scale = (self.patch_size / self.W) * 8.0
        quat_init = torch.zeros(n, 4, device=self.device)
        quat_init[:, 0] = 1.0  # identity

        with torch.no_grad():
            self.means[indices] = self._pixel_to_world(py, px)
            self.scales[indices] = spawn_scale
            self.quats[indices] = quat_init
            self.rgbs[indices] = rgb_init
            self.opacities[indices] = 0.0  # sigmoid(0) = 0.5

        # Zero Adam momentum for recycled slots so stale gradients don't
        # corrupt the fresh Gaussians on their first update.
        for param in (self.means, self.scales, self.quats, self.rgbs, self.opacities):
            s = self.optimizer.state.get(param, {})
            if "exp_avg" in s:
                s["exp_avg"][indices] = 0.0
                s["exp_avg_sq"][indices] = 0.0

    def log_metrics(self, step: int, loss: Tensor, realloc_info: Optional[dict] = None):
        psnr = 10.0 * math.log10(1.0 / (loss.item() + 1e-10))
        msg = f"[{step+1}] loss={loss.item():.5f} PSNR={psnr:.2f}dB"
        if realloc_info:
            msg += (f" | recycled={realloc_info['n_recycled']}"
                    f" imp_recycled={realloc_info['imp_recycled']:.4f}"
                    f" imp_kept={realloc_info['imp_kept']:.4f}")
        print(msg)

    def train(
        self,
        iterations: int = 1000,
        lr: float = 0.01,
        save_imgs: bool = False,
        realloc_every: int = 100,
        realloc_frac: float = 0.1,
        spawn_mode: str = "spectral",
        warmup_steps: int = 200,
        out_dir: str = "results",
    ):
        self._build_optimizer(lr)
        os.makedirs(out_dir, exist_ok=True)
        frames = []
        times = [0.0, 0.0]

        for step in range(iterations):
            t0 = time.time()
            out_img = self.render()
            torch.cuda.synchronize()
            times[0] += time.time() - t0

            loss = self.compute_loss(out_img)
            self.optimizer.zero_grad()

            t0 = time.time()
            loss.backward()
            torch.cuda.synchronize()
            times[1] += time.time() - t0

            scores = self.score_gaussians()
            self.optimizer.step()

            realloc_info = None
            if spawn_mode != "none" and step >= warmup_steps and (step + 1) % realloc_every == 0:
                residual = self.compute_residual(out_img.detach())
                n_recycle = max(1, int(realloc_frac * self.num_points))
                idx = self.select_recycle_indices(scores, n_recycle)

                locs = (self.select_spawn_locations_gradient(residual, n_recycle)
                        if spawn_mode == "gradient"
                        else self.select_spawn_locations_spectral(residual, n_recycle))

                kept_mask = torch.ones(self.num_points, dtype=torch.bool, device=self.device)
                kept_mask.scatter_(0, idx, False)
                realloc_info = {
                    "n_recycled": n_recycle,
                    "imp_recycled": scores[idx].mean().item(),
                    "imp_kept": scores[kept_mask].mean().item(),
                }

                self.respawn_gaussians(idx, locs)

                if save_imgs:
                    self._save_realloc_debug(step, residual, locs, out_dir)

            self.log_metrics(step, loss, realloc_info)

            if save_imgs and step % 5 == 0:
                frames.append((out_img.detach().cpu().numpy() * 255).astype(np.uint8))

        if save_imgs and frames:
            gif_path = os.path.join(out_dir, "training.gif")
            pil_frames = [Image.fromarray(f) for f in frames]
            pil_frames[0].save(gif_path, save_all=True, append_images=pil_frames[1:],
                               optimize=False, duration=5, loop=0)
            print(f"Saved GIF → {gif_path}")

        print(f"Total(s): Rasterization={times[0]:.3f} Backward={times[1]:.3f}")
        print(f"Per step(s): Rasterization={times[0]/iterations:.5f} Backward={times[1]/iterations:.5f}")

    def _save_realloc_debug(self, step: int, residual: Tensor, locs: Tensor, out_dir: str):
        res_abs = residual.abs()
        # Clip to fixed scale (0.5 = large error) so brightness is comparable
        # across frames and you can actually see convergence over time.
        res_vis = (res_abs / 0.5).clamp(0, 1).cpu().numpy()
        Image.fromarray((res_vis * 255).astype(np.uint8)).save(
            os.path.join(out_dir, f"residual_{step:05d}.png")
        )

        overlay = (res_vis * 255).astype(np.uint8).copy()
        for coord in locs.cpu().numpy():
            py, px = int(coord[0]), int(coord[1])
            overlay[max(0, py-2):min(self.H, py+3), max(0, px-2):min(self.W, px+3)] = [255, 0, 0]
        Image.fromarray(overlay).save(os.path.join(out_dir, f"spawn_locs_{step:05d}.png"))


def image_path_to_tensor(image_path: Path) -> Tensor:
    img = Image.open(image_path).convert("RGB")
    return torch.from_numpy(np.array(img, dtype=np.float32) / 255.0)


def main(
    height: int = 256,
    width: int = 256,
    num_points: int = 128,
    save_imgs: bool = True,
    img_path: Optional[Path] = None,
    iterations: int = 1000,
    lr: float = 0.01,
    model_type: str = "2dgs",
    realloc_every: int = 100,
    realloc_frac: float = 0.1,
    spawn_mode: str = "spectral",
    warmup_steps: int = 200,
    patch_size: int = 16,
    spectral_loss_weight: float = 0.0,
    spectral_alpha: float = 2.0,
    seed: int = 42,
) -> None:
    """Fixed-budget 2DGS reallocation. --spawn-mode gradient|spectral|none."""
    torch.manual_seed(seed)

    if img_path:
        gt_image = image_path_to_tensor(img_path)
    else:
        gt_image = torch.ones((height, width, 3))
        gt_image[:height // 2, :width // 2] = torch.tensor([1.0, 0.0, 0.0])
        gt_image[height // 2:, width // 2:] = torch.tensor([0.0, 0.0, 1.0])

    trainer = SimpleTrainer(gt_image=gt_image, num_points=num_points,
                            model_type=model_type, patch_size=patch_size,
                            spectral_loss_weight=spectral_loss_weight,
                            spectral_alpha=spectral_alpha)
    from datetime import datetime
    run_dir = os.path.join(
        os.getcwd(), "results", spawn_mode,
        datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    trainer.train(iterations=iterations, lr=lr, save_imgs=save_imgs,
                  realloc_every=realloc_every, realloc_frac=realloc_frac,
                  spawn_mode=spawn_mode, warmup_steps=warmup_steps,
                  out_dir=run_dir)


if __name__ == "__main__":
    tyro.cli(main)
