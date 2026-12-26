"""
diffusion_lid.py — Estimator 2: Exact-jacrev Diffusion-Score FLIPD (Kamkari et al.
2024 NeurIPS) + Stanczuk Normal-Bundle SVD (Stanczuk et al. 2024 ICML) using an
EDM-style preconditioned denoising score network on GPU, plus Mandatory Calibration
Check #2 on synthetic smooth manifolds of known integer dimensions d in {3,6,10,15}.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jacrev, vmap


class SinusoidalSigmaEmbed(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, log_sigma: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            torch.linspace(0.0, math.log(100.0), half, device=log_sigma.device, dtype=log_sigma.dtype)
        )
        args = log_sigma[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, hidden: int, emb_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.emb = nn.Linear(emb_dim, hidden * 2)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        scale, shift = self.emb(e).chunk(2, dim=-1)
        h = self.norm1(x)
        h = h * (1.0 + scale) + shift
        h = F.silu(h)
        h = self.fc1(h)
        h = F.silu(self.norm2(h))
        h = self.fc2(h)
        return x + h


class EDMDenoiser(nn.Module):
    """
    EDM-preconditioned denoiser D_theta(x, sigma) -> E[x_0 | x_sigma = x]
    (Karras et al. 2022). Smooth SiLU activations ensure C^infinity exact Jacobians
    with torch.func.jacrev!
    """
    def __init__(self, dim: int, hidden: int = 256, n_blocks: int = 4, sigma_data: float = 1.0):
        super().__init__()
        self.dim = dim
        self.sigma_data = sigma_data
        emb_dim = 64
        self.sigma_emb = SinusoidalSigmaEmbed(emb_dim)
        self.emb_mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.in_proj = nn.Linear(dim, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden, emb_dim) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        # x: [B, D], sigma: [B] or scalar
        if sigma.ndim == 0:
            sigma = sigma.expand(x.shape[0])
        sd2 = self.sigma_data ** 2
        s2 = sigma ** 2
        c_skip = sd2 / (s2 + sd2)
        c_out = sigma * self.sigma_data / torch.sqrt(s2 + sd2)
        c_in = 1.0 / torch.sqrt(s2 + sd2)
        c_noise = 0.25 * torch.log(torch.clamp(sigma, min=1e-6))

        e = self.emb_mlp(self.sigma_emb(c_noise))
        h = self.in_proj(c_in[:, None] * x)
        for blk in self.blocks:
            h = blk(h, e)
        f_out = self.out_proj(F.silu(self.out_norm(h)))
        return c_skip[:, None] * x + c_out[:, None] * f_out


def train_edm_denoiser(
    X: np.ndarray,
    epochs: int = 80,
    batch_size: int = 512,
    lr: float = 1e-3,
    hidden: int = 256,
    n_blocks: int = 4,
    sigma_min: float = 0.015,
    sigma_max: float = 5.0,
    device: str = "cuda",
    seed: int = 42,
) -> Tuple[EDMDenoiser, Dict[str, float]]:
    """Train EDM denoiser with log-normal / log-uniform sigma sampling."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    X_t = torch.from_numpy(X.astype(np.float32)).to(dev)
    N, D = X_t.shape
    sigma_data = float(torch.std(X_t).item())
    model = EDMDenoiser(dim=D, hidden=hidden, n_blocks=n_blocks, sigma_data=max(sigma_data, 0.1)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    log_smin = math.log(sigma_min)
    log_smax = math.log(sigma_max)
    losses = []

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=dev)
        ep_loss = 0.0
        n_batches = 0
        for i0 in range(0, N, batch_size):
            idx = perm[i0:i0 + batch_size]
            x0 = X_t[idx]
            B = x0.shape[0]
            # Log-uniform sigma over [sigma_min, sigma_max] for crisp small-sigma LID accuracy
            u = torch.rand(B, device=dev)
            sigma = torch.exp(log_smin + u * (log_smax - log_smin))
            noise = torch.randn_like(x0) * sigma[:, None]
            x_noisy = x0 + noise
            x_pred = model(x_noisy, sigma)

            # EDM loss weight: (sigma^2 + sigma_data^2) / (sigma * sigma_data)^2
            # Equivalent to unweighted epsilon-prediction MSE (uniform across scales!)
            weight = 1.0 / (sigma ** 2)
            loss = torch.mean(weight[:, None] * (x_pred - x0) ** 2)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()
        losses.append(ep_loss / max(n_batches, 1))

    model.eval()
    return model, {"final_loss": float(losses[-1]), "init_loss": float(losses[0]), "sigma_data": sigma_data}


def compute_exact_flipd_and_stanczuk_svd(
    model: EDMDenoiser,
    X: np.ndarray,
    sigma_eval: float = 0.08,
    k_probe: int = 128,
    batch_size: int = 256,
    device: str = "cuda",
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Compute BOTH:
      1. Exact-jacrev FLIPD (Kamkari et al. 2024 NeurIPS) with ZERO Hutchinson variance:
         LID_FLIPD(x; sigma) = tr(d D_theta(x, sigma) / dx) + ||D_theta(x, sigma) - x||^2 / sigma^2
      2. Stanczuk Normal-Bundle SVD (Stanczuk et al. 2024 ICML):
         Stack K_probe small-noise score vectors around x and extract effective normal rank
         from the singular value spectrum of S(x) = [sigma * s_theta(x + eps_m, sigma)].
    """
    torch.manual_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model.eval()
    N, D = X.shape
    sig_t = torch.tensor(sigma_eval, device=dev, dtype=torch.float32)

    def denoise_single(x_single: torch.Tensor) -> torch.Tensor:
        return model(x_single[None, :], sig_t[None])[0]

    jac_fn = vmap(jacrev(denoise_single))

    flipd_vals = np.zeros(N, dtype=np.float32)
    trace_vals = np.zeros(N, dtype=np.float32)
    svd_gap_vals = np.zeros(N, dtype=np.float32)
    svd_soft_vals = np.zeros(N, dtype=np.float32)
    sv_spectra = np.zeros((N, D), dtype=np.float32)

    X_t = torch.from_numpy(X.astype(np.float32)).to(dev)

    with torch.no_grad():
        for i0 in range(0, N, batch_size):
            i1 = min(i0 + batch_size, N)
            xb = X_t[i0:i1]  # [B, D]
            B = xb.shape[0]

            # 1. Exact Jacobian trace via torch.func.vmap(jacrev)
            J = jac_fn(xb)  # [B, D, D]
            tr_J = torch.diagonal(J, dim1=-2, dim2=-1).sum(dim=-1)  # [B]
            pred = model(xb, sig_t.expand(B))
            score_norm_term = torch.sum((pred - xb) ** 2, dim=-1) / (sigma_eval ** 2)
            flipd = tr_J + score_norm_term
            flipd_vals[i0:i1] = flipd.cpu().numpy()
            trace_vals[i0:i1] = tr_J.cpu().numpy()

            # 2. Stanczuk Normal-Bundle SVD
            # Perturb x_b by K_probe isotropic Gaussian vectors of std sigma_eval
            eps = torch.randn((B, k_probe, D), device=dev) * sigma_eval
            x_pert = xb[:, None, :] + eps  # [B, K, D]
            x_flat = x_pert.reshape(B * k_probe, D)
            d_flat = model(x_flat, sig_t.expand(B * k_probe))
            # Scaled score: sigma * s(x_pert, sigma) = (D(x_pert) - x_pert) / sigma
            s_scaled = (d_flat - x_flat).reshape(B, k_probe, D) / sigma_eval  # [B, K, D]
            # Center across probes to focus on normal-space spread
            s_scaled = s_scaled - s_scaled.mean(dim=1, keepdim=True)
            # Singular values of S / sqrt(K) -> normal directions have sv ~ 1.0, tangent ~ 0.0
            svals = torch.linalg.svdvals(s_scaled) / math.sqrt(k_probe)  # [B, D]
            sv_np = svals.cpu().numpy()
            sv_spectra[i0:i1] = sv_np

            # Soft normal rank: sum(sv^2) / 1.0 capped at D -> LID_soft = D - sum(min(sv^2, 1))
            # (exact for orthogonal projection P_perp where normal sv=1, tangent sv=0!)
            norm_rank_soft = np.sum(np.minimum(sv_np ** 2, 1.0), axis=1)
            svd_soft_vals[i0:i1] = (D - norm_rank_soft).astype(np.float32)

            # Thresholded / max-log-gap normal rank (Stanczuk 2024)
            # Normal singular values sit near ~1.0; tangent singular values drop sharply below 0.5
            norm_rank_thresh = np.sum(sv_np > 0.5, axis=1)
            svd_gap_vals[i0:i1] = (D - norm_rank_thresh).astype(np.float32)

    return {
        "flipd": flipd_vals,
        "trace_D": trace_vals,
        "stanczuk_svd_thresh": svd_gap_vals,
        "stanczuk_svd_soft": svd_soft_vals,
        "sv_spectra_mean": np.mean(sv_spectra, axis=0).astype(np.float32),
    }


def calibrate_diffusion_lid_synthetic(
    dims_true: List[int] = [3, 6, 10, 15],
    ambient_D: int = 36,
    n_samples: int = 6000,
    sigma_eval: float = 0.08,
    device: str = "cuda",
    seed: int = 42,
) -> Dict[str, Dict]:
    """
    Mandatory Calibration Check #2:
    Verify exact-jacrev FLIPD and Stanczuk Normal-Bundle SVD on nonlinearly embedded
    smooth manifolds of exact known integer dimensions d in {3, 6, 10, 15} in R^36.
    """
    results = {}
    for d in dims_true:
        rng = np.random.default_rng(seed + d * 101)
        u = rng.normal(0.0, 1.0, size=(n_samples, d))
        A = rng.normal(0.0, 1.0, size=(ambient_D, ambient_D))
        Q, _ = np.linalg.qr(A)
        Q_tan = Q[:, :d]
        Q_norm = Q[:, d:]
        # Smooth nonlinear C^infinity curvature in normal bundle (exact intrinsic dim = d)
        W = rng.normal(0.0, 0.25 / math.sqrt(d), size=(d, ambient_D - d))
        X = u @ Q_tan.T + (0.4 * np.sin(0.6 * (u @ W))) @ Q_norm.T
        X = X.astype(np.float32)

        model, tr_info = train_edm_denoiser(
            X, epochs=70, batch_size=512, hidden=256, n_blocks=4,
            sigma_min=0.015, sigma_max=5.0, device=device, seed=seed + d,
        )
        out = compute_exact_flipd_and_stanczuk_svd(
            model, X[:1500], sigma_eval=sigma_eval, k_probe=128, device=device, seed=seed + d,
        )
        results[f"d_{d}"] = {
            "true_dim": d,
            "ambient_D": ambient_D,
            "flipd_mean": float(np.mean(out["flipd"])),
            "flipd_std": float(np.std(out["flipd"])),
            "flipd_abs_err": float(abs(np.mean(out["flipd"]) - d)),
            "trace_mean": float(np.mean(out["trace_D"])),
            "stanczuk_thresh_mean": float(np.mean(out["stanczuk_svd_thresh"])),
            "stanczuk_soft_mean": float(np.mean(out["stanczuk_svd_soft"])),
            "stanczuk_soft_abs_err": float(abs(np.mean(out["stanczuk_svd_soft"]) - d)),
            "final_loss": tr_info["final_loss"],
        }
        print(
            f"[CALIB-DIFFUSION] true d={d:2d} | FLIPD={results[f'd_{d}']['flipd_mean']:.2f}+/-{results[f'd_{d}']['flipd_std']:.2f} "
            f"| Stanczuk(thresh)={results[f'd_{d}']['stanczuk_thresh_mean']:.2f} "
            f"| Stanczuk(soft)={results[f'd_{d}']['stanczuk_soft_mean']:.2f}"
        )
    return results
