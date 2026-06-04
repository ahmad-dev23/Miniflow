"""
Loss functions for diffusion model training.

Three parameterizations are provided (epsilon, v-prediction, x0), plus
the min-SNR-γ weighting strategy that significantly improves convergence
by rebalancing the training signal across timesteps.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def epsilon_loss(pred: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """
    Standard DDPM epsilon-prediction MSE loss (Ho et al. 2020).

    The model predicts the noise ε that was added to x_0 to produce x_t.
    Unweighted MSE treats all timesteps equally, which biases training toward
    high-noise timesteps because they contribute more variance. Use
    snr_weighted_loss() to correct this.

    Args:
        pred:  ε_θ(x_t, t) — predicted noise, shape (B, C, H, W)
        noise: ε — true noise, same shape
    Returns:
        scalar mean MSE loss
    """
    return F.mse_loss(pred.float(), noise.float())


def v_prediction_loss(
    pred: torch.Tensor,
    latents: torch.Tensor,
    noise: torch.Tensor,
    timesteps: torch.Tensor,
    alphas_cumprod: torch.Tensor,
) -> torch.Tensor:
    """
    V-prediction loss (Salimans & Ho, Progressive Distillation 2022).
    Used by SD2.x, SDXL, SD3, and FLUX.

    V-prediction is numerically stable at all noise levels:
    ─ At high noise (low SNR):  v ≈ ε, same as epsilon-prediction
    ─ At low noise (high SNR):  v ≈ −x_0, essentially predicting the clean image
    ─ In between: a smooth interpolation with constant expected magnitude

    The instability of epsilon-prediction at low SNR arises because
    ε ≈ x_t at high noise, making the prediction trivially easy (and the
    gradient near-zero for the informative part of the signal).
    V-prediction avoids this by always having a non-trivial target.

    MATH:
        v_t = √ᾱ_t · ε − √(1−ᾱ_t) · x_0
        L_v = E [ ||v_t − v_θ(x_t, t)||² ]

    Args:
        pred:           v_θ(x_t, t), shape (B, C, H, W)
        latents:        x_0 (clean latents), same shape
        noise:          ε, same shape
        timesteps:      integer indices into alphas_cumprod, shape (B,)
        alphas_cumprod: ᾱ values, shape (T,)
    Returns:
        scalar MSE loss
    """
    a_bar = alphas_cumprod[timesteps].view(-1, 1, 1, 1).to(latents.device)
    # v_t = √ᾱ · ε − √(1−ᾱ) · x_0
    v_target = a_bar.sqrt() * noise - (1.0 - a_bar).sqrt() * latents
    return F.mse_loss(pred.float(), v_target.float())


def snr_weighted_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    timesteps: torch.Tensor,
    noise_scheduler,
    gamma: float = 5.0,
) -> torch.Tensor:
    """
    Min-SNR-γ weighted MSE loss (Hang et al. 2023).

    WHY THIS MATTERS:
    In standard DDPM training, the loss at each timestep is equally weighted.
    But the signal-to-noise ratio (SNR = ᾱ/(1−ᾱ)) varies dramatically:
    ─ Low t (low noise): SNR >> 1, the model sees mostly signal → easy
    ─ High t (high noise): SNR << 1, the model sees mostly noise → hard

    The model spends most of its capacity on easy timesteps and underfits
    hard ones. Min-SNR-γ fixes this by downweighting easy timesteps:

        weight_t = min(SNR_t, γ) / SNR_t

    When SNR > γ: weight < 1  (downweight easy timesteps)
    When SNR < γ: weight = 1  (full weight on hard timesteps)
    When SNR ≈ γ: weight ≈ 1  (γ is the transition point)

    γ=5 is the recommended default from the paper. Higher γ → more
    uniform weighting; γ→∞ → standard unweighted loss.

    Empirically, min-SNR weighting improves FID by 10–20% at equal
    training steps, with zero computational overhead.

    Args:
        pred:            model prediction, shape (B, C, H, W)
        target:          ground truth target (noise or v), same shape
        timesteps:       integer timestep indices, shape (B,)
        noise_scheduler: diffusers scheduler with alphas_cumprod attribute
        gamma:           SNR clamp value (default 5.0)
    Returns:
        scalar weighted MSE loss
    """
    a_bar  = noise_scheduler.alphas_cumprod.to(pred.device)[timesteps]
    snr    = a_bar / (1.0 - a_bar + 1e-8)                  # signal-to-noise ratio
    weight = (torch.clamp(snr, max=gamma) / snr)            # min(SNR, γ) / SNR
    weight = weight.view(-1, *([1] * (pred.ndim - 1)))       # broadcast to (B, 1, 1, 1)

    # Compute per-element MSE, then apply per-sample weight
    per_sample_mse = F.mse_loss(pred.float(), target.float(), reduction="none")
    per_sample_mse = per_sample_mse.mean(dim=list(range(1, pred.ndim)))  # mean over C, H, W
    return (weight.squeeze() * per_sample_mse).mean()


def get_loss_fn(loss_type: str = "epsilon"):
    """
    Return the appropriate loss function by name.
    Used by trainers to select loss at config time.
    """
    mapping = {
        "epsilon":   epsilon_loss,
        "v_pred":    v_prediction_loss,
        "snr":       snr_weighted_loss,
    }
    if loss_type not in mapping:
        raise ValueError(f"Unknown loss_type '{loss_type}'. Choose from: {list(mapping)}")
    return mapping[loss_type]
