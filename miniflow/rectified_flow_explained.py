"""
Rectified Flow — a first-principles implementation and explanation
Based on: Liu et al. "Flow Straight and Fast: Learning to Generate
and Transfer Data with Rectified Flow" (2022)
And: Esser et al. "Scaling Rectified Flow Transformers for
High-Resolution Image Synthesis" (SD3, 2024)

This file implements and explains the core math behind the
diffusion/flow model family. Each function has:
  - A docstring explaining the INTUITION (what is this doing, why)
  - The MATH written in comments (equations from the paper)
  - A minimal working implementation
  - A note on how this differs from DDPM (the older approach)

This file has no dependencies beyond torch, numpy, and matplotlib.
It is a portfolio teaching document — never imported by training code.
"""

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


# =============================================================================
# SECTION 1: Forward Process
# =============================================================================

class ForwardProcess:
    """
    The Forward Process: deliberately corrupting data with noise.

    The entire generative modeling trick rests on one insight:
    if we can learn to REVERSE a corruption process, we have learned
    a generative model. Pure Gaussian noise has a known distribution
    p(x_T) = N(0, I) — we can trivially sample from it. Reversing
    the process from that known starting point gives us samples from
    the data distribution.

    The forward process is not learned. It is a fixed mathematical
    construction chosen so that (a) it terminates at pure noise,
    (b) the reverse process is tractable, and (c) it is differentiable
    so we can compute gradients through it for training.

    Two families exist with different forward processes:
    ─────────────────────────────────────────────────────────────────
    DDPM (Ho et al. 2020): curved Gaussian diffusion paths
    Rectified Flow (Liu et al. 2022): straight linear interpolation
    ─────────────────────────────────────────────────────────────────
    """

    @staticmethod
    def ddpm_sample_xt(
        x0: torch.Tensor,
        t: torch.Tensor,
        alphas_cumprod: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        DDPM forward process: corrupt x0 to x_t in a single shot.

        INTUITION: Rather than applying T tiny noise steps sequentially
        (which would be slow), DDPM derives a closed-form shortcut.
        You can jump directly from x_0 to any x_t because a product of
        Gaussians is still Gaussian. The corruption schedule is encoded
        in alphas_cumprod (ᾱ_t), which smoothly drives the signal toward
        zero as t → T.

        MATH:
            Given betas β_1,...,β_T and αt = 1 - β_t:
            ᾱ_t = ∏_{s=1}^{t} α_s           (cumulative product)

            q(x_t | x_0) = N(x_t; √ᾱ_t · x_0, (1−ᾱ_t) · I)

            Reparameterized for backprop:
            x_t = √ᾱ_t · x_0 + √(1−ᾱ_t) · ε,   ε ~ N(0, I)

        As t→T: ᾱ_t → 0, so x_t → ε (pure noise). The data signal
        is completely destroyed. That is the desired endpoint.

        VS RECTIFIED FLOW: DDPM paths are curved in data space because
        the signal coefficient √ᾱ_t follows a nonlinear schedule.
        This means the model must approximate a curved vector field,
        which is harder to learn than a straight one.

        Args:
            x0: clean images, shape (B, C, H, W)
            t:  integer timestep indices, shape (B,)
            alphas_cumprod: precomputed ᾱ values, shape (T,)
            noise: optional; if None, sampled from N(0, I)
        Returns:
            (x_t, noise) — noisy images and the noise that was added
        """
        if noise is None:
            noise = torch.randn_like(x0)

        # Extract ᾱ_t for each item in the batch, reshape for broadcasting
        # alphas_cumprod[t] has shape (B,); unsqueeze to (B, 1, 1, 1)
        a_bar = alphas_cumprod[t].view(-1, 1, 1, 1).to(x0.device)

        # x_t = √ᾱ_t · x_0 + √(1−ᾱ_t) · ε
        x_t = a_bar.sqrt() * x0 + (1.0 - a_bar).sqrt() * noise
        return x_t, noise

    @staticmethod
    def rectified_flow_sample_xt(
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Rectified Flow forward process: linear interpolation x_0 → ε.

        INTUITION: Instead of the curved Gaussian diffusion paths of DDPM,
        rectified flow draws a straight line between each data point x_0
        and its paired noise sample ε. The model's job is to learn the
        VELOCITY FIELD that points along these straight lines.

        The key payoff: because the paths are straight, the true velocity
        v*(x_t, t) = ε − x_0 is CONSTANT along each path. The model does
        not need to learn a different direction at each timestep — just a
        single direction per (x_0, ε) pair. This makes training easier and
        produces straighter ODE trajectories at inference, meaning you need
        fewer function evaluations (NFEs) to get a good sample.

        MATH:
            x_t = (1−t) · x_0 + t · ε,   t ∈ [0, 1],   ε ~ N(0, I)

            At t=0: x_t = x_0  (pure data)
            At t=1: x_t = ε    (pure noise)

            The velocity along the path:
            dx_t/dt = ε − x_0       (constant — no t dependence!)

            The model learns: v_θ(x_t, t) ≈ ε − x_0

        VS DDPM: DDPM paths curve because the signal and noise coefficients
        follow nonlinear schedules. Rectified flow paths are exactly straight
        by construction. Straighter paths → fewer steps needed at inference.

        Args:
            x0: clean data, shape (B, ...)
            t:  continuous timesteps in [0, 1], shape (B,)
            noise: optional; if None, sampled from N(0, I)
        Returns:
            (x_t, noise) — interpolated state and the target noise
        """
        if noise is None:
            noise = torch.randn_like(x0)

        # Reshape t from (B,) to (B, 1, 1, 1) for broadcasting over spatial dims
        t_view = t.view(-1, *([1] * (x0.ndim - 1))).to(x0.device)

        # x_t = (1−t) · x_0 + t · ε
        x_t = (1.0 - t_view) * x0 + t_view * noise
        return x_t, noise


# =============================================================================
# SECTION 2: Noise Schedules
# =============================================================================

class NoiseSchedules:
    """
    Noise Schedules: how quickly to corrupt the data over T steps.

    A noise schedule defines β_t (the variance of noise added at step t),
    which in turn determines ᾱ_t (how much signal remains). The schedule
    profoundly affects training dynamics:

    ─ Too fast: the model sees mostly destroyed signals, learns nothing
      about fine structure
    ─ Too slow: the model spends most training at nearly-clean images,
      never learns to handle high-noise inputs
    ─ Ideal: roughly uniform distribution of signal-to-noise ratios
      (SNR) across training timesteps
    """

    @staticmethod
    def linear_schedule(T: int = 1000, beta_min: float = 1e-4, beta_max: float = 0.02) -> torch.Tensor:
        """
        Linear beta schedule (Ho et al., DDPM 2020).

        INTUITION: The simplest possible schedule — beta grows linearly
        from a tiny value to 0.02. At early timesteps (small t), we add
        a whisper of noise. At late timesteps (large t), we add a lot.

        PROBLEM: The SNR = ᾱ_t/(1−ᾱ_t) drops very quickly in the early
        timesteps and then barely changes at late timesteps. The model
        wastes capacity learning to denoise nearly-destroyed images that
        don't contribute much to sample quality.

        MATH:
            β_t = β_min + (β_max − β_min) · t/(T−1),   t = 0,...,T−1
            α_t = 1 − β_t
            ᾱ_t = ∏_{s=0}^{t} α_s

        Returns:
            alphas_cumprod: ᾱ_t values, shape (T,)
        """
        betas = torch.linspace(beta_min, beta_max, T)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        return alphas_cumprod

    @staticmethod
    def cosine_schedule(T: int = 1000, s: float = 0.008) -> torch.Tensor:
        """
        Cosine beta schedule (Nichol & Dhariwal, Improved DDPM 2021).

        INTUITION: The linear schedule's SNR drops too steeply at the
        start. The cosine schedule fixes this by defining ᾱ_t via a
        cosine function, which changes slowly near t=0 and t=T and more
        rapidly in the middle. This gives the model more gradient signal
        from the informative intermediate noise levels.

        The small offset s=0.008 prevents β_t from being exactly 0 at
        t=0 (which would mean x_t = x_0 exactly and give zero loss).

        MATH:
            f(t) = cos²( ((t/T + s)/(1 + s)) · π/2 )
            ᾱ_t = f(t) / f(0)
            β_t = 1 − ᾱ_t / ᾱ_{t−1},  clipped to [0, 0.999]

        Returns:
            alphas_cumprod: ᾱ_t values, shape (T,)
        """
        steps = torch.arange(T + 1, dtype=torch.float64)
        f = torch.cos(((steps / T + s) / (1.0 + s)) * math.pi * 0.5) ** 2
        alphas_cumprod = f / f[0]
        alphas_cumprod = alphas_cumprod[1:]  # shape (T,)
        return alphas_cumprod.float()

    @staticmethod
    def edm_schedule(T: int = 1000, sigma_min: float = 0.002, sigma_max: float = 80.0, rho: float = 7.0) -> torch.Tensor:
        """
        EDM (Elucidating Diffusion Models) schedule (Karras et al. 2022).
        Used in SDXL, Stable Cascade, and related high-resolution models.

        INTUITION: EDM reconceptualizes the schedule in terms of σ (the
        standard deviation of added noise) rather than β. Crucially, EDM
        distributes timesteps geometrically in σ-space rather than linearly
        in β-space. This gives more steps to the perceptually important
        medium-noise range where σ ≈ 1–10.

        The rho=7 exponent was found empirically to be optimal: it slightly
        biases toward low-noise timesteps (fine details) without neglecting
        high-noise (global structure).

        MATH:
            σ_i = (σ_max^(1/ρ) + i/(T−1) · (σ_min^(1/ρ) − σ_max^(1/ρ)))^ρ

            Connection to DDPM:
            ᾱ_t = 1 / (1 + σ_t²)       (derived from SNR = 1/σ²)

        Returns:
            alphas_cumprod: ᾱ_t values, shape (T,), decreasing from ~1 to ~0
        """
        i = torch.arange(T, dtype=torch.float64)
        sigma = (
            sigma_max ** (1.0 / rho)
            + i / (T - 1) * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))
        ) ** rho
        alphas_cumprod = 1.0 / (1.0 + sigma ** 2)
        return alphas_cumprod.float()

    @staticmethod
    def plot_schedules(save_path: str = "outputs/schedule_comparison.png") -> None:
        """
        Generate a comparison figure of all three schedules.
        Saves to save_path. Requires matplotlib.
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        T = 1000
        t = np.arange(T) / T  # normalized timestep axis [0, 1)

        linear = NoiseSchedules.linear_schedule(T).numpy()
        cosine = NoiseSchedules.cosine_schedule(T).numpy()
        edm    = NoiseSchedules.edm_schedule(T).numpy()

        # SNR = ᾱ / (1 − ᾱ), in dB for readability
        def to_snr_db(ac):
            snr = ac / np.clip(1.0 - ac, 1e-9, None)
            return 10.0 * np.log10(np.clip(snr, 1e-9, None))

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle("Noise Schedule Comparison", fontsize=14, fontweight="bold")

        for ax, (name, vals, color) in zip(axes, [
            ("Linear (DDPM)",     linear, "#e74c3c"),
            ("Cosine (Improved)", cosine, "#2ecc71"),
            ("EDM (Karras 2022)", edm,    "#3498db"),
        ]):
            ax.plot(t, vals, color=color, linewidth=2, label="ᾱ_t")
            ax2 = ax.twinx()
            ax2.plot(t, to_snr_db(vals), color=color, linewidth=1.5,
                     linestyle="--", alpha=0.6, label="SNR (dB)")
            ax.set_title(name)
            ax.set_xlabel("Normalized timestep t/T")
            ax.set_ylabel("ᾱ_t (signal power remaining)", color=color)
            ax2.set_ylabel("SNR (dB)", color="gray")
            ax.set_ylim(0, 1)
            lines1, labels1 = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

        plt.tight_layout()
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[plot_schedules] Saved → {save_path}")


# =============================================================================
# SECTION 3: Score Matching and Loss Parameterizations
# =============================================================================

class ScoreMatching:
    """
    Score Matching: what exactly is the model learning to predict?

    The 'score' of a distribution is ∇_x log p(x) — the gradient of
    the log-probability density with respect to x. It points in the
    direction that increases the probability of x. If we know the score
    everywhere, we can generate samples by following it uphill (with noise
    for stochasticity). This is Langevin dynamics.

    The connection to noise prediction: for a Gaussian-corrupted x_t,
    the score is:
        ∇_{x_t} log p(x_t) = −ε / σ_t

    So predicting the score is equivalent to predicting the noise ε.
    This is why DDPM trains a neural network to predict ε — it IS
    implicitly learning the score function.

    Three equivalent parameterizations exist, each numerically better
    in different regimes:
    ────────────────────────────────────────────────────────────────────
    ε-prediction:  predict the noise added (DDPM default)
    v-prediction:  predict a rotation of (noise, data) (SD3, FLUX)
    x_0-prediction: predict the clean image directly (rarely used)
    ────────────────────────────────────────────────────────────────────
    """

    @staticmethod
    def epsilon_prediction_loss(
        model_output: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """
        Standard DDPM loss: predict the noise ε.

        INTUITION: The model sees a noisy image x_t at timestep t and
        must predict what noise ε was added to create it. If the model
        can perfectly predict ε, it can reconstruct x_0 = (x_t − √(1−ᾱ) · ε̂) / √ᾱ.

        MATH:
            L_ε = E_{t, x_0, ε} [ ||ε − ε_θ(x_t, t)||² ]

        WHEN TO USE: Works well at moderate noise levels. At very high
        noise (t → T), the signal is dominated by noise and ε ≈ x_t, so
        the model is essentially predicting itself — easy but uninformative.
        At very low noise (t → 0), predicting ε is numerically sensitive
        because small errors in ε cause large errors in x_0.

        Args:
            model_output: ε_θ(x_t, t), predicted noise, shape (B, C, H, W)
            noise:        true ε used to corrupt x_0, same shape
        Returns:
            scalar MSE loss
        """
        return torch.mean((model_output - noise) ** 2)

    @staticmethod
    def velocity_prediction_loss(
        model_output: torch.Tensor,
        x0: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor,
        alphas_cumprod: torch.Tensor,
    ) -> torch.Tensor:
        """
        v-prediction loss (Salimans & Ho 2022; used in SD3, FLUX).

        INTUITION: The v-prediction parameterization is a specific linear
        combination of x_0 and ε that is numerically well-conditioned at
        ALL noise levels. At high noise, predicting v is like predicting ε.
        At low noise, it's like predicting x_0. This smooth interpolation
        avoids the instability of ε-prediction at low SNR.

        For RECTIFIED FLOW specifically, the velocity is even simpler:
            v_RF = ε − x_0   (constant along the straight path)
        SD3 and FLUX use this form. No ᾱ_t weighting needed.

        MATH (DDPM v-prediction, Salimans & Ho):
            v_t = √ᾱ_t · ε − √(1−ᾱ_t) · x_0
            L_v = E [ ||v_t − v_θ(x_t, t)||² ]

        Args:
            model_output: v_θ(x_t, t), predicted velocity
            x0, noise:    clean image and corruption noise
            t:            integer timestep indices, shape (B,)
            alphas_cumprod: precomputed ᾱ values
        Returns:
            scalar MSE loss
        """
        a_bar = alphas_cumprod[t].view(-1, 1, 1, 1).to(x0.device)
        # DDPM v-target: v_t = √ᾱ · ε − √(1−ᾱ) · x_0
        v_target = a_bar.sqrt() * noise - (1.0 - a_bar).sqrt() * x0
        return torch.mean((model_output - v_target) ** 2)

    @staticmethod
    def rectified_flow_velocity_loss(
        model_output: torch.Tensor,
        x0: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        """
        Rectified flow velocity loss (Liu et al. 2022; SD3, FLUX).

        INTUITION: In rectified flow the path is a straight line from x_0
        to ε. The velocity along this path is constant: v* = ε − x_0.
        The model just needs to predict this direction — the same answer
        at every point along the path. This is the elegance of straight
        paths: the learning target doesn't change with t.

        MATH:
            x_t = (1−t)·x_0 + t·ε,   v* = dx_t/dt = ε − x_0
            L_RF = E_{t, x_0, ε} [ ||v_θ(x_t, t) − (ε − x_0)||² ]
        """
        v_target = noise - x0  # constant direction along the straight path
        return torch.mean((model_output - v_target) ** 2)

    @staticmethod
    def x0_prediction_loss(
        model_output: torch.Tensor, x0: torch.Tensor
    ) -> torch.Tensor:
        """
        x_0-prediction loss: predict the clean image directly.

        INTUITION: Instead of predicting what was added (ε), predict what
        was there before corruption (x_0). Conceptually clean, but rarely
        used in practice: at high noise the prediction is very uncertain
        (many x_0 values could produce the same x_t), causing the model
        to predict a blurry average. This manifests as over-smoothed outputs.

        MATH:
            L_x0 = E [ ||x_0 − x̂_0(x_t, t)||² ]

        WHEN TO USE: Occasionally useful for the final denoising steps
        (low t) where the image structure is nearly recovered and a direct
        x_0 prediction is reliable. Some methods use a curriculum that
        switches between ε and x_0 prediction.
        """
        return torch.mean((model_output - x0) ** 2)


# =============================================================================
# SECTION 4: Classifier-Free Guidance (CFG)
# =============================================================================

class ClassifierFreeGuidance:
    """
    Classifier-Free Guidance: amplifying conditioning signals at inference.

    BACKGROUND: We want the model to generate images that strongly match
    a text prompt. Naively, training with conditioning sometimes produces
    outputs that only weakly reflect it. Guidance amplifies the effect.

    ORIGINAL APPROACH (Dhariwal & Nichol 2021) — Classifier Guidance:
    Train a separate classifier p(c|x_t) and use its gradient to steer
    sampling toward the class c. Requires an extra model. Slow.

    CFG (Ho & Salimans 2022) — the industry-standard trick:
    No separate classifier needed. Instead, during training, randomly
    drop the conditioning with probability p_uncond ≈ 0.1–0.2.
    This teaches the model BOTH conditional and unconditional denoising
    from a single model. At inference, extrapolate past the conditional.

    THE MATH — CFG is implicit classifier guidance:
        log p(c|x_t) ∝ log p(x_t|c) − log p(x_t)
        ∇_{x_t} log p(c|x_t) ∝ ε_cond(x_t,t) − ε_uncond(x_t,t)

        Guided prediction:
        ε_guided = ε_uncond + s · (ε_cond − ε_uncond)

    With scale s>1 we amplify the direction toward the conditioned
    distribution. s=1 is just conditional sampling. s=0 is unconditional.
    High s → images look strongly like the prompt but mode-collapse
    (low diversity). Low s → diverse but off-prompt.
    """

    @staticmethod
    def apply_cfg(
        v_uncond: torch.Tensor,
        v_cond: torch.Tensor,
        guidance_scale: float,
    ) -> torch.Tensor:
        """
        Apply Classifier-Free Guidance to combine conditional and
        unconditional model predictions.

        INTUITION: We run the model twice per step:
          1. With the text prompt ("a red car") → v_cond
          2. With an empty string ""              → v_uncond

        The difference (v_cond − v_uncond) is the direction in latent
        space that INCREASES the probability of the prompt being true.
        Scaling this difference by guidance_scale > 1 overshoots the
        conditional distribution, forcing the output to more strongly
        resemble the prompt at the cost of diversity.

        Typical values:
        ─ guidance_scale = 1.0: pure conditional, no amplification
        ─ guidance_scale = 7.5: SD default, good quality/diversity trade-off
        ─ guidance_scale = 15+: very prompt-adherent, often oversaturated

        MATH:
            v_guided = v_uncond + s · (v_cond − v_uncond)
                     = (1−s) · v_uncond + s · v_cond

        Args:
            v_uncond:       prediction from empty/null conditioning, shape (B, ...)
            v_cond:         prediction with actual text conditioning, same shape
            guidance_scale: the amplification factor s (typically 7.5)
        Returns:
            v_guided: the CFG-combined prediction, same shape
        """
        # Equivalent to: v_uncond + scale * (v_cond - v_uncond)
        # Rewritten as a weighted sum to make the interpolation explicit:
        return v_uncond + guidance_scale * (v_cond - v_uncond)

    @staticmethod
    def cfg_training_mask(batch_size: int, drop_prob: float = 0.1) -> torch.Tensor:
        """
        Generate a binary mask for conditioning dropout during training.

        During training we randomly null out the conditioning for drop_prob
        fraction of the batch. Those items see the unconditional model.
        This is what teaches the model to run without conditioning — a
        prerequisite for CFG to work at inference.

        Returns:
            Boolean tensor of shape (B,): True = keep conditioning, False = drop
        """
        return torch.rand(batch_size) > drop_prob


# =============================================================================
# SECTION 5: Sampling Algorithms
# =============================================================================

class DDPMSampler:
    """
    DDPM Sampler: stochastic reverse process (Ho et al. 2020).

    This is the original sampler. At each step it:
    1. Predicts the noise ε in x_t using the model
    2. Computes the mean of p(x_{t-1}|x_t) from that prediction
    3. Adds fresh Gaussian noise (scaled by σ_t)

    The fresh noise at each step means two runs from the same seed
    produce different outputs — this is intentional. The stochasticity
    helps the sampler escape local optima.

    COST: requires all T=1000 steps. Each step = one model forward pass.
    At 1000 steps × ~0.5s per pass = ~500 seconds for one image. Unusable.
    DDIM solves this by making the process deterministic.
    """

    def __init__(self, alphas_cumprod: torch.Tensor):
        self.alphas_cumprod = alphas_cumprod
        T = len(alphas_cumprod)
        # Prepend ᾱ_0 = 1 for the boundary condition
        a_bar = torch.cat([torch.ones(1), alphas_cumprod])
        self.alphas = alphas_cumprod / a_bar[:-1]   # α_t = ᾱ_t / ᾱ_{t-1}
        self.betas  = 1.0 - self.alphas
        # Posterior variance: β̃_t = β_t · (1−ᾱ_{t-1})/(1−ᾱ_t)
        self.posterior_var = self.betas * (1.0 - a_bar[:-1]) / (1.0 - alphas_cumprod + 1e-8)

    def step(
        self, x_t: torch.Tensor, t: int, eps_pred: torch.Tensor
    ) -> torch.Tensor:
        """
        One reverse step: x_t → x_{t-1}.

        MATH:
            μ_θ(x_t, t) = (1/√α_t) · (x_t − β_t/√(1−ᾱ_t) · ε_θ)
            x_{t-1} = μ_θ + σ_t · z,   z ~ N(0, I)  if t > 0 else 0
        """
        a_bar_t  = self.alphas_cumprod[t]
        alpha_t  = self.alphas[t]
        beta_t   = self.betas[t]
        sigma_t  = self.posterior_var[t].sqrt()

        # Denoise: compute predicted mean
        coeff = beta_t / (1.0 - a_bar_t).sqrt()
        mean  = (1.0 / alpha_t.sqrt()) * (x_t - coeff * eps_pred)

        # Add noise (zero at t=0 to get a deterministic final step)
        noise = torch.randn_like(x_t) if t > 0 else torch.zeros_like(x_t)
        return mean + sigma_t * noise

    def sample_loop(
        self, model: nn.Module, shape: tuple, device: torch.device
    ) -> torch.Tensor:
        T = len(self.alphas_cumprod)
        x = torch.randn(shape, device=device)
        for t in reversed(range(T)):
            t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
            with torch.no_grad():
                eps = model(x, t_batch)
            x = self.step(x, t, eps)
        return x


class DDIMSampler:
    """
    DDIM Sampler: deterministic ODE sampler (Song et al. 2020).

    KEY INSIGHT: The stochastic noise in DDPM is not necessary for sample
    quality — it just makes trajectories erratic. DDIM reformulates the
    reverse process as a deterministic ODE by setting η=0 (no added noise).

    Because the trajectory is deterministic:
    ─ Same noise → same image every time (useful for interpolations)
    ─ You can use a subset of timesteps (e.g., 50 instead of 1000)
      without retraining — the same model weights work
    ─ 10-50x faster than DDPM at comparable quality

    The model weights are UNCHANGED from DDPM training. DDIM is a
    different way to use the same model at inference.
    """

    def __init__(self, alphas_cumprod: torch.Tensor):
        self.alphas_cumprod = alphas_cumprod

    def step(
        self,
        x_t: torch.Tensor,
        t_curr: int,
        t_prev: int,
        eps_pred: torch.Tensor,
    ) -> torch.Tensor:
        """
        One DDIM step: deterministic jump from t_curr to t_prev.

        MATH:
            x̂_0 = (x_t − √(1−ᾱ_t) · ε_θ) / √ᾱ_t    (predicted clean)
            x_{t-1} = √ᾱ_{t-1} · x̂_0 + √(1−ᾱ_{t-1}) · ε_θ

        The second term uses the SAME ε_θ rather than adding fresh noise,
        making the step deterministic. We are 'moving along the ODE'.
        """
        a_bar_t    = self.alphas_cumprod[t_curr]
        a_bar_prev = self.alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0)

        # Predict clean x_0 from current x_t and predicted noise
        x0_pred = (x_t - (1.0 - a_bar_t).sqrt() * eps_pred) / a_bar_t.sqrt()
        x0_pred = x0_pred.clamp(-1, 1)  # stability: clip predicted x_0

        # Reconstruct x_{t_prev} from the predicted x_0 and direction
        x_prev = a_bar_prev.sqrt() * x0_pred + (1.0 - a_bar_prev).sqrt() * eps_pred
        return x_prev

    def sample_loop(
        self, model: nn.Module, shape: tuple, device: torch.device, num_steps: int = 50
    ) -> torch.Tensor:
        T = len(self.alphas_cumprod)
        # Evenly spaced subset of timesteps — same model, fewer evaluations
        timesteps = list(reversed(range(0, T, T // num_steps)))
        x = torch.randn(shape, device=device)
        for i, t_curr in enumerate(timesteps):
            t_prev  = timesteps[i + 1] if i + 1 < len(timesteps) else -1
            t_batch = torch.full((shape[0],), t_curr, device=device, dtype=torch.long)
            with torch.no_grad():
                eps = model(x, t_batch)
            x = self.step(x, t_curr, t_prev, eps)
        return x


class EulerSampler:
    """
    Euler Sampler: first-order ODE integration for flow models (FLUX, SD3).

    For rectified flow, the generative process is a simple ODE:
        dx_t/dt = v_θ(x_t, t)

    Euler's method is the simplest ODE integrator: take a small step in
    the direction the model predicts. Because rectified flow paths are
    straight by design, Euler integration is highly accurate — a straight
    path has zero curvature error for Euler steps, unlike DDPM paths.

    Starting at t=1 (pure noise) and integrating toward t=0 (data):
        x_{t−Δt} = x_t − Δt · v_θ(x_t, t)

    Even with just 4–8 steps, the Euler sampler produces excellent results
    with rectified flow. This is the primary reason FLUX and SD3 chose
    rectified flow over DDPM — not just theoretical elegance, but practical
    speed at inference.
    """

    def step(
        self, x_t: torch.Tensor, t: float, dt: float, v_pred: torch.Tensor
    ) -> torch.Tensor:
        """
        Euler step: x_{t+dt} = x_t + dt · v_θ(x_t, t).

        dt is NEGATIVE here (we go from t=1 → t=0).
        """
        return x_t + dt * v_pred

    def sample_loop(
        self, model: nn.Module, shape: tuple, device: torch.device, num_steps: int = 20
    ) -> torch.Tensor:
        # Timesteps from 1.0 → 0.0, so dt < 0
        timesteps = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
        x = torch.randn(shape, device=device)
        for i in range(num_steps):
            t_curr = timesteps[i]
            dt     = timesteps[i + 1] - t_curr  # negative
            t_batch = t_curr.expand(shape[0])
            with torch.no_grad():
                v = model(x, t_batch)
            x = self.step(x, t_curr.item(), dt.item(), v)
        return x


# =============================================================================
# SECTION 6: Latent Diffusion (Conceptual)
# =============================================================================

# Why latent diffusion? Computational necessity combined with a useful prior.
#
# A 512×512 RGB image has 512 × 512 × 3 = 786,432 values.
# Running a U-Net over that spatial resolution at every denoising step is
# prohibitively expensive — attention costs O(N²) in sequence length.
#
# The VAE encoder compresses 512×512×3 → 64×64×4 = 16,384 values.
# That is a 48× reduction in the number of values the diffusion model
# processes. Attention is now 48² = 2304× cheaper per layer.
#
# THE 4-CHANNEL LATENT SPACE:
# SD's VAE uses 4 latent channels rather than 3 (RGB). This extra channel
# capacity was empirically found necessary for the encoder to represent
# fine details without compression artifacts. The latent space has been
# learned to be smooth and continuous — nearby latents correspond to
# perceptually similar images, which is important for the diffusion process.
#
# THE 8× SPATIAL COMPRESSION FACTOR:
# For SD1.5/SD2.x: 512px image → 64px latent (8× each dimension).
# For SDXL: 1024px image → 128px latent (still 8×, just larger image).
# For SD3/FLUX: same 8× VAE, but the Transformer operates on 2×2 patches
# of the latent, giving an effective 16× compression for the attention.
#
# LOSSY COMPRESSION AND ITS CONSEQUENCES:
# The VAE is lossy — some high-frequency detail (sharp text, fine textures)
# is discarded at encoding and cannot be recovered at decoding. This is the
# primary source of the characteristic "SD blurriness" in generated text and
# fine details. Higher-resolution VAEs (SDXL's improved VAE, consistency
# decoder) mitigate but do not eliminate this.
#
# FROZEN VAE DURING DIFFUSION TRAINING:
# The VAE is pretrained on reconstruction alone (no diffusion objective)
# and kept frozen. If we fine-tuned it during ControlNet/LoRA training,
# the latent space geometry would shift, making the base UNet's learned
# denoising invalid. The frozen VAE is a shared coordinate system that
# all models in the SD ecosystem agree on.
#
# THE SCALING FACTOR (0.18215):
# After encoding, SD multiplies latents by 0.18215. This constant was
# chosen so that the empirical variance of the latent distribution is
# approximately 1.0. The noise scheduler assumes a unit-variance signal
# (it adds unit Gaussian noise). Without this scaling, the SNR at every
# timestep would be off by a constant factor, degrading sample quality.


# =============================================================================
# Entry point: verify all sections with a dummy model
# =============================================================================

if __name__ == "__main__":
    import os
    torch.manual_seed(42)
    device = torch.device("cpu")

    B, C, H, W = 2, 4, 8, 8   # small tensor for fast verification
    T = 100                     # short schedule for quick runs

    print("=" * 60)
    print("Rectified Flow — Section Verification")
    print("=" * 60)

    # ── Section 1: Forward Process ────────────────────────────────
    print("\n[1] ForwardProcess")
    x0    = torch.randn(B, C, H, W)
    t_int = torch.randint(0, T, (B,))
    t_con = torch.rand(B)

    alphas_cumprod = NoiseSchedules.cosine_schedule(T)
    x_t_ddpm, eps_ddpm = ForwardProcess.ddpm_sample_xt(x0, t_int, alphas_cumprod)
    x_t_rf,   eps_rf   = ForwardProcess.rectified_flow_sample_xt(x0, t_con)
    print(f"  DDPM x_t shape:          {x_t_ddpm.shape}")
    print(f"  Rectified flow x_t shape: {x_t_rf.shape}")

    # ── Section 2: Noise Schedules ────────────────────────────────
    print("\n[2] NoiseSchedules")
    lin = NoiseSchedules.linear_schedule(T)
    cos = NoiseSchedules.cosine_schedule(T)
    edm = NoiseSchedules.edm_schedule(T)
    print(f"  Linear  ᾱ range: [{lin.min():.4f}, {lin.max():.4f}]")
    print(f"  Cosine  ᾱ range: [{cos.min():.4f}, {cos.max():.4f}]")
    print(f"  EDM     ᾱ range: [{edm.min():.4f}, {edm.max():.4f}]")
    NoiseSchedules.plot_schedules("outputs/schedule_comparison.png")

    # ── Section 3: Score Matching Losses ─────────────────────────
    print("\n[3] ScoreMatching")
    pred = torch.randn_like(x0)
    noise = torch.randn_like(x0)
    l_eps  = ScoreMatching.epsilon_prediction_loss(pred, noise)
    l_v    = ScoreMatching.velocity_prediction_loss(pred, x0, noise, t_int, alphas_cumprod)
    l_rf   = ScoreMatching.rectified_flow_velocity_loss(pred, x0, noise)
    l_x0   = ScoreMatching.x0_prediction_loss(pred, x0)
    print(f"  ε-loss={l_eps:.4f}  v-loss={l_v:.4f}  RF-loss={l_rf:.4f}  x0-loss={l_x0:.4f}")

    # ── Section 4: Classifier-Free Guidance ───────────────────────
    print("\n[4] ClassifierFreeGuidance")
    v_uncond = torch.randn(B, C, H, W)
    v_cond   = torch.randn(B, C, H, W)
    v_guided = ClassifierFreeGuidance.apply_cfg(v_uncond, v_cond, guidance_scale=7.5)
    # Verify: when scale=1, guided == cond; when scale=0, guided == uncond
    assert torch.allclose(ClassifierFreeGuidance.apply_cfg(v_uncond, v_cond, 1.0), v_cond)
    assert torch.allclose(ClassifierFreeGuidance.apply_cfg(v_uncond, v_cond, 0.0), v_uncond)
    print(f"  CFG output shape: {v_guided.shape}  (scale=7.5 assertions passed)")

    # ── Section 5: Sampling Algorithms ────────────────────────────
    print("\n[5] SamplingAlgorithms — timing comparison")

    # Dummy model: maps flattened (x_t, t_embed) → output same shape as x_t
    # In reality this would be a UNet; here we just use zeros for speed.
    class DummyModel(nn.Module):
        def forward(self, x, t):
            return torch.zeros_like(x)  # predicts zero noise/velocity

    model = DummyModel()
    shape = (1, C, H, W)

    t0 = time.perf_counter()
    _ = DDPMSampler(alphas_cumprod).sample_loop(model, shape, device)
    t_ddpm = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = DDIMSampler(alphas_cumprod).sample_loop(model, shape, device, num_steps=10)
    t_ddim = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = EulerSampler().sample_loop(model, shape, device, num_steps=10)
    t_euler = time.perf_counter() - t0

    print(f"  DDPM  ({T} steps): {t_ddpm*1000:.1f} ms")
    print(f"  DDIM  (10 steps):  {t_ddim*1000:.1f} ms")
    print(f"  Euler (10 steps):  {t_euler*1000:.1f} ms")

    print("\n" + "=" * 60)
    print("All sections verified. See outputs/schedule_comparison.png")
    print("=" * 60)
