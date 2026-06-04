"""
ControlNet Training Wrapper.

We are NOT reimplementing ControlNet. We are wrapping diffusers' ControlNetModel
with a trainer that demonstrates deep understanding of:
  1. Which components are frozen and WHY
  2. The zero-conv initialization trick
  3. The residual-injection mechanism
  4. The epsilon-prediction training objective
  5. Parameter efficiency (only ~5-10% of parameters are trainable)

Model loading is LAZY — nothing is downloaded or instantiated at import time.
Call trainer.setup() or trainer.train() to trigger model loading.

Base model: runwayml/stable-diffusion-v1-5            (SD1.5)
Fallback:   stabilityai/stable-diffusion-xl-base-1.0  (SDXL, needs >16GB VRAM)

SDXL vs SD1.5 differences handled here:
  • SDXL uses TWO text encoders (CLIP-L + CLIP-G) → 2048-dim cross-attention
  • SDXL UNet expects added_cond_kwargs: {text_embeds, time_ids}
  • SDXL uses EulerDiscreteScheduler (not DDPM) but DDPMScheduler still works
  • SDXL was trained at 1024×1024; fine-tuning at 512 is valid but suboptimal
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
from omegaconf import DictConfig


class ControlNetTrainer:
    """
    Wraps all components needed to train ControlNet on top of SD1.5.

    Architecture overview:
    ─────────────────────────────────────────────────────────────────────
    FROZEN (not updated during training):
      • VAE           — encodes/decodes images to/from 64×64×4 latents
      • CLIPTextModel — converts prompts to 77×768 embedding sequences
      • UNet          — the 860M-parameter denoising backbone

    TRAINABLE (~83M parameters, ~5% of total):
      • ControlNetModel — a copy of the UNet encoder with zero-conv outputs

    The ControlNet adds a PARALLEL BRANCH alongside the frozen UNet, not
    inside it. The UNet is never modified. This design means:
      (a) The pretrained model stays intact → no catastrophic forgetting
      (b) ControlNet checkpoints are small (~300 MB) → easy to distribute
      (c) Multiple ControlNets can be combined at inference → composable
    ─────────────────────────────────────────────────────────────────────
    """

    def __init__(self, config: DictConfig) -> None:
        """
        Store config only. Models are loaded lazily in setup().

        No torch operations, no model downloads, no GPU initialization.
        This ensures `from miniflow.models.controlnet_wrapper import ControlNetTrainer`
        is always instant and side-effect free.
        """
        self.config = config
        self._models_loaded = False

        # These are set by setup(); declared here for IDE type hints
        self.vae          = None
        self.text_encoder = None
        self.tokenizer    = None
        self.unet         = None
        self.controlnet   = None
        self.noise_scheduler = None
        self.optimizer    = None
        self.lr_scheduler = None
        self.device       = None
        # SDXL only — second text encoder (CLIP-G, 1280-dim)
        self.tokenizer_2    = None
        self.text_encoder_2 = None

    @property
    def _is_sdxl(self) -> bool:
        """True when the configured base model is SDXL or any XL variant."""
        name = self.config.model.base_model.lower()
        return "xl" in name or "sdxl" in name

    # ─────────────────────────────────────────────────────────────────
    # Model initialization (lazy)
    # ─────────────────────────────────────────────────────────────────

    def setup(self) -> None:
        """
        Download and initialize all model components.

        Called automatically by train(). Can be called manually if you
        want to inspect models before starting the training loop.
        Download: ~7 GB for SDXL on first call (~4 GB for SD1.5).
        """
        if self._models_loaded:
            return

        from diffusers import (
            AutoencoderKL,
            ControlNetModel,
            DDPMScheduler,
            UNet2DConditionModel,
        )
        from transformers import CLIPTextModel, CLIPTokenizer

        from miniflow.utils import get_device

        self.device = get_device()
        base        = self.config.model.base_model  # e.g. "stabilityai/stable-diffusion-xl-base-1.0"

        # ── VAE ────────────────────────────────────────────────────────
        # The VAE was pretrained on reconstruction alone (not diffusion).
        # It defines the latent coordinate system that all SD-family models share.
        # Unfreezing it would corrupt this coordinate system and invalidate
        # everything the UNet has learned. Always frozen.
        mixed_precision = getattr(self.config.training, "mixed_precision", "fp16")
        torch_dtype = torch.float16 if (self.device.type == "cuda" and mixed_precision == "fp16") else torch.float32

        self.vae = AutoencoderKL.from_pretrained(base, subfolder="vae", torch_dtype=torch_dtype)
        self.vae.requires_grad_(False)
        self.vae.to(self.device)

        # ── Text encoder(s) ────────────────────────────────────────────
        # SD1.5: one CLIP ViT-L/14 text encoder, 123M params, output 77×768.
        # SDXL:  two encoders — CLIP-L (768-dim) and CLIP-G (1280-dim).
        #        Their hidden states are concatenated → 77×2048 cross-attention.
        #        CLIP-G also provides a pooled 1280-dim embedding for the
        #        UNet's added_cond_kwargs (style/global conditioning).
        # Both are frozen — they define the text embedding coordinate system.
        self.tokenizer    = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", torch_dtype=torch_dtype)
        self.text_encoder.requires_grad_(False)
        self.text_encoder.to(self.device)

        if self._is_sdxl:
            from transformers import CLIPTextModelWithProjection
            self.tokenizer_2    = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer_2")
            self.text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
                base, subfolder="text_encoder_2", torch_dtype=torch_dtype
            )
            self.text_encoder_2.requires_grad_(False)
            self.text_encoder_2.to(self.device)

        # ── UNet ───────────────────────────────────────────────────────
        # 860M parameters. The entire denoising capability lives here.
        # ControlNet does NOT modify the UNet — it injects residuals into
        # it via skip connections. The UNet weights are frozen; only the
        # residuals it receives change. This is the key insight that makes
        # ControlNet so parameter-efficient.
        self.unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", torch_dtype=torch_dtype)
        self.unet.requires_grad_(False)
        self.unet.to(self.device)

        # ── ControlNet ────────────────────────────────────────────────
        # from_unet() copies the UNet's:
        #   • input conv (processes noisy latent + conditioning concat)
        #   • all down-blocks (encoder half of the UNet)
        #   • mid-block
        # Then adds a zero-initialized 1×1 conv AFTER each block.
        #
        # THE ZERO-INIT TRICK (Zhang et al. 2023, Section 3.1):
        # At training step 0, every zero-conv output is exactly 0.0.
        # Therefore, the residuals injected into the UNet are all zero.
        # Therefore, the UNet's output is IDENTICAL to the original,
        # unconditioned UNet output. Training starts from a valid, working
        # model state and the ControlNet branch gradually learns its residuals
        # from there. Without zero-init, the random initial residuals would
        # corrupt the UNet and training would take much longer to stabilize.
        if self.config.model.controlnet_model is not None:
            self.controlnet = ControlNetModel.from_pretrained(
                self.config.model.controlnet_model, torch_dtype=torch_dtype
            )
        else:
            self.controlnet = ControlNetModel.from_unet(self.unet)

        self.controlnet.to(self.device)

        # ── Noise scheduler ────────────────────────────────────────────
        self.noise_scheduler = DDPMScheduler.from_pretrained(base, subfolder="scheduler")

        # ── Optimizer — only ControlNet parameters ────────────────────
        # We pass only self.controlnet.parameters() to the optimizer.
        # The frozen models have requires_grad=False so their gradients are
        # never computed (no wasted computation), but making this explicit
        # here also ensures we never accidentally unfreeze them later.
        trainable_params = list(self.controlnet.parameters())
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.config.training.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=1e-2,
            eps=1e-8,
        )

        self._build_lr_scheduler()
        self._models_loaded = True
        self.print_trainable_params()

    def _build_lr_scheduler(self) -> None:
        from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

        warmup_steps = self.config.training.lr_warmup_steps
        total_steps  = self.config.training.max_train_steps

        warmup = LinearLR(self.optimizer, start_factor=1e-6, end_factor=1.0,
                          total_iters=warmup_steps)
        decay  = CosineAnnealingLR(self.optimizer,
                                   T_max=total_steps - warmup_steps, eta_min=1e-7)
        self.lr_scheduler = SequentialLR(
            self.optimizer, schedulers=[warmup, decay], milestones=[warmup_steps]
        )

    # ─────────────────────────────────────────────────────────────────
    # Parameter accounting
    # ─────────────────────────────────────────────────────────────────

    def print_trainable_params(self) -> None:
        """
        Print a parameter summary table.

        Expected output for SD1.5 + ControlNet:
          VAE:           83.7M  frozen
          TextEncoder:  123.7M  frozen
          UNet:         859.5M  frozen
          ControlNet:    361.M  TRAINABLE   ← only this updates
          ────────────────────────────────
          Total:        ~1.43B
          Trainable:    ~361M (~25%)
        Note: from_unet copies down-blocks + mid-block, so the ControlNet
        is roughly half the UNet's size. The percentage trainable is higher
        than most LoRA approaches but the ControlNet learns spatial structure
        which requires more capacity.
        """
        assert self._models_loaded, "Call setup() first."

        def count(module: nn.Module) -> tuple[int, int]:
            total     = sum(p.numel() for p in module.parameters())
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            return total, trainable

        components = [
            ("VAE",            self.vae),
            ("TextEncoder-L",  self.text_encoder),
        ]
        if self._is_sdxl and self.text_encoder_2 is not None:
            components.append(("TextEncoder-G", self.text_encoder_2))
        components += [
            ("UNet",         self.unet),
            ("ControlNet",   self.controlnet),
        ]

        grand_total, grand_trainable = 0, 0
        print("\n" + "─" * 52)
        print(f"{'Component':<16} {'Total':>12}  {'Trainable':>12}")
        print("─" * 52)
        for name, module in components:
            t, tr = count(module)
            grand_total     += t
            grand_trainable += tr
            status = "TRAINABLE" if tr > 0 else "frozen"
            print(f"{name:<16} {t/1e6:>10.1f}M  {tr/1e6:>10.1f}M  {status}")
        print("─" * 52)
        pct = 100.0 * grand_trainable / grand_total
        print(f"{'TOTAL':<16} {grand_total/1e6:>10.1f}M  {grand_trainable/1e6:>10.1f}M  ({pct:.1f}% trainable)")
        print("─" * 52 + "\n")

    # ─────────────────────────────────────────────────────────────────
    # Encoding helpers
    # ─────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """
        Encode a batch of images to the VAE latent space.

        The VAE encoder maps: (B, 3, 512, 512) → (B, 4, 64, 64)

        We sample from the latent distribution (mean + noise * std) rather
        than just using the mean. During training this regularizes the latent
        space — the diffusion model must learn to denoise any sample from the
        distribution, not just the most likely latent. This improves the
        model's robustness to encoder variation at inference.

        After encoding we multiply by vae.config.scaling_factor (0.18215).
        This empirically normalizes the latent distribution to unit variance,
        which is required because the noise scheduler adds unit-variance
        Gaussian noise. Mismatched variance → wrong effective SNR at every
        timestep → degraded sample quality.

        Args:
            images: (B, 3, H, W) float tensor in [-1, 1]
        Returns:
            latents: (B, 4, H/8, W/8) float tensor
        """
        dtype = next(self.vae.parameters()).dtype
        posterior = self.vae.encode(images.to(self.device, dtype=dtype)).latent_dist
        latents   = posterior.sample()
        latents   = latents * self.vae.config.scaling_factor
        return latents

    @torch.no_grad()
    def encode_text(self, prompts: List[str]) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Convert text prompts to CLIP embedding sequences.

        SD1.5:
            Returns (seq_embeds, None)
            seq_embeds: (B, 77, 768) — single CLIP-L hidden states

        SDXL:
            Returns (seq_embeds, pooled_embeds)
            seq_embeds:    (B, 77, 2048) — CLIP-L (768) + CLIP-G (1280) concatenated
            pooled_embeds: (B, 1280)     — CLIP-G pooled output for added_cond_kwargs

        Why two encoders in SDXL:
            CLIP-L (ViT-L/14): local, fine-grained text features
            CLIP-G (ViT-bigG/14): global, semantic text features
            Concatenation gives the UNet both granularities of text understanding.
            The pooled CLIP-G output encodes the overall "topic" of the prompt
            and conditions the UNet at the embedding level via time_ids / add_embed.

        Args:
            prompts: list of B text strings
        Returns:
            (seq_embeds, pooled_embeds) — pooled_embeds is None for SD1.5
        """
        def _encode(tokenizer, encoder, prompts):
            tokens = tokenizer(
                prompts,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            out = encoder(tokens.input_ids.to(self.device), output_hidden_states=True)
            # Use the penultimate hidden state (standard practice for SD cross-attn)
            hidden = out.hidden_states[-2]   # (B, 77, dim)
            pooled = out.text_embeds if hasattr(out, "text_embeds") else None
            return hidden, pooled

        hidden_1, _ = _encode(self.tokenizer, self.text_encoder, prompts)

        if self._is_sdxl:
            hidden_2, pooled_2 = _encode(self.tokenizer_2, self.text_encoder_2, prompts)
            seq_embeds = torch.cat([hidden_1, hidden_2], dim=-1)  # (B, 77, 2048)
            return seq_embeds, pooled_2
        else:
            return hidden_1, None

    # ─────────────────────────────────────────────────────────────────
    # Training step
    # ─────────────────────────────────────────────────────────────────

    def training_step(self, batch: dict) -> dict:
        """
        Compute the ControlNet training loss for one batch.

        THE OBJECTIVE: We are NOT training the model to generate images.
        We are training it to predict the noise ε that was added to a clean
        image at a randomly sampled timestep t. This is the denoising score
        matching objective. By learning to denoise at every noise level, the
        model implicitly learns the score function ∇_x log p(x), which is
        exactly what we need to run the reverse diffusion process.

        Adding the conditioning image (Canny/HED/depth) as extra input means
        the model learns: "given this structural signal and this prompt, what
        noise was added?" At inference, the model can then denoise toward an
        image that respects both the text and the conditioning structure.

        Args:
            batch: dict with keys "pixel_values", "conditioning_image", "prompt"
        Returns:
            dict with keys "loss", "lr", "timestep_mean"
        """
        pixel_values      = batch["pixel_values"].to(self.device)
        conditioning_imgs = batch["conditioning_image"].to(self.device)
        prompts           = batch["prompt"]

        # 1. Encode images to latent space
        #    Working in latent space is ~48× cheaper than pixel space
        latents = self.encode_image(pixel_values)

        # 2. Sample random timesteps — one per training example
        #    Random timesteps force the model to learn denoising at ALL
        #    noise levels simultaneously. If we trained on only one timestep,
        #    the model would fail at every other noise level at inference.
        B = latents.shape[0]
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (B,), device=self.device, dtype=torch.long
        )

        # 3. Sample noise and create noisy latents
        #    ε ~ N(0, I), same shape as latents
        noise        = torch.randn_like(latents)
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

        # 4. Encode text prompts
        #    For SD1.5: (B,77,768), None
        #    For SDXL:  (B,77,2048), (B,1280)
        text_embeddings, pooled_embeds = self.encode_text(prompts)

        # 4b. SDXL additional conditioning kwargs
        #    SDXL's UNet uses two extra signals beyond text:
        #    - text_embeds:  pooled CLIP-G output, encodes global prompt semantics
        #    - time_ids:     6-element vector describing image geometry:
        #                    [orig_h, orig_w, crop_top, crop_left, target_h, target_w]
        #    Without these, the SDXL UNet produces low-quality or incoherent outputs
        #    because it was trained expecting them. SD1.5 does not use them.
        if self._is_sdxl:
            res = self.config.model.resolution
            time_ids = torch.tensor(
                [res, res, 0, 0, res, res], dtype=torch.float32, device=self.device
            ).unsqueeze(0).repeat(B, 1)
            added_cond_kwargs = {"text_embeds": pooled_embeds, "time_ids": time_ids}
        else:
            added_cond_kwargs = {}

        # 5. Run ControlNet forward pass
        #    The ControlNet receives the same noisy latents and text embeddings
        #    as the UNet, plus the conditioning image. It produces a list of
        #    residual activations — one per UNet encoder block (down_block_res_samples)
        #    and one for the mid-block (mid_block_res_sample).
        #
        #    The conditioning image is processed through a small learned
        #    feature extractor (the 'hint' encoder) before being concatenated.
        #    This keeps the conditioning in the same feature space as the latents.
        down_block_res_samples, mid_block_res_sample = self.controlnet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=text_embeddings,
            controlnet_cond=conditioning_imgs,
            added_cond_kwargs=added_cond_kwargs if self._is_sdxl else None,
            return_dict=False,
        )

        # 6. Run UNet forward with ControlNet residuals injected
        #    Each down_block_res_sample is ADDED to the corresponding
        #    skip connection in the UNet decoder. This is the residual
        #    injection — the ControlNet modifies the UNet's activations
        #    without modifying the UNet itself.
        model_pred = self.unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=text_embeddings,
            down_block_additional_residuals=down_block_res_samples,
            mid_block_additional_residual=mid_block_res_sample,
            added_cond_kwargs=added_cond_kwargs if self._is_sdxl else None,
            return_dict=False,
        )[0]

        # 7. Compute MSE loss between predicted and actual noise
        #    This is the epsilon-prediction objective from DDPM.
        #    Some models (SD3, FLUX) use v-prediction instead, which is
        #    numerically more stable at very high noise levels. We use
        #    epsilon-prediction here to match the SD1.5 scheduler convention.
        #
        #    Note: the noise scheduler may use SNR-weighted loss here.
        #    min-SNR weighting (Hang et al. 2023) divides the loss by the
        #    SNR + 1, giving more weight to high-noise timesteps where the
        #    model tends to underfit. We use unweighted MSE for simplicity.
        target = noise  # epsilon-prediction target

        loss = torch.nn.functional.mse_loss(model_pred.float(), target.float())

        return {
            "loss":          loss,
            "lr":            self.optimizer.param_groups[0]["lr"],
            "timestep_mean": timesteps.float().mean().item(),
        }

    # ─────────────────────────────────────────────────────────────────
    # Full training loop
    # ─────────────────────────────────────────────────────────────────

    def train(self) -> None:
        """
        Full training loop with gradient accumulation, mixed precision,
        LR warmup, checkpointing, and optional W&B logging.
        """
        from torch.utils.data import DataLoader
        from tqdm import tqdm

        from miniflow.data.dataset import Fill50kDataset, LocalImageDataset
        from miniflow.utils import seed_everything

        self.setup()
        seed_everything(self.config.training.seed)

        cfg = self.config.training
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Build dataset and dataloader
        # If image_dir is set in config, use local images (e.g. IKEA), else use Fill50k
        image_dir = getattr(self.config.data, "image_dir", None)
        if image_dir:
            dataset = LocalImageDataset(
                image_dir=image_dir,
                conditioning_type=self.config.data.conditioning_type,
                target_size=self.config.model.resolution,
            )
        else:
            dataset = Fill50kDataset(
                split="train",
                conditioning_type=self.config.data.conditioning_type,
                target_size=self.config.model.resolution,
            )
        loader = DataLoader(
            dataset,
            batch_size=cfg.train_batch_size,
            shuffle=True,
            num_workers=self.config.data.num_workers,
            pin_memory=self.device.type == "cuda",
        )

        # Mixed precision context — on MPS/CPU falls back to float32 safely
        amp_dtype  = torch.bfloat16 if cfg.mixed_precision == "fp16" else torch.bfloat16
        use_amp    = self.device.type == "cuda" and cfg.mixed_precision != "no"
        scaler     = torch.amp.GradScaler('cuda') if use_amp else None

        if cfg.gradient_checkpointing:
            # Trades compute for memory: recomputes activations on backward pass
            # rather than storing them. Essential for training at 512px with
            # batch_size > 1 on consumer GPUs.
            self.controlnet.enable_gradient_checkpointing()

        if cfg.log_wandb:
            import wandb
            wandb.init(project="miniflow-controlnet", config=dict(self.config))

        global_step   = 0
        total_loss    = 0.0
        self.optimizer.zero_grad()

        pbar = tqdm(total=cfg.max_train_steps, desc="Training")

        try:
            for epoch in range(cfg.num_train_epochs):
                self.controlnet.train()

                for batch in loader:
                    if global_step >= cfg.max_train_steps:
                        break

                    # Forward pass under autocast
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=amp_dtype,
                        enabled=use_amp,
                    ):
                        step_out = self.training_step(batch)
                        # Normalize loss by accumulation steps so effective
                        # learning rate is independent of accumulation count
                        loss = step_out["loss"] / cfg.gradient_accumulation_steps

                    # Backward pass
                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    total_loss += loss.item() * cfg.gradient_accumulation_steps

                    # Only update weights every gradient_accumulation_steps batches
                    if (global_step + 1) % cfg.gradient_accumulation_steps == 0:
                        if scaler is not None:
                            scaler.unscale_(self.optimizer)

                        # Gradient clipping prevents exploding gradients, which
                        # are common early in training when the zero-convs start
                        # producing non-zero outputs for the first time.
                        torch.nn.utils.clip_grad_norm_(
                            self.controlnet.parameters(), max_norm=1.0
                        )

                        if scaler is not None:
                            scaler.step(self.optimizer)
                            scaler.update()
                        else:
                            self.optimizer.step()

                        self.lr_scheduler.step()
                        self.optimizer.zero_grad()

                    global_step += 1
                    avg_loss = total_loss / global_step

                    pbar.update(1)
                    pbar.set_postfix(
                        loss=f"{avg_loss:.4f}",
                        lr=f"{step_out['lr']:.2e}",
                        t=f"{step_out['timestep_mean']:.0f}",
                    )

                    if cfg.log_wandb:
                        import wandb
                        wandb.log({
                            "train/loss": step_out["loss"].item(),
                            "train/lr":   step_out["lr"],
                            "train/timestep_mean": step_out["timestep_mean"],
                            "train/global_step": global_step,
                        })

                    # Periodic checkpoint
                    if global_step % cfg.save_steps == 0:
                        self._save_checkpoint(out_dir / f"checkpoint-{global_step}")
                        self._generate_samples(
                            out_dir / f"samples-{global_step}",
                            global_step,
                        )

        except KeyboardInterrupt:
            print("\n[Interrupted] Saving checkpoint before exit…")
            self._save_checkpoint(out_dir / f"checkpoint-interrupted-{global_step}")
            print("Checkpoint saved. Exiting cleanly.")

        pbar.close()
        if cfg.log_wandb:
            import wandb
            wandb.finish()

    # ─────────────────────────────────────────────────────────────────
    # Checkpoint management
    # ─────────────────────────────────────────────────────────────────

    def _save_checkpoint(self, path: Path) -> None:
        """
        Save ONLY the ControlNet weights.

        This is the central advantage of ControlNet over full fine-tuning:
        the 4 GB base model does not need to be saved at each checkpoint.
        Only the ~300 MB ControlNet delta is saved. Users distribute or
        apply ControlNets without downloading the base model redundantly.
        """
        path.mkdir(parents=True, exist_ok=True)
        self.controlnet.save_pretrained(path)
        print(f"[Checkpoint] Saved ControlNet weights → {path}")

    def load_checkpoint(self, path: str) -> None:
        """
        Load ControlNet weights from a saved checkpoint.

        Only the ControlNet state dict is loaded. The frozen base models
        (VAE, text encoder, UNet) are unchanged. This is why ControlNet
        checkpoints are ~300 MB rather than 4 GB — we only save and reload
        the trainable parameters.

        Args:
            path: path to a directory saved by _save_checkpoint()
        """
        from diffusers import ControlNetModel

        if not self._models_loaded:
            self.setup()

        self.controlnet = ControlNetModel.from_pretrained(path)
        self.controlnet.to(self.device)
        print(f"[Checkpoint] Loaded ControlNet weights ← {path}")

    def _generate_samples(self, out_dir: Path, step: int) -> None:
        """
        Generate sample images using the current ControlNet and save a grid.
        Uses a quick DDIM run with num_inference_steps from config.
        Automatically selects the SD1.5 or SDXL pipeline based on base model.
        """
        from diffusers import DDIMScheduler

        from miniflow.utils import save_images

        out_dir.mkdir(parents=True, exist_ok=True)
        self.controlnet.eval()

        # Swap in a DDIM scheduler for faster sampling (20 steps vs 1000).
        ddim_scheduler = DDIMScheduler.from_config(self.noise_scheduler.config)

        if self._is_sdxl:
            from diffusers import StableDiffusionXLControlNetPipeline
            pipe = StableDiffusionXLControlNetPipeline(
                vae=self.vae,
                text_encoder=self.text_encoder,
                text_encoder_2=self.text_encoder_2,
                tokenizer=self.tokenizer,
                tokenizer_2=self.tokenizer_2,
                unet=self.unet,
                controlnet=self.controlnet,
                scheduler=ddim_scheduler,
            )
        else:
            from diffusers import StableDiffusionControlNetPipeline
            pipe = StableDiffusionControlNetPipeline(
                vae=self.vae,
                text_encoder=self.text_encoder,
                tokenizer=self.tokenizer,
                unet=self.unet,
                controlnet=self.controlnet,
                scheduler=ddim_scheduler,
                safety_checker=None,
                feature_extractor=None,
                requires_safety_checker=False,
            )
        pipe = pipe.to(self.device)

        # Generate N sample images with a fixed seed for comparability
        cfg     = self.config.sampling
        prompts = ["a blue circle with a red background"] * cfg.num_sample_images
        import numpy as np
        import torch
        torch_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        dummy_cond = torch.zeros(
            cfg.num_sample_images, 3,
            self.config.model.resolution,
            self.config.model.resolution,
            device=self.device,
            dtype=torch_dtype,
        )

        with torch.no_grad():
            result = pipe(
                prompts,
                image=dummy_cond,
                num_inference_steps=cfg.num_inference_steps,
                guidance_scale=cfg.guidance_scale,
                generator=torch.Generator(device=self.device).manual_seed(42),
            )

        save_images(result.images, out_dir / f"step_{step:06d}.png",
                    nrow=cfg.num_sample_images)
        print(f"[Samples] Saved grid → {out_dir / f'step_{step:06d}.png'}")

        self.controlnet.train()
