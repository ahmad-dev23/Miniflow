"""
BaseTrainer: shared infrastructure for ControlNet and LoRA training loops.

ControlNetTrainer (controlnet_wrapper.py) and any future trainers can
inherit from or delegate to this class for device management, mixed
precision, gradient accumulation, and checkpoint bookkeeping.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import torch
import torch.nn as nn


class BaseTrainer:
    """
    Minimal training infrastructure shared across all miniflow trainers.

    Subclasses must implement:
        setup()          — load models, build optimizer
        training_step()  — compute loss for one batch, return dict with 'loss'
    """

    def __init__(self, config) -> None:
        self.config   = config
        self.device   = None
        self.optimizer: torch.optim.Optimizer | None = None
        self._step    = 0

    # ─────────────────────────────────────────────────────────────────
    # Hooks — override in subclasses
    # ─────────────────────────────────────────────────────────────────

    def setup(self) -> None:
        raise NotImplementedError("Subclasses must implement setup()")

    def training_step(self, batch: dict) -> dict:
        raise NotImplementedError("Subclasses must implement training_step()")

    # ─────────────────────────────────────────────────────────────────
    # Mixed precision
    # ─────────────────────────────────────────────────────────────────

    @contextmanager
    def autocast_ctx(self) -> Iterator[None]:
        """
        Yields a torch.autocast context appropriate for the current device.

        On CUDA with fp16 config: enables half-precision forward passes,
        reducing memory and improving throughput (Tensor Core utilization).
        On MPS and CPU: falls back to float32 silently — autocast on MPS
        has limited operator support and is not yet stable.
        """
        cfg = getattr(self.config, "training", self.config)
        use_amp = (
            self.device is not None
            and self.device.type == "cuda"
            and getattr(cfg, "mixed_precision", "no") != "no"
        )
        dtype = torch.float16 if getattr(cfg, "mixed_precision", "no") == "fp16" else torch.bfloat16

        if use_amp:
            with torch.autocast(device_type="cuda", dtype=dtype):
                yield
        else:
            yield  # no-op on MPS/CPU

    # ─────────────────────────────────────────────────────────────────
    # Gradient utilities
    # ─────────────────────────────────────────────────────────────────

    def clip_gradients(self, parameters, max_norm: float = 1.0) -> float:
        """
        Clip gradient norms and return the pre-clip global norm.

        Gradient clipping prevents the 'exploding gradient' problem common
        early in ControlNet training when the zero-conv layers start
        producing large outputs after the first few hundred steps. A norm
        above ~5 usually indicates the training is about to diverge.
        """
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm=max_norm).item()

    def scale_loss(self, loss: torch.Tensor, scaler: torch.cuda.amp.GradScaler | None):
        """Backward pass — handles GradScaler if AMP is active."""
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

    def optimizer_step(self, scaler: torch.cuda.amp.GradScaler | None) -> None:
        """Update weights — unscales first if AMP scaler is active."""
        if scaler is not None:
            scaler.step(self.optimizer)
            scaler.update()
        else:
            self.optimizer.step()

    # ─────────────────────────────────────────────────────────────────
    # Checkpoint helpers
    # ─────────────────────────────────────────────────────────────────

    def save_checkpoint(self, path: str | Path, model: nn.Module, **metadata) -> None:
        """
        Save model weights + training metadata to a directory.
        metadata can include step, loss, config, etc.
        """
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(p)
        if metadata:
            import json
            with open(p / "training_state.json", "w") as f:
                json.dump({k: str(v) for k, v in metadata.items()}, f, indent=2)
        print(f"[Checkpoint] → {p}")

    def load_checkpoint(self, path: str | Path, model_cls, **from_pretrained_kwargs) -> nn.Module:
        """Load a diffusers model from a saved checkpoint directory."""
        model = model_cls.from_pretrained(str(path), **from_pretrained_kwargs)
        print(f"[Checkpoint] ← {path}")
        return model

    # ─────────────────────────────────────────────────────────────────
    # LR scheduler builder
    # ─────────────────────────────────────────────────────────────────

    @staticmethod
    def build_lr_scheduler(
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        schedule: str = "cosine",
    ) -> torch.optim.lr_scheduler.LRScheduler:
        """
        Build a warmup → cosine decay LR schedule.

        Linear warmup is important for ControlNet: the zero-initialized
        layers have zero gradient at step 0, so a warmup period lets the
        optimizer calibrate adaptive moment estimates before the learning
        rate reaches its peak. Without warmup, the first non-zero ControlNet
        outputs can cause a large sudden loss spike.
        """
        from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

        warmup = LinearLR(optimizer, start_factor=1e-6, end_factor=1.0,
                          total_iters=warmup_steps)
        if schedule == "cosine":
            decay = CosineAnnealingLR(optimizer,
                                      T_max=max(total_steps - warmup_steps, 1),
                                      eta_min=1e-7)
        else:
            # Constant after warmup — useful for short fine-tuning runs
            decay = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)

        return SequentialLR(optimizer, schedulers=[warmup, decay],
                            milestones=[warmup_steps])

    # ─────────────────────────────────────────────────────────────────
    # Parameter summary
    # ─────────────────────────────────────────────────────────────────

    @staticmethod
    def count_parameters(modules: dict[str, nn.Module]) -> None:
        """
        Print a parameter count table for a dict of {name: module} pairs.
        """
        print(f"\n{'─'*56}")
        print(f"  {'Component':<18} {'Total':>12}  {'Trainable':>12}")
        print(f"{'─'*56}")
        grand_t, grand_tr = 0, 0
        for name, module in modules.items():
            t  = sum(p.numel() for p in module.parameters())
            tr = sum(p.numel() for p in module.parameters() if p.requires_grad)
            grand_t  += t
            grand_tr += tr
            tag = "TRAINABLE" if tr > 0 else "frozen"
            print(f"  {name:<18} {t/1e6:>10.1f}M  {tr/1e6:>10.1f}M  {tag}")
        print(f"{'─'*56}")
        pct = 100.0 * grand_tr / grand_t if grand_t > 0 else 0
        print(f"  {'TOTAL':<18} {grand_t/1e6:>10.1f}M  {grand_tr/1e6:>10.1f}M  ({pct:.1f}%)")
        print(f"{'─'*56}\n")
