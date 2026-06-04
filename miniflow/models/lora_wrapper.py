"""
LoRA (Low-Rank Adaptation) wrapper for ControlNet fine-tuning.
Based on: Hu et al. "LoRA: Low-Rank Adaptation of Large Language Models" (2022)

CORE INSIGHT:
When we fine-tune a large model, the weight updates ΔW tend to have low
intrinsic rank — the "important" changes live in a small subspace of the
full parameter space. LoRA exploits this by constraining every weight update
to be a rank-r matrix:

    ΔW = B @ A,   where A ∈ R^(r×k), B ∈ R^(d×r), r << min(d, k)

Instead of updating a d×k weight matrix directly (d*k parameters), we
maintain A and B whose combined parameter count is r*(d+k). For a typical
attention projection of 768×768 with rank=16:
    Original: 768 * 768 = 589,824 params
    LoRA:     16 * (768 + 768) = 24,576 params   (24× compression)

This file has no dependency on diffusers or transformers at import time.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# LoRALinear: the fundamental building block
# =============================================================================

class LoRALinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that adds a LoRA branch.

    The forward pass computes:
        y = W·x  +  (α/r) · B·(A·x)
           ↑            ↑
        frozen        trainable

    ZERO-INIT PROPERTY:
    B is initialized to zero. At step 0, the LoRA branch contributes
    exactly 0.0 to the output — the wrapped model starts as an exact
    copy of the base model. As training proceeds, B and A gradually
    diverge from zero, learning the task-specific update.
    Without zero-init, the random initial ΔW would corrupt the model's
    carefully learned representations before a single gradient step.

    SCALE FACTOR (α/r):
    When α == r, the scale is 1.0 and LoRA behaves like a standard
    rank-r update. Setting α > r amplifies the LoRA contribution,
    useful when the task is far from the base distribution. Setting α < r
    acts as regularization. The most common convention (from the original
    paper) is α = r or α = 2r.
    """

    def __init__(self, linear: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()

        in_features  = linear.in_features
        out_features = linear.out_features

        # Freeze the original weight — it is NEVER updated during LoRA training
        self.linear = linear
        self.linear.weight.requires_grad_(False)
        if self.linear.bias is not None:
            self.linear.bias.requires_grad_(False)

        # A: rank × in_features, initialized with small Gaussian noise
        # The non-zero init of A ensures the gradient flows through A
        # immediately (if A were zero, B's gradient would also be zero
        # via the chain rule, and neither matrix would learn).
        self.lora_A = nn.Parameter(
            torch.randn(rank, in_features) * 0.01
        )

        # B: out_features × rank, zero-initialized
        # Zero B → zero initial output change → stable training start
        self.lora_B = nn.Parameter(
            torch.zeros(out_features, rank)
        )

        self.rank  = rank
        self.scale = alpha / rank  # pre-compute to avoid repeated division

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Original path (frozen, efficient — no autograd tracking)
        orig_out = self.linear(x)

        # LoRA path: x → (rank-dim) → (out_features)
        # F.linear(x, W) computes x @ W.T, so:
        #   F.linear(x, lora_A)     → x @ A.T  shape (..., rank)
        #   F.linear(..., lora_B)   → (·) @ B.T shape (..., out_features)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B)

        return orig_out + self.scale * lora_out

    @property
    def original_param_count(self) -> int:
        return self.linear.weight.numel()

    @property
    def lora_param_count(self) -> int:
        return self.lora_A.numel() + self.lora_B.numel()


# =============================================================================
# LoRAWrapper: injection, persistence, and merging
# =============================================================================

class LoRAWrapper:
    """
    Manages LoRA injection into a trained ControlNet checkpoint.

    Typical usage:
        wrapper = LoRAWrapper('outputs/controlnet_run1/checkpoint-5000', rank=16)
        wrapper.setup()                      # loads ControlNet + injects LoRA
        # ... training loop using wrapper.controlnet ...
        wrapper.save_lora_only('lora_my_style.pt')
    """

    # Attention and feed-forward layers in the SD UNet transformer blocks.
    # These are the layers LoRA targets in virtually every SD fine-tuning paper.
    # Cross-attention layers (to_k, to_v, to_q) are most important for style;
    # adding feed-forward layers (ff.net) captures more semantic content.
    DEFAULT_TARGET_MODULES: list[str] = [
        "to_q",
        "to_k",
        "to_v",
        "to_out.0",
        "proj_in",
        "proj_out",
        "ff.net.0.proj",
        "ff.net.2",
    ]

    def __init__(
        self,
        base_controlnet_path: str,
        rank: int = 16,
        alpha: float = 16.0,
        target_modules: list[str] | None = None,
    ) -> None:
        """
        Store config. No model loading at init time.

        Args:
            base_controlnet_path: path to a ControlNetModel saved directory
                                  (output of ControlNetTrainer._save_checkpoint)
            rank:   intrinsic rank r of each LoRA update matrix.
                    Lower → fewer params → less expressive but faster to train.
                    Common values: 4, 8, 16, 32. 16 is a strong default.
            alpha:  scaling factor numerator. Effective scale = alpha/rank.
                    Setting alpha=rank gives scale=1 (no extra amplification).
            target_modules: list of substrings; any nn.Linear whose dotted
                            name contains one of these is wrapped with LoRA.
                            None → use DEFAULT_TARGET_MODULES.
        """
        self.base_controlnet_path = base_controlnet_path
        self.rank           = rank
        self.alpha          = alpha
        self.target_modules = target_modules or self.DEFAULT_TARGET_MODULES

        self._is_setup = False
        self.controlnet = None  # set by setup()
        self.device     = None

    # ─────────────────────────────────────────────────────────────────
    # Setup: load model and inject LoRA
    # ─────────────────────────────────────────────────────────────────

    def setup(self, device: torch.device | None = None) -> None:
        """Load the base ControlNet and inject LoRA adapters into it."""
        if self._is_setup:
            return

        from diffusers import ControlNetModel
        from miniflow.utils import get_device

        self.device = device or get_device()

        self.controlnet = ControlNetModel.from_pretrained(self.base_controlnet_path)
        self.controlnet.to(self.device)

        self.inject_lora(self.controlnet)
        self._is_setup = True

    # ─────────────────────────────────────────────────────────────────
    # LoRA injection
    # ─────────────────────────────────────────────────────────────────

    def inject_lora(self, model: nn.Module) -> None:
        """
        Walk all named modules and replace eligible nn.Linear layers with
        LoRALinear. Modifies the model in-place.

        WHY THESE LAYERS:
        The transformer blocks in SD's UNet contain:
          • Self-attention: Q/K/V projections + output projection
          • Cross-attention: same, but K/V come from text embeddings
          • Feed-forward: two linear projections with GELU

        The attention projections carry the most "identity" information —
        fine-tuning them is what makes the model learn a new style or concept.
        Targeting only these (and ignoring convolutions) is what keeps LoRA
        parameters well below 1% of the total.

        Convolutional layers are intentionally NOT targeted. They encode
        low-level spatial features that are domain-invariant; modifying them
        risks disrupting the base model's perception of edges and textures.

        Args:
            model: any nn.Module (typically self.controlnet)
        """
        injected_count  = 0
        total_original  = 0
        total_lora      = 0

        # Collect (name, module) pairs first — modifying the tree during
        # iteration causes named_modules() to skip entries
        targets = [
            (name, module)
            for name, module in model.named_modules()
            if isinstance(module, nn.Linear)
            and any(t in name for t in self.target_modules)
        ]

        # Print table header
        col_w = 60
        print(f"\n{'─'*90}")
        print(f"  LoRA Injection Summary  (rank={self.rank}, α={self.alpha}, scale={self.alpha/self.rank:.2f})")
        print(f"{'─'*90}")
        print(f"  {'Layer name':<{col_w}} {'Original':>10}  {'LoRA':>8}  {'Ratio':>8}")
        print(f"{'─'*90}")

        for name, linear_module in targets:
            lora_linear = LoRALinear(linear_module, self.rank, self.alpha)
            self._replace_submodule(model, name, lora_linear)

            orig_p = lora_linear.original_param_count
            lora_p = lora_linear.lora_param_count
            ratio  = orig_p / lora_p

            total_original += orig_p
            total_lora     += lora_p
            injected_count += 1

            # Truncate long names for the table
            display_name = name if len(name) <= col_w else "…" + name[-(col_w-1):]
            print(f"  {display_name:<{col_w}} {orig_p:>10,}  {lora_p:>8,}  {ratio:>7.1f}×")

        print(f"{'─'*90}")
        print(f"  {'TOTAL':<{col_w}} {total_original:>10,}  {total_lora:>8,}  "
              f"{total_original/max(total_lora,1):>7.1f}×")
        print(f"  {injected_count} layers wrapped with LoRA")
        print(f"{'─'*90}\n")

    @staticmethod
    def _replace_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
        """Walk dotted_name down root's hierarchy and swap the leaf."""
        parts  = dotted_name.split(".")
        parent = root
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], new_module)

    # ─────────────────────────────────────────────────────────────────
    # Parameter accounting
    # ─────────────────────────────────────────────────────────────────

    def get_trainable_param_count(self) -> dict:
        """
        Return a dict summarising parameter counts.

        Expected for rank=16 on a ~360M-param ControlNet:
          trainable_pct ≈ 0.3–0.8%
        This is the key LoRA efficiency number — updating <1% of
        parameters to achieve meaningful style/concept transfer.
        """
        assert self._is_setup, "Call setup() before get_trainable_param_count()"

        total     = sum(p.numel() for p in self.controlnet.parameters())
        trainable = sum(p.numel() for p in self.controlnet.parameters() if p.requires_grad)
        frozen    = total - trainable

        return {
            "total":          total,
            "frozen":         frozen,
            "trainable":      trainable,
            "trainable_pct":  100.0 * trainable / total,
        }

    # ─────────────────────────────────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────────────────────────────────

    def save_lora_only(self, path: str) -> None:
        """
        Save ONLY the LoRA A and B matrices — not the base model weights.

        FILE SIZE COMPARISON (rank=16, SD1.5 ControlNet):
          Full ControlNet checkpoint: ~300 MB
          LoRA-only save:             ~2–8 MB
          Compression ratio:          ~40–150×

        This is the practical killer feature of LoRA: you can share a style
        or concept as a ~5 MB file that anyone with the base SD model can apply.
        The entire community of LoRA files on CivitAI uses this exact format.

        The save file also includes rank and alpha so that the exact scale
        factor can be reconstructed when loading without needing to remember
        the training hyperparameters.

        Args:
            path: file path ending in .pt or .safetensors
        """
        assert self._is_setup, "Call setup() before save_lora_only()"

        # Extract only the LoRA parameters from the full state dict
        lora_state = {
            k: v.cpu()
            for k, v in self.controlnet.state_dict().items()
            if "lora_A" in k or "lora_B" in k
        }

        if not lora_state:
            raise RuntimeError(
                "No LoRA parameters found. Did you call inject_lora()?"
            )

        payload = {
            "lora_state_dict": lora_state,
            "rank":  self.rank,
            "alpha": self.alpha,
            "target_modules": self.target_modules,
        }

        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, save_path)

        size_mb = save_path.stat().st_size / (1024 ** 2)
        print(f"[LoRA] Saved {len(lora_state)} tensors → {save_path}  ({size_mb:.2f} MB)")

    def load_lora_weights(self, path: str) -> None:
        """
        Load LoRA weights into the already-injected model.

        Performs strict key verification:
          1. All saved keys must exist in the current model (no unexpected keys)
          2. All current LoRA keys must appear in the save file (no missing keys)
        This catches silent failures from rank mismatches or wrong base models.

        Args:
            path: path previously saved by save_lora_only()
        """
        assert self._is_setup, "Call setup() before load_lora_weights()"

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        loaded_state = checkpoint["lora_state_dict"]
        loaded_rank  = checkpoint.get("rank", self.rank)

        if loaded_rank != self.rank:
            raise ValueError(
                f"Rank mismatch: checkpoint rank={loaded_rank}, "
                f"current model rank={self.rank}. Re-inject LoRA with matching rank."
            )

        current_state = self.controlnet.state_dict()
        current_lora_keys = {k for k in current_state if "lora_A" in k or "lora_B" in k}
        loaded_keys       = set(loaded_state.keys())

        missing    = current_lora_keys - loaded_keys
        unexpected = loaded_keys - current_lora_keys

        if missing:
            raise KeyError(f"Missing LoRA keys in checkpoint: {missing}")
        if unexpected:
            raise KeyError(f"Unexpected keys in checkpoint: {unexpected}")

        current_state.update(loaded_state)
        self.controlnet.load_state_dict(current_state, strict=False)

        size_mb = Path(path).stat().st_size / (1024 ** 2)
        print(f"[LoRA] Loaded {len(loaded_keys)} tensors ← {path}  ({size_mb:.2f} MB)")

    # ─────────────────────────────────────────────────────────────────
    # Merging
    # ─────────────────────────────────────────────────────────────────

    def merge_lora_into_base(self) -> None:
        """
        Permanently bake LoRA into the base weights.

        MATH:
            W_merged = W_original + (α/r) · B @ A

        After merging:
          ✓ No inference overhead — the forward pass is a single matrix multiply
          ✓ The model can be used with any inference stack that expects a normal model
          ✗ Cannot adjust LoRA scale at inference time
          ✗ Cannot separate the LoRA contribution afterward

        When to use: production deployment where you want maximum inference speed
        and do not need to A/B test different LoRA strengths.
        When NOT to use: during training, or if you want to keep the LoRA
        composable with other adapters.
        """
        assert self._is_setup, "Call setup() before merge_lora_into_base()"

        merged_count = 0

        # Collect LoRALinear modules and their names before modifying the tree
        to_merge = [
            (name, module)
            for name, module in self.controlnet.named_modules()
            if isinstance(module, LoRALinear)
        ]

        for name, lora_module in to_merge:
            # W_merged = W + scale * B @ A
            with torch.no_grad():
                delta_W = lora_module.scale * (lora_module.lora_B @ lora_module.lora_A)
                merged_weight = lora_module.linear.weight.data + delta_W

            # Build a fresh nn.Linear with merged weights
            has_bias   = lora_module.linear.bias is not None
            merged_lin = nn.Linear(
                lora_module.linear.in_features,
                lora_module.linear.out_features,
                bias=has_bias,
            )
            merged_lin.weight.data = merged_weight
            if has_bias:
                merged_lin.bias.data = lora_module.linear.bias.data.clone()

            self._replace_submodule(self.controlnet, name, merged_lin)
            merged_count += 1

        print(f"[LoRA] Merged {merged_count} LoRA adapters into base weights. "
              "LoRA matrices have been discarded.")
