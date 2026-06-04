"""
Inference and visualization script.

Modes:
  single   — generate N images from one checkpoint
  grid     — generate the 4-row final comparison grid for the portfolio
  fill     — fill README.md [PLACEHOLDER] markers from eval_results.json

Usage:
    # Quick sample
    python scripts/sample.py single \\
        --checkpoint outputs/run1/checkpoint-5000 \\
        --prompt "a blue circle on red background" \\
        --n 4

    # Phase 8 final comparison grid
    python scripts/sample.py grid \\
        --checkpoint outputs/run1/checkpoint-final \\
        --lora_path  outputs/lora_run/lora_weights.pt \\
        --n_cols 4 \\
        --output     outputs/final_comparison.png

    # Fill README from eval results
    python scripts/sample.py fill \\
        --eval_json  outputs/run1/eval_results.json \\
        --readme     README.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from PIL import Image

from miniflow.utils import get_device, save_images, seed_everything


# =============================================================================
# Pipeline loader (shared by all modes)
# =============================================================================

def load_pipeline(checkpoint_path: str, device: torch.device, lora_path: str | None = None):
    """
    Build a StableDiffusionControlNetPipeline from a checkpoint directory.
    Optionally loads and merges LoRA weights on top.
    """
    from diffusers import (
        AutoencoderKL,
        ControlNetModel,
        DDIMScheduler,
        StableDiffusionControlNetPipeline,
        UNet2DConditionModel,
    )
    from transformers import CLIPTextModel, CLIPTokenizer

    base = "runwayml/stable-diffusion-v1-5"

    controlnet = ControlNetModel.from_pretrained(checkpoint_path).to(device)

    if lora_path is not None:
        from miniflow.models.lora_wrapper import LoRAWrapper
        wrapper = LoRAWrapper(checkpoint_path, rank=16, alpha=16.0)
        wrapper.controlnet = controlnet
        wrapper.device     = device
        wrapper._is_setup  = True
        wrapper.inject_lora(controlnet)
        wrapper.load_lora_weights(lora_path)
        controlnet = wrapper.controlnet

    vae          = AutoencoderKL.from_pretrained(base, subfolder="vae").to(device)
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder").to(device)
    tokenizer    = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    unet         = UNet2DConditionModel.from_pretrained(base, subfolder="unet").to(device)
    scheduler    = DDIMScheduler.from_pretrained(base, subfolder="scheduler")

    pipe = StableDiffusionControlNetPipeline(
        vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
        unet=unet, controlnet=controlnet, scheduler=scheduler,
        safety_checker=None, feature_extractor=None, requires_safety_checker=False,
    )
    return pipe.to(device)


# =============================================================================
# Mode: single — generate N images
# =============================================================================

def cmd_single(args: argparse.Namespace) -> None:
    device = get_device()
    seed_everything(args.seed)

    pipe = load_pipeline(args.checkpoint, device)

    # Build a dummy conditioning signal if no image is provided
    cond = torch.zeros(1, 3, 512, 512, device=device)

    results = []
    for i in range(args.n):
        gen = torch.Generator(device=device).manual_seed(args.seed + i)
        with torch.no_grad():
            out = pipe(args.prompt, image=cond, num_inference_steps=args.steps,
                       guidance_scale=args.guidance_scale, generator=gen)
        results.append(out.images[0])

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_images(results, out_path, nrow=min(args.n, 4))
    print(f"Saved {args.n} samples → {out_path}")


# =============================================================================
# Mode: grid — 4-row comparison grid for the portfolio
# =============================================================================

def cmd_grid(args: argparse.Namespace) -> None:
    """
    Generate the Phase 8 comparison grid:

      Row 1: Canny edge conditioning images (structural input)
      Row 2: Base ControlNet outputs (no LoRA)
      Row 3: LoRA-tuned outputs (if --lora_path provided, else copies row 2)
      Row 4: Real reference images from the test set

    Each column is one test sample. n_cols controls how many columns.
    """
    from miniflow.data.dataset import Fill50kDataset
    from miniflow.data.preprocessing import extract_canny_edges

    device = get_device()
    seed_everything(args.seed)
    n = args.n_cols

    # ── Load test data ─────────────────────────────────────────────
    print("Loading test samples from fill50k…")
    test_ds = Fill50kDataset(
        split="test",
        conditioning_type=args.conditioning_type,
        max_samples=n,
    )
    items = [test_ds[i] for i in range(min(n, len(test_ds)))]

    def tensor_to_pil(t: torch.Tensor) -> Image.Image:
        arr = ((t.permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype("uint8")
        return Image.fromarray(arr)

    real_images = [tensor_to_pil(item["pixel_values"]) for item in items]
    cond_images = [tensor_to_pil(item["conditioning_image"]) for item in items]
    prompts     = [item["prompt"] for item in items]
    cond_tensor = torch.stack([item["conditioning_image"] for item in items]).to(device)

    # ── Base ControlNet pipeline ───────────────────────────────────
    print("Loading base ControlNet…")
    pipe_base = load_pipeline(args.checkpoint, device, lora_path=None)
    pipe_base.controlnet.eval()

    base_images = []
    for i in range(n):
        gen = torch.Generator(device=device).manual_seed(args.seed + i)
        with torch.no_grad():
            out = pipe_base(
                prompts[i], image=cond_tensor[i:i+1],
                num_inference_steps=args.steps,
                guidance_scale=args.guidance_scale, generator=gen,
            )
        base_images.append(out.images[0])

    # ── LoRA pipeline (or copy base if not provided) ───────────────
    if args.lora_path:
        print("Loading LoRA-tuned ControlNet…")
        pipe_lora = load_pipeline(args.checkpoint, device, lora_path=args.lora_path)
        pipe_lora.controlnet.eval()
        lora_images = []
        for i in range(n):
            gen = torch.Generator(device=device).manual_seed(args.seed + i)
            with torch.no_grad():
                out = pipe_lora(
                    prompts[i], image=cond_tensor[i:i+1],
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance_scale, generator=gen,
                )
            lora_images.append(out.images[0])
    else:
        print("No --lora_path provided; row 3 = row 2 (base ControlNet)")
        lora_images = base_images[:]

    # ── Assemble 4×n grid ─────────────────────────────────────────
    # Order: all of row 1, then all of row 2, ... (left-to-right, top-to-bottom)
    grid_images = cond_images + base_images + lora_images + real_images

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_images(grid_images, out_path, nrow=n)
    print(f"\nSaved 4×{n} comparison grid → {out_path}")
    print("  Row 1: Conditioning (edges)")
    print("  Row 2: Base ControlNet")
    print("  Row 3: LoRA-tuned ControlNet")
    print("  Row 4: Real reference images")


# =============================================================================
# Mode: fill — patch README.md with eval numbers
# =============================================================================

def cmd_fill(args: argparse.Namespace) -> None:
    """
    Replace [PLACEHOLDER] markers in README.md with values from eval_results.json.

    Supported markers (case-insensitive tag matching):
      [PLACEHOLDER:FID]           → fid score
      [PLACEHOLDER:CLIP]          → clip_score
      [PLACEHOLDER:ADHERENCE]     → conditioning_adherence
      [PLACEHOLDER:N_GENERATED]   → n_generated
      [PLACEHOLDER:HARDWARE]      → prompts user to fill manually
    """
    eval_path = Path(args.eval_json)
    readme_path = Path(args.readme)

    if not eval_path.exists():
        print(f"Error: eval_results.json not found at {eval_path}")
        sys.exit(1)
    if not readme_path.exists():
        print(f"Error: README not found at {readme_path}")
        sys.exit(1)

    with open(eval_path) as f:
        results = json.load(f)

    replacements = {
        r"\[PLACEHOLDER:FID\]":        f"{results.get('fid', 'N/A'):.2f}",
        r"\[PLACEHOLDER:CLIP\]":       f"{results.get('clip_score', 'N/A'):.4f}",
        r"\[PLACEHOLDER:ADHERENCE\]":  f"{results.get('conditioning_adherence', 'N/A'):.4f}",
        r"\[PLACEHOLDER:N_GENERATED\]": str(results.get("n_generated", "N/A")),
        r"\[PLACEHOLDER:COND_TYPE\]":  results.get("conditioning_type", "canny"),
    }

    content = readme_path.read_text()
    for pattern, value in replacements.items():
        content, n = re.subn(pattern, value, content, flags=re.IGNORECASE)
        if n:
            print(f"  Replaced {pattern} → {value!r}  ({n} occurrence{'s' if n>1 else ''})")

    readme_path.write_text(content)
    print(f"\nREADME updated: {readme_path}")
    print("Remaining [PLACEHOLDER] tags (need manual fill):")
    remaining = re.findall(r"\[PLACEHOLDER[^\]]*\]", content)
    for tag in remaining:
        print(f"  {tag}")


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="sample.py")
    sub  = root.add_subparsers(dest="cmd", required=True)

    # ── single ────────────────────────────────────────────────────
    p = sub.add_parser("single", help="Generate N images from a checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prompt",  default="a blue circle on a red background")
    p.add_argument("--n",       type=int,   default=4)
    p.add_argument("--steps",   type=int,   default=20)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--seed",    type=int,   default=42)
    p.add_argument("--output",  default="outputs/samples/sample.png")

    # ── grid ──────────────────────────────────────────────────────
    p = sub.add_parser("grid", help="4-row comparison grid")
    p.add_argument("--checkpoint",       required=True)
    p.add_argument("--lora_path",        default=None)
    p.add_argument("--conditioning_type", default="canny",
                   choices=["canny", "hed", "depth"])
    p.add_argument("--n_cols",  type=int,   default=4)
    p.add_argument("--steps",   type=int,   default=20)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--seed",    type=int,   default=42)
    p.add_argument("--output",  default="outputs/final_comparison.png")

    # ── fill ──────────────────────────────────────────────────────
    p = sub.add_parser("fill", help="Fill README placeholders from eval JSON")
    p.add_argument("--eval_json", required=True,
                   help="Path to eval_results.json")
    p.add_argument("--readme", default="README.md")

    return root


def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    dispatch = {"single": cmd_single, "grid": cmd_grid, "fill": cmd_fill}
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
