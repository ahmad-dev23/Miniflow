"""
Evaluation entry point.

Loads a trained ControlNet checkpoint, generates N images on the test set,
computes FID / CLIP Score / Conditioning Adherence, and prints a results table.

Usage:
    # Single checkpoint
    python scripts/eval.py \\
        --checkpoint outputs/controlnet_run1/checkpoint-5000 \\
        --real_dir   data/fill50k_test_images \\
        --n_samples  100

    # Compare multiple checkpoints
    python scripts/eval.py \\
        --checkpoint outputs/controlnet_run1/checkpoint-3000 \\
                     outputs/controlnet_run1/checkpoint-5000 \\
                     outputs/lora_run/lora_weights.pt \\
        --real_dir   data/fill50k_test_images \\
        --n_samples  100

Results are saved to outputs/eval/<checkpoint_name>/eval_results.json
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from PIL import Image


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate ControlNet checkpoints")
    p.add_argument("--checkpoint", nargs="+", required=True,
                   help="One or more checkpoint directory paths to evaluate")
    p.add_argument("--real_dir", type=str, required=True,
                   help="Directory of real reference images for FID")
    p.add_argument("--n_samples", type=int, default=100,
                   help="Number of test images to generate per checkpoint (default 100)")
    p.add_argument("--conditioning_type", type=str, default="canny",
                   choices=["canny", "hed", "depth"])
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--num_inference_steps", type=int, default=20)
    p.add_argument("--output_dir", type=str, default="outputs/eval")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_pipeline(checkpoint_path: str, device: torch.device):
    """
    Build a StableDiffusionControlNetPipeline from a saved checkpoint.
    Handles both full ControlNet checkpoints and LoRA weight files (.pt).
    """
    from diffusers import (
        AutoencoderKL, ControlNetModel, DDIMScheduler,
        StableDiffusionControlNetPipeline, UNet2DConditionModel,
    )
    from transformers import CLIPTextModel, CLIPTokenizer

    from miniflow.models.lora_wrapper import LoRAWrapper

    base_path = "runwayml/stable-diffusion-v1-5"
    ckpt      = Path(checkpoint_path)

    # Determine checkpoint type: LoRA .pt file or full ControlNet directory
    if ckpt.suffix == ".pt":
        # LoRA weights — need a base ControlNet to inject into
        # Expect a companion checkpoint directory at the same level
        base_cn_dir = ckpt.parent / "base_controlnet"
        if not base_cn_dir.exists():
            raise FileNotFoundError(
                f"LoRA checkpoint requires a base ControlNet at {base_cn_dir}. "
                "Run finetune_lora.py with --output_dir pointing to a directory "
                "that also contains the base ControlNet."
            )
        wrapper = LoRAWrapper(str(base_cn_dir), rank=16, alpha=16.0)
        wrapper.setup(device=device)
        wrapper.load_lora_weights(str(ckpt))
        controlnet = wrapper.controlnet
    else:
        controlnet = ControlNetModel.from_pretrained(checkpoint_path).to(device)

    vae          = AutoencoderKL.from_pretrained(base_path, subfolder="vae").to(device)
    text_encoder = CLIPTextModel.from_pretrained(base_path, subfolder="text_encoder").to(device)
    tokenizer    = CLIPTokenizer.from_pretrained(base_path, subfolder="tokenizer")
    unet         = UNet2DConditionModel.from_pretrained(base_path, subfolder="unet").to(device)
    scheduler    = DDIMScheduler.from_pretrained(base_path, subfolder="scheduler")

    pipe = StableDiffusionControlNetPipeline(
        vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
        unet=unet, controlnet=controlnet, scheduler=scheduler,
        safety_checker=None, feature_extractor=None, requires_safety_checker=False,
    )
    return pipe.to(device)


def generate_images(
    pipe,
    test_items: list,
    n_samples: int,
    guidance_scale: float,
    num_inference_steps: int,
    generated_dir: Path,
    seed: int,
    device: torch.device,
) -> tuple[list, list, list]:
    """
    Generate n_samples images and save them to generated_dir.

    Returns:
        (prompts, conditioning_images, generated_images)
    """
    from tqdm import tqdm

    generated_dir.mkdir(parents=True, exist_ok=True)
    prompts, cond_imgs, gen_imgs = [], [], []

    items = test_items[:n_samples]
    gen   = torch.Generator(device=device).manual_seed(seed)

    for i, item in enumerate(tqdm(items, desc="Generating")):
        prompt       = item["prompt"]
        cond_tensor  = item["conditioning_image"].unsqueeze(0).to(device)  # (1,3,H,W)

        with torch.no_grad():
            result = pipe(
                prompt,
                image=cond_tensor,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=gen,
            )

        gen_img  = result.images[0]
        cond_img = Image.fromarray(
            ((cond_tensor.squeeze(0).cpu().permute(1, 2, 0).numpy() + 1.0) * 127.5)
            .clip(0, 255).astype("uint8")
        )

        gen_img.save(generated_dir / f"{i:04d}.png")

        prompts.append(prompt)
        cond_imgs.append(cond_img)
        gen_imgs.append(gen_img)

    return prompts, cond_imgs, gen_imgs


def evaluate_checkpoint(
    checkpoint_path: str,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    from miniflow.data.dataset import Fill50kDataset
    from miniflow.evaluation.metrics import run_full_evaluation
    from miniflow.utils import seed_everything

    seed_everything(args.seed)

    ckpt_name = Path(checkpoint_path).name
    out_dir   = Path(args.output_dir) / ckpt_name
    gen_dir   = out_dir / "generated_images"

    print(f"\n{'='*60}")
    print(f"  Evaluating: {ckpt_name}")
    print(f"{'='*60}")

    # Load pipeline
    pipe = load_pipeline(checkpoint_path, device)

    # Test dataset
    test_ds = Fill50kDataset(
        split="test",
        conditioning_type=args.conditioning_type,
        max_samples=args.n_samples,
    )

    # Generate images
    prompts, cond_imgs, gen_imgs = generate_images(
        pipe,
        list(test_ds),
        n_samples=args.n_samples,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.num_inference_steps,
        generated_dir=gen_dir,
        seed=args.seed,
        device=device,
    )

    # Run all three metrics
    results = run_full_evaluation(
        real_dir=args.real_dir,
        generated_dir=str(gen_dir),
        prompts=prompts,
        conditioning_images=cond_imgs,
        generated_images=gen_imgs,
        output_dir=str(out_dir),
        conditioning_type=args.conditioning_type,
        device=str(device),
    )

    results["checkpoint"] = checkpoint_path
    return results


def print_comparison_table(all_results: list[dict]) -> None:
    """Print a comparison table when multiple checkpoints were evaluated."""
    if len(all_results) < 2:
        return

    print("\n" + "=" * 80)
    print("  Multi-checkpoint Comparison")
    print("=" * 80)
    print(f"  {'Checkpoint':<35}  {'FID↓':>8}  {'CLIP↑':>8}  {'Adhere↑':>8}")
    print("─" * 80)
    for r in all_results:
        name = Path(r["checkpoint"]).name[:35]
        print(f"  {name:<35}  {r['fid']:>8.2f}  {r['clip_score']:>8.4f}  "
              f"{r['conditioning_adherence']:>8.4f}")
    print("=" * 80 + "\n")


def main() -> None:
    from miniflow.utils import get_device

    args   = parse_args()
    device = get_device()

    all_results = []
    for ckpt in args.checkpoint:
        result = evaluate_checkpoint(ckpt, args, device)
        all_results.append(result)

    if len(all_results) > 1:
        print_comparison_table(all_results)

    # Save combined results
    import json
    combined_path = Path(args.output_dir) / "all_results.json"
    combined_path.parent.mkdir(parents=True, exist_ok=True)
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Combined results saved → {combined_path}")


if __name__ == "__main__":
    main()
