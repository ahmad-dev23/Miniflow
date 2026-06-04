"""
LoRA fine-tuning entry point.

Loads a trained ControlNet checkpoint, injects LoRA adapters, fine-tunes
on a target concept or style, and saves the minimal LoRA delta file.

Usage:
    python scripts/finetune_lora.py \\
        --controlnet_path outputs/run1/checkpoint-5000 \\
        --base_model stabilityai/stable-diffusion-xl-base-1.0 \\
        --image_dir data/my_style \\
        --conditioning_type canny \\
        --rank 16 \\
        --steps 2000 \\
        --output_dir outputs/lora_my_style
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from tqdm import tqdm

from miniflow.models.lora_wrapper import LoRAWrapper
from miniflow.utils import get_device, save_images, seed_everything


def _is_sdxl(model_id: str) -> bool:
    name = model_id.lower()
    return "xl" in name or "sdxl" in name


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoRA fine-tuning for ControlNet")
    p.add_argument("--controlnet_path", type=str, required=True,
                   help="Path to a trained ControlNet checkpoint directory")
    p.add_argument("--base_model", type=str,
                   default="stabilityai/stable-diffusion-xl-base-1.0",
                   help="HuggingFace base model ID — must match the model used during ControlNet training")
    p.add_argument("--image_dir", type=str, default=None,
                   help="Local image folder. If None, uses fill50k.")
    p.add_argument("--conditioning_type", type=str, default="canny",
                   choices=["canny", "hed", "depth"])
    p.add_argument("--rank",  type=int,   default=16)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--steps", type=int,   default=2000)
    p.add_argument("--lr",    type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--resolution",  type=int, default=1024,
                   help="Image resolution. Use 512 if VRAM < 24 GB.")
    p.add_argument("--output_dir", type=str, default="outputs/lora_run")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_comparison", action="store_true")
    return p.parse_args()


def build_dataloader(args):
    from torch.utils.data import DataLoader
    if args.image_dir:
        from miniflow.data.dataset import LocalImageDataset
        dataset = LocalImageDataset(
            image_dir=args.image_dir,
            conditioning_type=args.conditioning_type,
            target_size=args.resolution,
        )
    else:
        from miniflow.data.dataset import Fill50kDataset
        dataset = Fill50kDataset(
            split="train",
            conditioning_type=args.conditioning_type,
            target_size=args.resolution,
            max_samples=min(args.steps * args.batch_size, 5000),
        )
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                      num_workers=2, drop_last=True)


def generate_comparison(
    wrapper: LoRAWrapper,
    base_path: str,
    resolution: int,
    out_dir: Path,
    prompt: str = "a blue circle with a red background",
    n_samples: int = 4,
) -> None:
    """
    Generate before/after comparison grid by temporarily zeroing LoRA B matrices.
    Supports both SD1.5 and SDXL pipelines.
    """
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    from miniflow.models.lora_wrapper import LoRALinear

    device = wrapper.device
    is_xl  = _is_sdxl(base_path)

    vae          = AutoencoderKL.from_pretrained(base_path, subfolder="vae").to(device)
    tokenizer    = CLIPTokenizer.from_pretrained(base_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base_path, subfolder="text_encoder").to(device)
    unet         = UNet2DConditionModel.from_pretrained(base_path, subfolder="unet").to(device)
    scheduler    = DDIMScheduler.from_pretrained(base_path, subfolder="scheduler")

    if is_xl:
        from diffusers import StableDiffusionXLControlNetPipeline
        from transformers import CLIPTextModelWithProjection
        tokenizer_2    = CLIPTokenizer.from_pretrained(base_path, subfolder="tokenizer_2")
        text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
            base_path, subfolder="text_encoder_2"
        ).to(device)
        def make_pipe():
            return StableDiffusionXLControlNetPipeline(
                vae=vae, text_encoder=text_encoder, text_encoder_2=text_encoder_2,
                tokenizer=tokenizer, tokenizer_2=tokenizer_2,
                unet=unet, controlnet=wrapper.controlnet, scheduler=scheduler,
            ).to(device)
    else:
        from diffusers import StableDiffusionControlNetPipeline
        def make_pipe():
            return StableDiffusionControlNetPipeline(
                vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
                unet=unet, controlnet=wrapper.controlnet, scheduler=scheduler,
                safety_checker=None, feature_extractor=None,
                requires_safety_checker=False,
            ).to(device)

    dummy_cond = torch.zeros(n_samples, 3, resolution, resolution, device=device)
    prompts    = [prompt] * n_samples

    # ── Snapshot B matrices, then zero them (disable LoRA) ─────────────
    lora_modules = [(n, m) for n, m in wrapper.controlnet.named_modules()
                    if isinstance(m, LoRALinear)]
    b_snapshots  = {n: m.lora_B.data.clone() for n, m in lora_modules}
    for _, module in lora_modules:
        module.lora_B.data.zero_()

    pipe = make_pipe()
    gen  = torch.Generator(device=device).manual_seed(0)
    with torch.no_grad():
        base_images = pipe(prompts, image=dummy_cond, num_inference_steps=20,
                           guidance_scale=7.5, generator=gen).images

    # ── Restore B matrices (re-enable LoRA) ─────────────────────────────
    for name, module in lora_modules:
        module.lora_B.data = b_snapshots[name].to(device)

    gen = torch.Generator(device=device).manual_seed(0)
    with torch.no_grad():
        lora_images = pipe(prompts, image=dummy_cond, num_inference_steps=20,
                           guidance_scale=7.5, generator=gen).images

    interleaved = [img for pair in zip(base_images, lora_images) for img in pair]
    out_dir.mkdir(parents=True, exist_ok=True)
    save_images(interleaved, out_dir / "comparison_base_vs_lora.png", nrow=2)
    print(f"[Comparison] Saved → {out_dir}/comparison_base_vs_lora.png")
    print("  Left column: base ControlNet | Right column: LoRA-tuned")


def print_size_comparison(controlnet_path: str, lora_path: str) -> None:
    def dir_size_mb(p: str) -> float:
        return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) / (1024 ** 2)
    lora_mb       = Path(lora_path).stat().st_size / (1024 ** 2)
    controlnet_mb = dir_size_mb(controlnet_path)
    print("\n" + "─" * 50)
    print(f"  Full ControlNet checkpoint : {controlnet_mb:>8.1f} MB")
    print(f"  LoRA delta only            : {lora_mb:>8.2f} MB")
    print(f"  Compression ratio          : {controlnet_mb/max(lora_mb,0.01):>7.0f}×")
    print("─" * 50 + "\n")


def main() -> None:
    args      = parse_args()
    device    = get_device()
    is_xl     = _is_sdxl(args.base_model)
    seed_everything(args.seed)

    out_dir   = Path(args.output_dir)
    lora_path = out_dir / "lora_weights.pt"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nBase model : {args.base_model}  ({'SDXL' if is_xl else 'SD1.5'})")

    # ── 1. Build LoRAWrapper and inject into the trained ControlNet ───────
    wrapper = LoRAWrapper(
        base_controlnet_path=args.controlnet_path,
        rank=args.rank, alpha=args.alpha,
    )
    wrapper.setup(device=device)
    stats = wrapper.get_trainable_param_count()
    print(f"Trainable: {stats['trainable']:,}  ({stats['trainable_pct']:.3f}% of total)\n")

    # ── 2. Build dataloader ───────────────────────────────────────────────
    loader = build_dataloader(args)

    # ── 3. Load frozen base components ───────────────────────────────────
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    base_path = args.base_model
    vae           = AutoencoderKL.from_pretrained(base_path, subfolder="vae").to(device)
    vae.requires_grad_(False)
    tokenizer     = CLIPTokenizer.from_pretrained(base_path, subfolder="tokenizer")
    text_encoder  = CLIPTextModel.from_pretrained(base_path, subfolder="text_encoder").to(device)
    text_encoder.requires_grad_(False)
    unet          = UNet2DConditionModel.from_pretrained(base_path, subfolder="unet").to(device)
    unet.requires_grad_(False)
    scheduler     = DDPMScheduler.from_pretrained(base_path, subfolder="scheduler")

    # SDXL: second text encoder (CLIP-G)
    tokenizer_2 = text_encoder_2 = None
    if is_xl:
        from transformers import CLIPTextModelWithProjection
        tokenizer_2    = CLIPTokenizer.from_pretrained(base_path, subfolder="tokenizer_2")
        text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
            base_path, subfolder="text_encoder_2"
        ).to(device)
        text_encoder_2.requires_grad_(False)

    # ── 4. Optimizer — only LoRA A/B matrices ────────────────────────────
    optimizer = torch.optim.AdamW(
        [p for p in wrapper.controlnet.parameters() if p.requires_grad],
        lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01,
    )

    # ── 5. Training loop ──────────────────────────────────────────────────
    res = args.resolution
    wrapper.controlnet.train()
    global_step = 0
    pbar = tqdm(total=args.steps, desc=f"LoRA fine-tuning (rank={args.rank})")

    try:
        while global_step < args.steps:
            for batch in loader:
                if global_step >= args.steps:
                    break

                pixel_values      = batch["pixel_values"].to(device)
                conditioning_imgs = batch["conditioning_image"].to(device)
                prompts           = batch["prompt"]
                B                 = pixel_values.shape[0]

                # Encode to latents
                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor

                timesteps     = torch.randint(0, scheduler.config.num_train_timesteps,
                                              (B,), device=device)
                noise         = torch.randn_like(latents)
                noisy_latents = scheduler.add_noise(latents, noise, timesteps)

                # Text encoding — dual encoder for SDXL
                with torch.no_grad():
                    def _tok(tok, enc, prompts):
                        ids = tok(prompts, padding="max_length",
                                  max_length=tok.model_max_length,
                                  truncation=True, return_tensors="pt").input_ids.to(device)
                        out = enc(ids, output_hidden_states=True)
                        hidden = out.hidden_states[-2]
                        pooled = out.text_embeds if hasattr(out, "text_embeds") else None
                        return hidden, pooled

                    hidden_1, _       = _tok(tokenizer, text_encoder, prompts)
                    if is_xl:
                        hidden_2, pooled_2 = _tok(tokenizer_2, text_encoder_2, prompts)
                        text_embeds = torch.cat([hidden_1, hidden_2], dim=-1)
                    else:
                        text_embeds = hidden_1
                        pooled_2    = None

                # SDXL extra conditioning
                if is_xl:
                    time_ids = torch.tensor(
                        [res, res, 0, 0, res, res], dtype=torch.float32, device=device
                    ).unsqueeze(0).repeat(B, 1)
                    added_cond_kwargs = {"text_embeds": pooled_2, "time_ids": time_ids}
                else:
                    added_cond_kwargs = {}

                # ControlNet forward (LoRA adapters in gradient path)
                down_res, mid_res = wrapper.controlnet(
                    noisy_latents, timesteps,
                    encoder_hidden_states=text_embeds,
                    controlnet_cond=conditioning_imgs,
                    added_cond_kwargs=added_cond_kwargs if is_xl else None,
                    return_dict=False,
                )

                # Frozen UNet forward
                with torch.no_grad():
                    model_pred = unet(
                        noisy_latents, timesteps,
                        encoder_hidden_states=text_embeds,
                        down_block_additional_residuals=down_res,
                        mid_block_additional_residual=mid_res,
                        added_cond_kwargs=added_cond_kwargs if is_xl else None,
                        return_dict=False,
                    )[0]

                loss = torch.nn.functional.mse_loss(model_pred.float(), noise.float())
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(wrapper.controlnet.parameters(), max_norm=1.0)
                optimizer.step()

                global_step += 1
                pbar.update(1)
                pbar.set_postfix(loss=f"{loss.item():.4f}")

    except KeyboardInterrupt:
        print("\n[Interrupted] Saving LoRA weights before exit…")

    pbar.close()

    # ── 6. Save LoRA weights ──────────────────────────────────────────────
    wrapper.save_lora_only(lora_path)
    print_size_comparison(args.controlnet_path, lora_path)

    # ── 7. Optional before/after comparison ──────────────────────────────
    if args.save_comparison:
        generate_comparison(wrapper, base_path, res, out_dir)


if __name__ == "__main__":
    main()
