# MiniFlow — Complete Run Guide

Everything you need to go from a fresh GPU machine to a trained ControlNet with
evaluation results and a portfolio-ready comparison grid. Run the steps in order.

---

## Prerequisites (check before starting)

```bash
nvidia-smi          # must show your GPU and driver version
conda --version     # must be installed
git --version       # optional but useful
```

If `nvidia-smi` fails, install the NVIDIA driver for your GPU before continuing.

---

## Step 0 — Transfer and unzip

On the Mac, zip the project (excluding large outputs):
```bash
cd "/Users/alisultan/Desktop/Home/Analytico Solutions"
zip -r miniflow.zip Miniflow/ --exclude "*/outputs/*" --exclude "*/__pycache__/*"
```

Copy `miniflow.zip` to the PC, then on the PC:
```bash
unzip miniflow.zip
cd Miniflow
```

All remaining commands assume you are inside the `Miniflow/` directory.

---

## Step 1 — Create the conda environment

```bash
conda env create -f environment.yml
conda activate miniflow
```

**If xformers fails to install** (common CUDA version mismatch):
Open `environment.yml`, comment out the xformers line:
```yaml
# - xformers==0.0.23
```
Then re-run:
```bash
conda env create -f environment.yml --force
conda activate miniflow
```
xformers is optional — it saves ~30% VRAM but is not required for training.

**Verify the environment:**
```bash
python -c "import torch, diffusers, transformers, omegaconf, cv2; print('all packages ok')"
```

---

## Step 2 — Verify GPU

```bash
python -c "
import torch
print('CUDA available:', torch.cuda.is_available())
print('GPU name      :', torch.cuda.get_device_name(0))
print('VRAM          :', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), 'GB')
"
```

Expected output:
```
CUDA available: True
GPU name      : NVIDIA GeForce RTX XXXX
VRAM          : XX.X GB
```

**Pick your training resolution based on VRAM:**

| VRAM   | Recommended resolution |
|--------|------------------------|
| 16 GB  | 512                    |
| 24 GB  | 768 (or 512 to be safe)|
| 32 GB+ | 1024 (SDXL native)     |

Note your VRAM number — you will use it in Step 5.

---

## Step 3 — Quick data pipeline check (no GPU needed, ~1 min)

```bash
python miniflow/data/dataset.py
```

This streams 5 samples from fill50k without downloading the full dataset,
saves two images to `outputs/data_check/`, and prints:
```
Loading Fill50kDataset (max_samples=5, streaming)...
  Dataset length: 5
  pixel_values shape:       torch.Size([3, 512, 512])
  conditioning_image shape: torch.Size([3, 512, 512])
  pixel_values range:       [-1.00, 1.00]
  prompt: 'pale golden rod circle with a dark red interior'

  Saved target       → outputs/data_check/target.png
  Saved conditioning → outputs/data_check/conditioning.png

Data pipeline verified.
```

Open `outputs/data_check/target.png` and `outputs/data_check/conditioning.png`
to visually confirm the Canny edges match the image.

---

## Step 4 — Run the teaching document (optional, ~30 sec)

```bash
python miniflow/rectified_flow_explained.py
```

Expected output:
```
[1] ForwardProcess
  DDPM x_t shape:           torch.Size([2, 4, 8, 8])
  Rectified flow x_t shape: torch.Size([2, 4, 8, 8])
[2] NoiseSchedules
  ...
[plot_schedules] Saved → outputs/schedule_comparison.png
All sections verified. See outputs/schedule_comparison.png
```

Open `outputs/schedule_comparison.png` — this is a portfolio visual showing
the linear vs cosine vs EDM noise schedules. Include it in your README.

---

## Step 5 — Start ControlNet training

SDXL (~7 GB) and fill50k (~2 GB) will be downloaded on first run.
This may take 10–20 minutes depending on internet speed before training begins.

**Choose the command for your VRAM:**

### 32 GB+ VRAM (full 1024 resolution):
```bash
python scripts/train_controlnet.py \
  training.output_dir=./outputs/run1 \
  training.max_train_steps=10000 \
  training.log_wandb=false \
  data.conditioning_type=canny
```

### 24 GB VRAM:
```bash
python scripts/train_controlnet.py \
  training.output_dir=./outputs/run1 \
  training.max_train_steps=10000 \
  training.train_batch_size=2 \
  training.log_wandb=false \
  model.resolution=768 \
  data.conditioning_type=canny
```

### 16 GB VRAM:
```bash
python scripts/train_controlnet.py \
  training.output_dir=./outputs/run1 \
  training.max_train_steps=10000 \
  training.train_batch_size=1 \
  training.gradient_accumulation_steps=8 \
  training.log_wandb=false \
  model.resolution=512 \
  data.conditioning_type=canny
```

**Expected output after models load:**
```
─────────────────────────────────────────────────────
Component         Total        Trainable
─────────────────────────────────────────────────────
VAE                84.0M         0.0M  frozen
TextEncoder-L     123.7M         0.0M  frozen
TextEncoder-G     694.7M         0.0M  frozen
UNet            2,567.4M         0.0M  frozen
ControlNet      1,283.7M     1,283.7M  TRAINABLE
─────────────────────────────────────────────────────
TOTAL           4,753.5M     1,283.7M  (27.0% trainable)
─────────────────────────────────────────────────────

Training: 0%|          | 0/10000 [loss=0.2341, lr=1.00e-08, t=512]
```

**What healthy training looks like:**
- Step 0–500: loss around 0.20–0.25 (LR warmup, model barely active)
- Step 500–2000: loss drops to 0.10–0.15
- Step 2000–5000: loss settles around 0.06–0.10
- Step 5000+: slow improvement, 0.04–0.08

Sample images are saved every 1000 steps to `outputs/run1/samples-XXXX/`.
Open these periodically to visually check training is working.

**If you get CUDA out of memory:**
Stop training (Ctrl+C — it saves a checkpoint automatically), then restart
with `model.resolution=512` and `training.train_batch_size=1`.

**Training time estimates:**
- RTX 3090 / 4090 (24 GB): ~4–6 hours for 10,000 steps at 512px
- A100 (40 GB): ~2–3 hours for 10,000 steps at 1024px

Let training run. You can do steps 6 and 7 in parallel in a second terminal.

---

## Step 6 — Print exact parameter table (second terminal, while training runs)

```bash
conda activate miniflow
python -c "
from miniflow.models.controlnet_wrapper import ControlNetTrainer
from omegaconf import OmegaConf
cfg = OmegaConf.load('configs/train_controlnet.yaml')
t = ControlNetTrainer(cfg)
t.setup()
"
```

Copy the printed table into your README to fill in the parameter breakdown section.

---

## Step 7 — Run LoRA fine-tuning (after training reaches at least 3000 steps)

You can start this while the main training is still running in another terminal,
as long as a checkpoint exists at `outputs/run1/checkpoint-3000` or later.

```bash
python scripts/finetune_lora.py \
  --controlnet_path outputs/run1/checkpoint-5000 \
  --base_model stabilityai/stable-diffusion-xl-base-1.0 \
  --rank 16 \
  --steps 1000 \
  --resolution 512 \
  --output_dir outputs/lora_run \
  --save_comparison
```

Expected output:
```
Base model : stabilityai/stable-diffusion-xl-base-1.0  (SDXL)
Trainable: 6,291,456  (0.490% of 1,283,700,736 total)

LoRA fine-tuning (rank=16): 100%|██████| 1000/1000 [loss=0.0612]

─────────────────────────────────────────
  Full ControlNet checkpoint :   1247.3 MB
  LoRA delta only            :      8.1 MB
  Compression ratio          :      154×
─────────────────────────────────────────

[Comparison] Saved → outputs/lora_run/comparison_base_vs_lora.png
```

Open `outputs/lora_run/comparison_base_vs_lora.png` — left column is the base
ControlNet, right column is the LoRA-tuned version. The style shift should be
visible after 1000 steps.

---

## Step 8 — Evaluate (after training completes)

### 8a. Save real test images for FID reference
```bash
python -c "
from miniflow.data.dataset import Fill50kDataset
from pathlib import Path
from PIL import Image
import numpy as np

ds      = Fill50kDataset(split='test', max_samples=500)
out_dir = Path('outputs/real_test')
out_dir.mkdir(parents=True, exist_ok=True)

for i, item in enumerate(ds):
    arr = ((item['pixel_values'].permute(1,2,0).numpy() + 1) * 127.5).clip(0,255).astype('uint8')
    Image.fromarray(arr).save(out_dir / f'{i:04d}.png')
    if i % 50 == 0:
        print(f'  {i}/{len(ds)}')

print(f'Saved {len(ds)} real test images → {out_dir}')
"
```

### 8b. Run all three metrics
```bash
python scripts/eval.py \
  --checkpoint outputs/run1/checkpoint-10000 \
  --real_dir   outputs/real_test \
  --n_samples  100
```

Expected output:
```
==============================
  Evaluation — running all metrics
==============================

[1/3] Computing FID...
      FID = 38.42  (good)

[2/3] Computing CLIP Score...
      CLIP Score = 0.2814  (acceptable)

[3/3] Computing Conditioning Adherence...
      F1 = 0.5921  (good)

──────────────────────────────────────────────────────────────
  Metric                          Score  Interpretation
──────────────────────────────────────────────────────────────
  FID (↓ lower is better)         38.42  <10 excellent / <50 good / >200 poor
  CLIP Score (↑ higher is better)  0.2814  >.30 good / >.25 acceptable / <.20 poor
  Conditioning Adherence F1 (↑)    0.5921  >.70 excellent / >.50 good / <.30 poor
──────────────────────────────────────────────────────────────

  Results saved → outputs/eval/checkpoint-10000/eval_results.json
```

---

## Step 9 — Generate final portfolio comparison grid

```bash
python scripts/sample.py grid \
  --checkpoint outputs/run1/checkpoint-10000 \
  --lora_path  outputs/lora_run/lora_weights.pt \
  --n_cols 4 \
  --output outputs/final_comparison.png
```

This saves a 4-row × 4-column grid:
- Row 1: Canny edge conditioning images
- Row 2: Base SDXL ControlNet outputs
- Row 3: LoRA-tuned outputs
- Row 4: Real reference images

---

## Step 10 — Fill README with real numbers

```bash
python scripts/sample.py fill \
  --eval_json outputs/eval/checkpoint-10000/eval_results.json \
  --readme README.md
```

Then manually open `README.md` and:
1. Replace all `[PLACEHOLDER:HARDWARE]` entries with your GPU name, VRAM, and training time
2. Embed `outputs/final_comparison.png` in the Results section
3. Embed `outputs/schedule_comparison.png` in the Training Details section

---

## Quick reference — all output locations

| What | Where |
|---|---|
| Checkpoints | `outputs/run1/checkpoint-XXXX/` |
| Sample grids (during training) | `outputs/run1/samples-XXXX/` |
| LoRA weights | `outputs/lora_run/lora_weights.pt` |
| LoRA comparison | `outputs/lora_run/comparison_base_vs_lora.png` |
| Eval results JSON | `outputs/eval/checkpoint-XXXX/eval_results.json` |
| Final portfolio grid | `outputs/final_comparison.png` |
| Schedule comparison | `outputs/schedule_comparison.png` |
| Data check images | `outputs/data_check/` |

---

## Troubleshooting

**CUDA out of memory during training:**
```bash
# Stop (Ctrl+C), then restart with lower resolution and smaller batch
python scripts/train_controlnet.py \
  training.output_dir=./outputs/run1 \
  training.max_train_steps=10000 \
  training.train_batch_size=1 \
  training.gradient_accumulation_steps=8 \
  model.resolution=512 \
  training.log_wandb=false \
  data.conditioning_type=canny
```

**Loss is NaN from step 1:**
```bash
# Disable mixed precision to find the root cause
python scripts/train_controlnet.py \
  training.mixed_precision=no \
  training.output_dir=./outputs/run1_debug
```

**fill50k download keeps failing:**
```bash
# Set an explicit cache directory and retry
export HF_DATASETS_CACHE=./hf_cache
python miniflow/data/dataset.py
```

**`ModuleNotFoundError: No module named 'xformers'`:**
Open `environment.yml`, comment out the xformers line, rebuild the environment.

**Training loss stuck above 0.15 after 2000 steps:**
This usually means the ControlNet is not receiving gradients. Check that
`gradient_checkpointing` is not accidentally disabled, and that the
conditioning images are not all zeros (check `outputs/data_check/conditioning.png`).

**SDXL model download is slow or times out:**
```bash
# Pre-download the model separately with a longer timeout
python -c "
from diffusers import StableDiffusionXLPipeline
pipe = StableDiffusionXLPipeline.from_pretrained(
    'stabilityai/stable-diffusion-xl-base-1.0',
    torch_dtype='auto'
)
print('Download complete')
"
```

---

## Minimum acceptable results for the portfolio

If training runs correctly, you should see these numbers or better at 10,000 steps:

| Metric | Minimum acceptable | Target |
|---|---|---|
| FID | < 80 | < 40 |
| CLIP Score | > 0.22 | > 0.28 |
| Conditioning Adherence F1 | > 0.40 | > 0.55 |

If FID is above 150 after 5000 steps, something structural is wrong —
open an issue with the full training log.
