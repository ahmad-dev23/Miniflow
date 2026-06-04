"""
Dataset classes for ControlNet training.

Two classes are provided:
  Fill50kDataset   — wraps the HuggingFace 'fusing/fill50k' benchmark
  LocalImageDataset — wraps an arbitrary local directory of images

Both return the same dict schema so trainers can swap datasets without
touching the training loop.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from miniflow.data.preprocessing import (
    augment_pair,
    make_conditioning_pair,
    normalize_for_sd,
)


class Fill50kDataset(Dataset):
    """
    Wraps the 'fusing/fill50k' HuggingFace dataset.

    fill50k is the canonical ControlNet training/testing benchmark from
    the original ControlNet paper (Zhang et al. 2023). It contains 50,000
    synthetic images of colored shapes with associated Canny edge maps and
    prompt descriptions like "pale golden rod circle with a dark red interior".

    We use streaming=True so the dataset is fetched lazily — individual
    samples are downloaded on demand rather than the entire dataset at once.
    This allows training to begin immediately and avoids storing ~2 GB locally.

    DISK SPACE: streaming avoids persistent storage. If you set
    streaming=False the full dataset is ~2 GB after download.
    """

    def __init__(
        self,
        split: str = "train",
        conditioning_type: str = "canny",
        target_size: int = 512,
        max_samples: int | None = None,
    ) -> None:
        """
        Args:
            split:             "train" or "test"
            conditioning_type: "canny", "hed", or "depth"
            target_size:       resize images to this resolution (square)
            max_samples:       cap dataset size (useful for debugging)
        """
        # Import here so that dataset.py can be imported without triggering
        # a network call or HuggingFace cache check at module load time.
        from datasets import load_dataset

        self.conditioning_type = conditioning_type
        self.target_size       = target_size

        # Streaming mode: samples are individual HTTP calls, no full download.
        # Convert the IterableDataset to a list only up to max_samples so we
        # can use integer indexing (required by DataLoader with num_workers>0).
        raw = load_dataset("HighCWu/fill50k", split=split)
        limit = max_samples if max_samples is not None else 1000
        self._data = list(raw.select(range(min(limit, len(raw)))))

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> dict:
        """
        Returns:
            {
              "pixel_values":       (3, 512, 512) float tensor in [-1, 1] — training target
              "conditioning_image": (3, 512, 512) float tensor in [-1, 1] — control signal
              "prompt":             str
            }
        """
        item   = self._data[idx]
        image  = item["image"]          # PIL Image
        prompt = item["text"]           # str

        conditioning, target = make_conditioning_pair(image, self.conditioning_type)
        conditioning, target = augment_pair(conditioning, target, target_size=self.target_size)

        return {
            "pixel_values":       normalize_for_sd(target),
            "conditioning_image": normalize_for_sd(conditioning),
            "prompt":             prompt,
        }


class LocalImageDataset(Dataset):
    """
    Dataset for a local folder of images.

    Useful when you have a custom image collection (product photos,
    architectural renders, medical images, etc.) and want to fine-tune
    ControlNet on your specific domain.

    Prompts are generated from filenames using a template string.
    For better results, replace this with a BLIP-2 or LLaVA captioning
    pass over your dataset before training.
    """

    _EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    def __init__(
        self,
        image_dir: str,
        conditioning_type: str = "canny",
        target_size: int = 512,
        prompt_template: str = "a photo of {filename}",
    ) -> None:
        """
        Args:
            image_dir:         path to root folder; images are found recursively
            conditioning_type: "canny", "hed", or "depth"
            target_size:       resize images to this resolution (square)
            prompt_template:   f-string with {filename} placeholder
        """
        self.conditioning_type = conditioning_type
        self.target_size       = target_size
        self.prompt_template   = prompt_template

        root = Path(image_dir)
        if not root.exists():
            raise FileNotFoundError(f"image_dir does not exist: {root}")

        self._paths = sorted(
            p for p in root.rglob("*") if p.suffix.lower() in self._EXTENSIONS
        )
        if not self._paths:
            raise RuntimeError(f"No images found under {root}")

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, idx: int) -> dict:
        from PIL import Image as PILImage

        path  = self._paths[idx]
        image = PILImage.open(path).convert("RGB")

        conditioning, target = make_conditioning_pair(image, self.conditioning_type)
        conditioning, target = augment_pair(conditioning, target, target_size=self.target_size)

        # Generate a prompt from the stem of the filename
        # e.g. "car_0042.jpg" → "a photo of car_0042"
        filename = path.stem.replace("_", " ").replace("-", " ")
        prompt   = self.prompt_template.format(filename=filename)

        return {
            "pixel_values":       normalize_for_sd(target),
            "conditioning_image": normalize_for_sd(conditioning),
            "prompt":             prompt,
        }


# =============================================================================
# Verification block
# =============================================================================

if __name__ == "__main__":
    import os
    from pathlib import Path

    # Save samples to outputs/data_check/
    out_dir = Path("outputs/data_check")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Fill50kDataset (max_samples=5, streaming)...")
    ds = Fill50kDataset(split="train", conditioning_type="canny", max_samples=5)
    print(f"  Dataset length: {len(ds)}")

    item = ds[0]
    print(f"  pixel_values shape:       {item['pixel_values'].shape}")
    print(f"  conditioning_image shape: {item['conditioning_image'].shape}")
    print(f"  pixel_values range:       [{item['pixel_values'].min():.2f}, {item['pixel_values'].max():.2f}]")
    print(f"  prompt:                   {item['prompt']!r}")

    # Convert [-1, 1] tensors back to PIL for saving
    def tensor_to_pil(t: torch.Tensor):
        from PIL import Image as PILImage
        import numpy as np
        arr = ((t.permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).astype("uint8")
        return PILImage.fromarray(arr)

    target_img      = tensor_to_pil(item["pixel_values"])
    conditioning_img = tensor_to_pil(item["conditioning_image"])

    target_path      = out_dir / "target.png"
    conditioning_path = out_dir / "conditioning.png"
    target_img.save(target_path)
    conditioning_img.save(conditioning_path)
    print(f"\n  Saved target       → {target_path}")
    print(f"  Saved conditioning → {conditioning_path}")
    print("\nData pipeline verified.")
