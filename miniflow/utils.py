import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_grid(images: list[Image.Image], nrow: int = 4) -> Image.Image:
    import torchvision.transforms.functional as TF
    from torchvision.utils import make_grid as tv_make_grid

    tensors = [TF.to_tensor(img) for img in images]
    grid = tv_make_grid(tensors, nrow=nrow, padding=2, normalize=False)
    return TF.to_pil_image(grid)


def save_images(images: list[Image.Image], path: str | Path, nrow: int = 4) -> None:
    grid = make_grid(images, nrow=nrow)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    grid.save(path)
