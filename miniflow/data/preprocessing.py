"""
Image preprocessing and conditioning-signal extraction for ControlNet training.

ControlNet requires PAIRED data: for every training image there must be a
corresponding conditioning signal that encodes the structural information
the model should learn to respect. The quality of these pairs is the single
most important factor in ControlNet training quality.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def extract_canny_edges(
    image: Image.Image,
    low_threshold: int = 100,
    high_threshold: int = 200,
) -> Image.Image:
    """
    Extract Canny edge map from an image.

    WHAT THIS TEACHES THE MODEL:
    Canny edges encode the structural skeleton of a scene — contours of
    objects, boundaries between regions, and fine detail lines. When the
    model is conditioned on a Canny edge map, it learns: "given this
    structural layout, generate a photorealistic image that matches these
    outlines." This is the most popular ControlNet conditioning because
    edges are cheap to compute, robust to style, and preserve composition
    without over-constraining color or texture.

    The hysteresis thresholds define what counts as a 'real' edge:
    ─ Pixels with gradient > high_threshold are strong edges (always kept)
    ─ Pixels with gradient > low_threshold connected to strong edges are
      weak edges (kept as part of the structure)
    ─ Everything below low_threshold is discarded

    Args:
        image:          input PIL image (any mode)
        low_threshold:  weak edge threshold (default 100)
        high_threshold: strong edge threshold (default 200)
    Returns:
        3-channel RGB PIL image with white edges on black background
    """
    import cv2
    img_np = np.array(image.convert("RGB"))
    gray   = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    edges  = cv2.Canny(gray, low_threshold, high_threshold)
    # Stack to 3-channel so it matches the shape expected by the ControlNet encoder
    edges_rgb = np.stack([edges, edges, edges], axis=-1)
    return Image.fromarray(edges_rgb)


def extract_hed_edges(image: Image.Image) -> Image.Image:
    """
    Approximate HED (Holistically-nested Edge Detection) using Sobel filters.

    WHAT THIS TEACHES THE MODEL:
    HED edges are softer and more semantically aware than Canny — they
    produce thicker, graduated edges that approximate how a human would
    sketch the scene. ControlNet trained on HED generalizes better to
    rough user sketches than the binary Canny output.

    APPROXIMATION NOTE:
    Production ControlNet uses the actual HED neural network (Xie & Tu 2015)
    which produces multi-scale hierarchical edge responses. We use a Sobel
    gradient magnitude here for dependency simplicity — Sobel is a 3×3
    finite-difference approximation of the image gradient. The training
    pipeline is identical; only edge quality differs. For a hiring demo,
    this is sufficient to show the full pipeline end-to-end.

    Sobel operator detects edges by computing:
        G_x = [[−1,0,+1],[−2,0,+2],[−1,0,+1]] * image
        G_y = G_x^T * image
        |G| = sqrt(G_x² + G_y²)

    Args:
        image: input PIL image
    Returns:
        3-channel RGB PIL image with edge magnitudes in [0, 255]
    """
    import cv2
    img_np = np.array(image.convert("RGB"))
    gray   = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY).astype(np.float32)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)

    # Normalize to [0, 255] and convert to uint8
    mag = (mag / (mag.max() + 1e-8) * 255.0).clip(0, 255).astype(np.uint8)
    edges_rgb = np.stack([mag, mag, mag], axis=-1)
    return Image.fromarray(edges_rgb)


def extract_depth_map(image: Image.Image) -> Image.Image:
    """
    Generate a luminance-based pseudo-depth map.

    WHAT THIS TEACHES THE MODEL:
    Depth conditioning tells the model the 3D structure of the scene —
    which parts are close (bright) and which are far (dark). A model
    conditioned on depth can generate images with correct perspective and
    occlusion relationships, useful for interior design and scene synthesis.

    APPROXIMATION NOTE:
    Real depth ControlNet uses MiDaS or ZoeDepth, which are neural networks
    trained on real depth data and produce metric or relative depth estimates.
    This luminance-based proxy exploits the observation that in natural
    outdoor images, bright sky/far regions tend to be bright, while
    dark foreground objects tend to be in shadow. This correlation is weak
    indoors or for studio photos — a true depth model is needed for those.
    Demonstrates the full pipeline; replace extract_depth_map with a MiDaS
    call in production.

    Args:
        image: input PIL image
    Returns:
        3-channel RGB PIL image with pseudo-depth values in [0, 255]
    """
    import cv2
    img_np = np.array(image.convert("L")).astype(np.float32)  # grayscale

    # Gaussian blur removes texture, leaving low-frequency luminance structure
    blurred = cv2.GaussianBlur(img_np, (21, 21), sigmaX=5.0)

    # Normalize to [0, 255]
    lo, hi  = blurred.min(), blurred.max()
    if hi - lo > 1e-6:
        depth = ((blurred - lo) / (hi - lo) * 255.0).astype(np.uint8)
    else:
        depth = np.zeros_like(img_np, dtype=np.uint8)

    depth_rgb = np.stack([depth, depth, depth], axis=-1)
    return Image.fromarray(depth_rgb)


def make_conditioning_pair(
    image: Image.Image,
    conditioning_type: str,
) -> tuple[Image.Image, Image.Image]:
    """
    Create a (conditioning_signal, original_image) pair.

    Routes to the appropriate extractor based on conditioning_type.
    The original image is returned unchanged as the training target.

    Args:
        image:             input PIL image
        conditioning_type: one of "canny", "hed", "depth"
    Returns:
        (conditioning_image, original_image) as PIL images
    """
    extractors = {
        "canny": extract_canny_edges,
        "hed":   extract_hed_edges,
        "depth": extract_depth_map,
    }
    if conditioning_type not in extractors:
        raise ValueError(
            f"Unknown conditioning_type '{conditioning_type}'. "
            f"Choose from: {list(extractors.keys())}"
        )
    conditioning = extractors[conditioning_type](image)
    return conditioning, image


def augment_pair(
    conditioning: Image.Image,
    target: Image.Image,
    flip_prob: float = 0.5,
    target_size: int = 512,
) -> tuple[Image.Image, Image.Image]:
    """
    Apply IDENTICAL augmentations to the conditioning and target images.

    WHY IDENTICAL AUGMENTATIONS ARE CRITICAL:
    ControlNet learns a mapping between conditioning signals and image
    content. If we flip the conditioning image but not the target, the
    model receives contradictory training signal: the left edge of the
    conditioning corresponds to the right content of the target. This
    misalignment actively hurts training — the model cannot form a
    consistent mapping and will produce outputs that ignore the conditioning.
    The rule: every spatial transformation must be applied identically to
    both images using the same random parameters.

    Color jitter (brightness, contrast, saturation) should NOT be applied
    to the conditioning image — Canny edges look the same regardless of
    brightness. It CAN be applied to the target only.

    Args:
        conditioning:  the edge/depth/etc conditioning image
        target:        the original target image
        flip_prob:     probability of applying horizontal flip (default 0.5)
        target_size:   output resolution for both images (default 512)
    Returns:
        (augmented_conditioning, augmented_target) as PIL images
    """
    import random

    # Resize both to exactly target_size × target_size with same filter
    conditioning = conditioning.resize((target_size, target_size), Image.LANCZOS)
    target       = target.resize((target_size, target_size), Image.LANCZOS)

    # Apply the SAME random flip decision to both
    if random.random() < flip_prob:
        conditioning = conditioning.transpose(Image.FLIP_LEFT_RIGHT)
        target       = target.transpose(Image.FLIP_LEFT_RIGHT)

    return conditioning, target


def normalize_for_sd(image: Image.Image) -> torch.Tensor:
    """
    Convert a PIL image to a PyTorch tensor normalized to [-1, 1].

    Stable Diffusion's VAE and UNet expect inputs in [-1, 1] (not [0, 1]).
    The standard ImageNet normalization (mean/std) is NOT used here —
    SD uses a simpler pixel-value rescaling: x_norm = x / 127.5 − 1.0.

    Args:
        image: PIL image in RGB mode, values in [0, 255]
    Returns:
        Float tensor of shape (3, H, W) with values in [-1.0, 1.0]
    """
    img_np = np.array(image.convert("RGB")).astype(np.float32)
    # [0, 255] → [-1, 1]
    tensor = torch.from_numpy(img_np).permute(2, 0, 1) / 127.5 - 1.0
    return tensor
