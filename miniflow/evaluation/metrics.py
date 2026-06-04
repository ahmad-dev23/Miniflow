"""
Evaluation metrics for ControlNet and LoRA fine-tuned models.

Three complementary metrics are provided because no single number
captures "good image generation":

  FID           — is the generated distribution realistic and diverse?
  CLIP Score    — do generated images actually match the text prompts?
  Cond. Adherence — does the model respect the conditioning structure?

A strong ControlNet needs all three. A model can score well on FID by
memorizing the training set (low FID, low diversity), well on CLIP score
by generating prompt-matching cartoons (good alignment, low realism), or
well on conditioning adherence by generating blurry gray images that
technically contain the edges. Evaluating all three together gives a
much more honest picture.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image


# =============================================================================
# 1. FID — Distributional Realism
# =============================================================================

def compute_fid_score(
    real_dir: str,
    generated_dir: str,
    device: str = "cpu",
) -> float:
    """
    Fréchet Inception Distance (FID) between two sets of images.

    WHAT IT MEASURES:
    FID compares the distribution of generated images to the distribution
    of real images, in the feature space of an InceptionV3 network. It fits
    a multivariate Gaussian to each set of features and computes the distance
    between the two Gaussians.

    HOW IT WORKS:
    1. Run every image through InceptionV3's penultimate layer (2048-dim)
    2. Compute (μ_r, Σ_r) and (μ_g, Σ_g) — mean and covariance of features
    3. FID = ||μ_r − μ_g||² + Tr(Σ_r + Σ_g − 2·√(Σ_r·Σ_g))

    The Tr(√(Σ_r·Σ_g)) term (matrix square root of the product) is the
    expensive part — it measures how well the covariance structures align,
    capturing diversity, not just mean closeness.

    INTERPRETATION:
      FID = 0      : generated distribution is identical to real (impossible)
      FID < 10     : excellent — state-of-the-art (DALL-E 3, SD3)
      FID 10–50    : good — acceptable for most applications
      FID 50–200   : fair — noticeable quality issues
      FID > 200    : poor — obvious artifacts or mode collapse

    IMPORTANT LIMITATIONS:
    ─ FID measures distribution-level similarity, not per-image quality
    ─ FID is sensitive to image count: use at least 10,000 images for
      reliable estimates; 50,000 is the standard for paper comparisons
    ─ FID does NOT measure prompt adherence — a model that generates
      perfect but off-prompt images can score well
    ─ FID scores are not comparable across different real image sets

    IMPLEMENTATION: delegates to the clean-fid library, which uses a
    carefully normalized InceptionV3 (matching the torchvision vs tf
    discrepancy) and supports caching of real image statistics.

    Args:
        real_dir:      path to directory of real/reference images
        generated_dir: path to directory of generated images
        device:        'cpu', 'cuda', or 'mps'
    Returns:
        FID score (lower is better)
    """
    from cleanfid import fid  # noqa: import here to keep module import fast

    score = fid.compute_fid(
        real_dir,
        generated_dir,
        device=device,
        use_dataparallel=False,
    )
    return float(score)


# =============================================================================
# 2. CLIP Score — Text-Image Alignment
# =============================================================================

def compute_clip_score(
    images: List[Image.Image],
    prompts: List[str],
    model_name: str = "ViT-B-32",
    device: str = "cpu",
) -> float:
    """
    CLIP Score: cosine similarity between image and text embeddings.

    WHAT IT MEASURES:
    Whether a generated image semantically matches its text prompt.
    CLIP was trained on 400M image-text pairs to align the two modalities
    in a shared embedding space. Images and their captions should be close
    in this space; unrelated image-text pairs should be far apart.

    HOW IT WORKS:
    1. Encode each image with CLIP's vision encoder → image_feat (512-dim)
    2. Encode each prompt with CLIP's text encoder → text_feat (512-dim)
    3. Cosine similarity = dot(image_feat / ||·||, text_feat / ||·||)
    4. Average across the batch

    INTERPRETATION:
      Score > 0.30 : good alignment — model follows the prompt well
      Score > 0.25 : acceptable
      Score 0.20–0.25: marginal — prompt partially ignored
      Score < 0.20 : poor — model largely ignoring the conditioning text

    Note: CLIP scores are not absolute — they depend on prompt length and
    complexity. Short, concrete prompts ("a red car") score higher than
    long, abstract ones ("an impressionist painting of melancholy").

    COMPLEMENT TO FID:
    FID measures realism/diversity; CLIP measures alignment.
    The best models balance both. A common failure mode is "CLIP collapse":
    maximizing CLIP score at the cost of FID by generating prompt-literal
    but visually flat images.

    Args:
        images:     list of PIL images to evaluate
        prompts:    list of corresponding text prompts (same length)
        model_name: CLIP model variant ('ViT-B-32', 'ViT-L-14', etc.)
        device:     computation device
    Returns:
        mean cosine similarity ∈ [−1, 1] (higher is better, typically 0.20–0.35)
    """
    import open_clip
    import torch
    import torch.nn.functional as F

    if len(images) != len(prompts):
        raise ValueError(f"images ({len(images)}) and prompts ({len(prompts)}) must be same length")

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained="openai"
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model     = model.to(device).eval()

    # Process images: preprocess applies CLIP's normalization
    img_tensors = torch.stack([preprocess(img) for img in images]).to(device)

    # Tokenize prompts: truncates to 77 tokens (CLIP's context window)
    text_tokens = tokenizer(prompts).to(device)

    with torch.no_grad():
        image_features = model.encode_image(img_tensors)
        text_features  = model.encode_text(text_tokens)

        # L2-normalize so cosine similarity = dot product
        image_features = F.normalize(image_features, dim=-1)
        text_features  = F.normalize(text_features,  dim=-1)

        # Per-pair cosine similarity, then average
        similarities = (image_features * text_features).sum(dim=-1)
        score        = similarities.mean().item()

    return float(score)


# =============================================================================
# 3. Conditioning Adherence — Structural Fidelity (ControlNet-specific)
# =============================================================================

def compute_conditioning_adherence(
    conditioning_images: List[Image.Image],
    generated_images: List[Image.Image],
    conditioning_type: str = "canny",
    dilation_kernel_size: int = 5,
) -> float:
    """
    Pixel-level F1 score between input conditioning and extracted conditioning
    from generated images. Measures whether the model actually respected
    the structural constraint.

    WHAT IT MEASURES:
    ControlNet's primary claim is that it generates images conforming to
    a structural signal (edges, depth, pose, etc.). This metric verifies
    that claim: we extract the same type of conditioning signal from the
    generated image and compare it to the original.

    HOW IT WORKS (for Canny):
    1. Extract Canny edges from each generated image
    2. Binarize both the input edge map and extracted edges
    3. Dilate the input edges slightly (tolerance band — edges can be
       one or two pixels off and still be "correct")
    4. Compute F1 = 2·P·R / (P+R) where:
         Precision = TP / (TP + FP)  [fraction of generated edges that are correct]
         Recall    = TP / (TP + FN)  [fraction of input edges that appear in output]

    WHY DILATION FOR TOLERANCE:
    A perfectly sharp edge in the conditioning could become anti-aliased
    in the generated image. Requiring pixel-perfect overlap would penalize
    any subpixel shift even when the edge is clearly present. Dilating the
    ground truth by 2–3 pixels creates a tolerance band that makes the
    metric more reflective of actual structural adherence.

    INTERPRETATION:
      F1 > 0.70 : excellent — generated structure closely follows conditioning
      F1 > 0.50 : good
      F1 > 0.30 : marginal — conditioning influence but not dominant
      F1 < 0.30 : poor — model largely ignoring the conditioning signal

    Note: a low score is not always bad — artistic styles may deliberately
    deviate from the exact edge map while preserving overall composition.
    Combine with visual inspection.

    Args:
        conditioning_images: input conditioning signals (edge maps, etc.)
        generated_images:    generated output images from the model
        conditioning_type:   'canny' | 'hed' | 'depth'
        dilation_kernel_size: tolerance band radius in pixels
    Returns:
        mean F1 score ∈ [0, 1] (higher means better structural adherence)
    """
    import cv2

    from miniflow.data.preprocessing import (
        extract_canny_edges,
        extract_depth_map,
        extract_hed_edges,
    )

    extractor_map = {
        "canny": extract_canny_edges,
        "hed":   extract_hed_edges,
        "depth": extract_depth_map,
    }
    if conditioning_type not in extractor_map:
        raise ValueError(f"Unknown conditioning_type: {conditioning_type}")

    extract_fn = extractor_map[conditioning_type]
    kernel     = np.ones((dilation_kernel_size, dilation_kernel_size), np.uint8)

    f1_scores = []

    for cond_img, gen_img in zip(conditioning_images, generated_images):
        # Extract the same conditioning type from the generated image
        gen_cond = extract_fn(gen_img)

        # Convert to grayscale float32
        cond_gray = np.array(cond_img.convert("L")).astype(np.float32)
        gen_gray  = np.array(gen_cond.convert("L")).astype(np.float32)

        # Binarize — edges are either present (>128) or not
        cond_bin = (cond_gray > 128).astype(np.float32)
        gen_bin  = (gen_gray  > 128).astype(np.float32)

        # Dilate ground truth to create pixel-level tolerance band
        cond_dilated = cv2.dilate(cond_bin, kernel).astype(np.float32)

        # F1 components: TP/FP/FN under the dilated tolerance
        tp = float((gen_bin * cond_dilated).sum())
        fp = float((gen_bin * (1.0 - cond_dilated)).sum())
        fn = float((cond_bin * (1.0 - gen_bin)).sum())

        precision = tp / (tp + fp + 1e-8)
        recall    = tp / (tp + fn + 1e-8)
        f1        = 2.0 * precision * recall / (precision + recall + 1e-8)

        f1_scores.append(f1)

    return float(np.mean(f1_scores))


# =============================================================================
# 4. Full Evaluation Runner
# =============================================================================

def run_full_evaluation(
    real_dir: str,
    generated_dir: str,
    prompts: List[str],
    conditioning_images: List[Image.Image],
    generated_images: List[Image.Image],
    output_dir: str,
    conditioning_type: str = "canny",
    device: str = "cpu",
) -> dict:
    """
    Run all three metrics and save a formatted summary.

    Args:
        real_dir:            path to real reference images (for FID)
        generated_dir:       path to generated images (for FID)
        prompts:             text prompts corresponding to generated_images
        conditioning_images: input conditioning signals
        generated_images:    generated PIL images (must match prompts length)
        output_dir:          directory to write eval_results.json
        conditioning_type:   'canny' | 'hed' | 'depth'
        device:              compute device string
    Returns:
        dict with keys: fid, clip_score, conditioning_adherence
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("  Evaluation — running all metrics")
    print("=" * 60)

    # ── FID ─────────────────────────────────────────────────────────────
    print("\n[1/3] Computing FID…  (requires InceptionV3, may take a moment)")
    fid = compute_fid_score(real_dir, generated_dir, device=device)
    print(f"      FID = {fid:.2f}  ({'excellent' if fid<10 else 'good' if fid<50 else 'fair' if fid<200 else 'poor'})")

    # ── CLIP Score ───────────────────────────────────────────────────────
    print("\n[2/3] Computing CLIP Score…")
    clip = compute_clip_score(generated_images, prompts, device=device)
    print(f"      CLIP Score = {clip:.4f}  ({'good' if clip>0.30 else 'acceptable' if clip>0.25 else 'poor'})")

    # ── Conditioning Adherence ───────────────────────────────────────────
    print("\n[3/3] Computing Conditioning Adherence…")
    adherence = compute_conditioning_adherence(
        conditioning_images, generated_images, conditioning_type=conditioning_type
    )
    print(f"      F1 = {adherence:.4f}  ({'excellent' if adherence>0.70 else 'good' if adherence>0.50 else 'poor'})")

    results = {
        "fid":                     fid,
        "clip_score":              clip,
        "conditioning_adherence":  adherence,
        "conditioning_type":       conditioning_type,
        "n_generated":             len(generated_images),
    }

    # ── Summary table ────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print(f"  {'Metric':<30}  {'Score':>10}  {'Interpretation'}")
    print("─" * 60)
    print(f"  {'FID (↓ lower is better)':<30}  {fid:>10.2f}  "
          f"{'<10 excellent / <50 good / >200 poor'}")
    print(f"  {'CLIP Score (↑ higher is better)':<30}  {clip:>10.4f}  "
          f"{'>.30 good / >.25 acceptable / <.20 poor'}")
    print(f"  {'Conditioning Adherence F1 (↑)':<30}  {adherence:>10.4f}  "
          f"{'>.70 excellent / >.50 good / <.30 poor'}")
    print("─" * 60 + "\n")

    # ── Persist ──────────────────────────────────────────────────────────
    results_path = out_path / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved → {results_path}")

    return results
