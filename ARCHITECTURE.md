# MiniFlow Architecture Reference

## Data Flow Diagram

```
 ┌─────────────────────────────────────────────────────────────────────────┐
 │                           TRAINING FORWARD PASS                         │
 └─────────────────────────────────────────────────────────────────────────┘

  Target image (B,3,512,512)          Conditioning image (B,3,512,512)
        │                                         │
   ┌────▼────┐                              (Canny edges /
   │  VAE    │  encode()                     HED / depth map)
   │ encoder │  ×0.18215 scaling                  │
   └────┬────┘                                     │
        │                                          │
        │  latents z_0 (B,4,64,64)                 │
        │                                          │
   ┌────▼──────────────────────────┐               │
   │     Sample noise & timestep   │               │
   │  ε ~ N(0,I),  t ~ U(0,T)      │               │
   │  z_t = √ᾱ_t·z_0 + √(1-ᾱ_t)·ε │               │
   └────┬──────────────────────────┘               │
        │  noisy latents (B,4,64,64)                │
        │                                          │
   Text prompts                                    │
        │                                          │
   ┌────▼────┐                                     │
   │  CLIP   │  encode_text()                      │
   │  (frozen│  77×768 per prompt                  │
   └────┬────┘                                     │
        │  text embeddings (B,77,768)               │
        │                                          │
        │              ┌───────────────────────────┘
        │              │
        │         ┌────▼──────────────────────────────────────────────┐
        │         │              ControlNet (TRAINABLE)                │
        │         │                                                    │
        │         │  1. hint_embedding(cond_img) → (B,320,64,64)      │
        │         │     4 conv layers + SiLU, maps condition to        │
        │         │     same spatial resolution as input latents       │
        │         │                                                    │
        │         │  2. conv_in(noisy_latents) → (B,320,64,64)        │
        │         │     + hint_embedding output (element-wise add)     │
        │         │                                                    │
        │         │  3. Down blocks × 4 (copy of UNet encoder)        │
        │         │     Each: ResNet + cross-attention(text_embeds)    │
        │         │     Resolutions: 64→32→16→8                       │
        │         │                                                    │
        │         │  4. Mid block (bottleneck)                        │
        │         │                                                    │
        │         │  5. Zero-conv projections ←── THE KEY STEP        │
        │         │     One 1×1 conv per block output                 │
        │         │     Initialized to zero weights AND zero biases   │
        │         │     → output is exactly 0.0 at step 0             │
        │         │                                                    │
        │         └───────────────┬───────────────────────────────────┘
        │                         │
        │          down_block_res_samples: list of 12 tensors
        │          mid_block_res_sample:   1 tensor
        │          (all zero at step 0, gradually non-zero during training)
        │                         │
   ┌────▼─────────────────────────▼────────────────────────────────────┐
   │                         UNet (FROZEN)                              │
   │                                                                    │
   │  Encoder half:                                                     │
   │    conv_in → down_block_0 → down_block_1 → down_block_2 → mid     │
   │    (same architecture as ControlNet encoder, but weights frozen)   │
   │                                                                    │
   │  Decoder half (where ControlNet residuals are injected):           │
   │    up_block_0 ← skip + down_block_3_res + controlnet_res_12       │
   │    up_block_1 ← skip + down_block_2_res + controlnet_res_9        │
   │    up_block_2 ← skip + down_block_1_res + controlnet_res_6        │
   │    up_block_3 ← skip + down_block_0_res + controlnet_res_3        │
   │    conv_out   → (B,4,64,64) predicted noise                       │
   │                                                                    │
   │  Cross-attention at every block:                                   │
   │    Q = spatial features, K = V = text_embeddings                  │
   │    This is how text controls content at every resolution           │
   └────┬───────────────────────────────────────────────────────────────┘
        │  model_pred  ε_θ(z_t, t, c_text, c_cond)  shape (B,4,64,64)
        │
   ┌────▼────────────────────────────────────┐
   │  Loss: MSE(model_pred, noise)            │
   │  (epsilon-prediction objective)          │
   │                                          │
   │  Only ControlNet parameters get          │
   │  gradients — UNet/VAE/CLIP are frozen    │
   └──────────────────────────────────────────┘
```

---

## Annotated ControlNet Forward Pass

The following pseudocode mirrors the actual `diffusers.ControlNetModel.forward()` logic, annotated to explain every step:

```python
def controlnet_forward(
    sample,               # noisy latents z_t,  shape (B, 4, H/8, W/8)
    timestep,             # integer t,           shape (B,)
    encoder_hidden_states, # CLIP embeddings,    shape (B, 77, 768)
    controlnet_cond,      # conditioning image,  shape (B, 3, H, W)
):
    # ── Step 1: Timestep embedding ────────────────────────────────────────
    # Sinusoidal embedding converts integer t to a 320-dim vector.
    # Same as the original Transformer positional encoding, but in time.
    # The model needs to know what noise level it's operating at to
    # calibrate how much structure vs. noise to predict.
    t_emb  = sinusoidal_embedding(timestep, dim=320)
    t_emb  = time_embedding_MLP(t_emb)      # (B, 1280)

    # ── Step 2: Process conditioning image ───────────────────────────────
    # The controlnet_cond_embedding is a small learned CNN:
    #   (B, 3, 512, 512) → conv2d(3→16) → conv2d(16→32) → ... → (B, 320, 64, 64)
    # This maps the conditioning from pixel space into the same feature space
    # as the UNet's internal representations at 64×64 resolution.
    # Using a learned embedding (vs. naive downsampling) lets the network
    # decide what information from the condition to preserve.
    cond_embedding = controlnet_cond_embedding(controlnet_cond)  # (B, 320, 64, 64)

    # ── Step 3: Embed noisy latents + add conditioning ───────────────────
    # First pass the noisy latents through the input convolution (same as UNet):
    sample = conv_in(sample)          # (B, 4, 64, 64) → (B, 320, 64, 64)
    # Element-wise addition injects the structural condition into the feature map.
    # Crucially this is NOT concatenation — the conditioning modifies the existing
    # features rather than expanding the channel dimension, so the architecture
    # remains identical to the base UNet encoder.
    sample = sample + cond_embedding  # (B, 320, 64, 64)

    # ── Step 4: Encoder (down blocks) ────────────────────────────────────
    # Identical to the frozen UNet encoder, but these weights ARE trained.
    # Each down block: ResNet → cross-attention(text_embeds) → downsample
    down_block_res_samples = [sample]      # accumulate at each resolution

    for down_block in down_blocks:         # 4 blocks: 64→32→16→8 spatial
        sample, res_samples = down_block(
            sample,
            temb=t_emb,
            encoder_hidden_states=encoder_hidden_states,
        )
        down_block_res_samples += list(res_samples)
    # down_block_res_samples now has 12 tensors at resolutions 64,64,64,32,32,32,16,16,16,8,8,8

    # ── Step 5: Mid block (bottleneck) ───────────────────────────────────
    sample = mid_block(sample, temb=t_emb, encoder_hidden_states=encoder_hidden_states)

    # ── Step 6: Zero-conv projections ────────────────────────────────────
    # THIS IS THE ARCHITECTURAL INNOVATION.
    # For each intermediate feature map, apply a 1×1 convolution that starts
    # with ZERO weights and ZERO biases. At step 0:
    #   zero_conv(x) = 0·x + 0 = 0
    # So at initialization, ALL residuals are zero → UNet behaves as if
    # ControlNet doesn't exist. The UNet is never disturbed.
    # As training proceeds, the zero-conv weights slowly diverge from zero,
    # gradually introducing the conditioning signal. This is stable because
    # the loss starts from a good baseline (working unconditioned UNet).
    new_down_block_res_samples = ()
    for res_sample, zero_conv in zip(down_block_res_samples, controlnet_down_blocks):
        res_sample = zero_conv(res_sample)   # 1×1 conv, initially returns 0
        new_down_block_res_samples += (res_sample,)

    mid_block_res_sample = controlnet_mid_block(sample)  # also zero-conv

    return new_down_block_res_samples, mid_block_res_sample
    # These 13 tensors are injected as additive residuals into the frozen UNet decoder.
```

---

## ControlNet vs. LoRA: Side-by-Side

```
┌──────────────────────────────────┬──────────────────────────────────────┐
│           ControlNet             │               LoRA                    │
├──────────────────────────────────┼──────────────────────────────────────┤
│ WHAT it modifies                 │                                      │
│  Adds a NEW parallel branch      │  Wraps EXISTING weight matrices      │
│  alongside the frozen UNet.      │  with low-rank decompositions.       │
│  Base UNet is never touched.     │  Base weights are frozen.            │
├──────────────────────────────────┼──────────────────────────────────────┤
│ MATH                             │                                      │
│  residual_i = zero_conv_i(f_i)   │  W_eff = W_frozen + (α/r)·B@A       │
│  UNet_skip_i += residual_i       │  y = W_frozen·x + (α/r)·B·(A·x)     │
├──────────────────────────────────┼──────────────────────────────────────┤
│ INITIALIZATION                   │                                      │
│  zero_conv weights = 0           │  B = 0 (zero delta at step 0)        │
│  → zero residuals at step 0      │  A = N(0, 0.01) (for gradient flow)  │
│  → base UNet unmodified          │  → zero delta at step 0              │
├──────────────────────────────────┼──────────────────────────────────────┤
│ TRAINABLE PARAMETERS             │                                      │
│  ~360M (ControlNet encoder       │  ~3–24M depending on rank            │
│   + zero-convs)                  │  (rank-16: ~6M params)               │
├──────────────────────────────────┼──────────────────────────────────────┤
│ USE CASE                         │                                      │
│  Structural conditioning:        │  Style/concept transfer:             │
│  edges, depth, pose, keypoints.  │  artist style, character, domain.    │
│  Requires spatial feature maps.  │  Works with just text + images.      │
├──────────────────────────────────┼──────────────────────────────────────┤
│ CHECKPOINT SIZE                  │                                      │
│  ~300 MB                         │  ~8 MB (rank-16)                     │
│  (encoder + zero-convs only,     │  (A and B matrices only,             │
│   not the base UNet)             │   not the base model)                │
├──────────────────────────────────┼──────────────────────────────────────┤
│ COMPOSABILITY                    │                                      │
│  Multiple ControlNets can be     │  Multiple LoRAs can be merged:        │
│  blended at inference by         │  W = W_base + Σ_i (αᵢ/rᵢ)·Bᵢ@Aᵢ    │
│  weighting their residuals       │  Each LoRA adds to the same weight   │
├──────────────────────────────────┼──────────────────────────────────────┤
│ CODE                             │                                      │
│  miniflow/models/                │  miniflow/models/                    │
│    controlnet_wrapper.py         │    lora_wrapper.py                   │
│  scripts/train_controlnet.py     │  scripts/finetune_lora.py            │
└──────────────────────────────────┴──────────────────────────────────────┘
```

---

## Why the VAE Scaling Factor is 0.18215

After VAE encoding, all latents are multiplied by `vae.config.scaling_factor = 0.18215`.

The reason is purely numerical: the VAE encoder produces latent vectors whose empirical standard deviation is approximately 1/0.18215 ≈ 5.5. The DDPM noise scheduler adds Gaussian noise with std=1, which would be completely swamped by the latent signal — the SNR at every timestep would be miscalibrated by a factor of 30.

Multiplying by 0.18215 normalizes the latent distribution to approximately unit variance, ensuring the noise schedule produces the intended SNR curve. This constant was computed empirically on the SD1.5 training data; SDXL uses a slightly different value for its improved VAE.

The matching operation on decode: `latents = latents / vae.config.scaling_factor` before calling `vae.decode()`.
