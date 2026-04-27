
"""
inference.py  —  SketchEdit-SAM Project
-----------------------------------------
Run the full pipeline on real hand-drawn sketches.
This is where SAM is actually used for masking.
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

from models.style_encoder import StyleEncoder
from models.generator     import Generator
from models.sam_bridge    import load_sam, predict_mask_with_sam


# ════════════════════════════════════════════════════════════════
#  Load trained models
# ════════════════════════════════════════════════════════════════

def load_models(ckpt_path, device='cuda'):
    style_enc = StyleEncoder(style_dim=256).to(device)
    generator = Generator(style_dim=256, base_ch=64).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    style_enc.load_state_dict(ckpt['style_enc'])
    generator.load_state_dict(ckpt['generator'])

    style_enc.eval()
    generator.eval()
    print(f"[Models] Loaded from {ckpt_path} ✅")
    return style_enc, generator


# ════════════════════════════════════════════════════════════════
#  Single image inference
# ════════════════════════════════════════════════════════════════

def run_inference(image_np, sketch_np, style_enc, generator,
                  predictor, device='cuda'):
    """
    Full pipeline: image + sketch → SAM mask → edited image

    Args:
        image_np  : H×W×3 uint8
        sketch_np : H×W float32 [0,1]
        style_enc : trained StyleEncoder
        generator : trained Generator
        predictor : SAM predictor

    Returns:
        result dict with all intermediate outputs
    """
    H, W = image_np.shape[:2]

    # ── Step 1: SAM generates mask from sketch ─────────────────
    mask_np, is_valid = predict_mask_with_sam(predictor, image_np, sketch_np)

    if not is_valid:
        print("⚠️  Sketch too sparse, using bounding box fallback")
        ys, xs  = np.where(sketch_np > 0)
        mask_np = np.zeros((H, W), dtype=np.float32)
        if len(ys) > 0:
            mask_np[ys.min():ys.max(), xs.min():xs.max()] = 1.0

    # ── Step 2: Prepare tensors ────────────────────────────────
    normalise = transforms.Normalize([0.5]*3, [0.5]*3)
    to_tensor = transforms.ToTensor()

    img_pil  = Image.fromarray(image_np).resize((256, 256))
    image_t  = normalise(to_tensor(img_pil)).unsqueeze(0).to(device)

    mask_t   = torch.from_numpy(
                   mask_np).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,H,W)
    sketch_t = torch.from_numpy(
                   sketch_np).unsqueeze(0).unsqueeze(0).to(device) # (1,1,H,W)

    # ── Step 3: Compute style and static regions ───────────────
    x_sty = image_t * mask_t          # style region
    x_sta = image_t * (1.0 - mask_t)  # static region

    # ── Step 4: Forward pass ───────────────────────────────────
    with torch.no_grad():
        vsty       = style_enc(x_sty, mask_t)
        y0, y1, y  = generator(image_t, x_sta, mask_t,
                               sketch_t, vsty, style_enc)

    # ── Step 5: Denormalise outputs ────────────────────────────
    def to_np(t):
        return (t.squeeze(0).permute(1,2,0).cpu().numpy()
                * 0.5 + 0.5).clip(0, 1)

    return {
        'original' : image_np.astype(np.float32) / 255.0,
        'sketch'   : sketch_np,
        'mask'     : mask_np,
        'x_sta'    : to_np(x_sta),
        'coarse'   : to_np(y0),
        'refined'  : to_np(y1),
        'final'    : to_np(y),
    }


# ════════════════════════════════════════════════════════════════
#  Visualise result
# ════════════════════════════════════════════════════════════════

def visualise_result(result, save_path=None):
    """Show all stages in one figure."""
    keys    = ['original', 'sketch', 'mask', 'x_sta', 'coarse', 'refined', 'final']
    titles  = ['Original', 'Sketch', 'SAM Mask', 'Static Region',
               'Coarse G0', 'Refined G1', 'Final Output']
    cmaps   = [None, 'gray', 'gray', None, None, None, None]

    fig, axes = plt.subplots(1, 7, figsize=(24, 4))
    for ax, key, title, cmap in zip(axes, keys, titles, cmaps):
        ax.imshow(result[key], cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis('off')

    plt.suptitle('SketchEdit-SAM — Inference Result', fontsize=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        print(f"Saved → {save_path}")
    plt.show()
