
import numpy as np
import torch
from segment_anything import sam_model_registry, SamPredictor


# ════════════════════════════════════════════════════════════════
#  Load SAM (call once, reuse everywhere)
# ════════════════════════════════════════════════════════════════

def load_sam(checkpoint_path, device='cuda'):
    """
    Load SAM ViT-B, freeze all weights, return predictor.
    SAM is NEVER trained — only used for mask prediction.
    """
    print(f"[SAM] Loading from {checkpoint_path} ...")
    sam = sam_model_registry["vit_b"](checkpoint=checkpoint_path)
    sam.to(device)
    sam.eval()

    for param in sam.parameters():
        param.requires_grad = False

    predictor = SamPredictor(sam)
    print(f"[SAM] Ready on {device} ✅")
    return predictor


# ════════════════════════════════════════════════════════════════
#  Sketch → SAM Prompts  (THE CORE NOVELTY)
# ════════════════════════════════════════════════════════════════

def sketch_to_prompts(sketch_np, min_pixels=10):
    """
    Convert sketch strokes into SAM prompts.

    Extracts two prompt types from stroke pixels:
      1. Centroid point → tells SAM WHERE to focus
      2. Bounding box   → tells SAM the REGION boundary

    Using both together gives much better masks than either alone.

    Args:
        sketch_np  : H×W float32 [0,1]  (1=stroke, 0=background)
        min_pixels : reject sketches with too few strokes

    Returns:
        point_coords : (1,2) float32  [cx, cy]
        point_labels : (1,)  int32    [1]  (foreground)
        box          : (4,)  float32  [x1,y1,x2,y2]
        is_valid     : bool
    """
    stroke_pixels = np.argwhere(sketch_np > 0.5)  # (N,2) in (row,col)

    if len(stroke_pixels) < min_pixels:
        return None, None, None, False

    # Centroid: mean of all stroke pixels (row,col) → flip to (x,y)
    cy = float(stroke_pixels[:, 0].mean())
    cx = float(stroke_pixels[:, 1].mean())
    point_coords = np.array([[cx, cy]], dtype=np.float32)
    point_labels = np.array([1],        dtype=np.int32)

    # Bounding box with 5% padding
    H, W  = sketch_np.shape
    pad   = max(int(0.05 * H), 5)
    y_min, y_max = int(stroke_pixels[:,0].min()), int(stroke_pixels[:,0].max())
    x_min, x_max = int(stroke_pixels[:,1].min()), int(stroke_pixels[:,1].max())
    box = np.array([
        max(0,     x_min - pad),
        max(0,     y_min - pad),
        min(W - 1, x_max + pad),
        min(H - 1, y_max + pad),
    ], dtype=np.float32)

    return point_coords, point_labels, box, True


# ════════════════════════════════════════════════════════════════
#  Full Prediction Pipeline
# ════════════════════════════════════════════════════════════════

def predict_mask_with_sam(predictor, image_np, sketch_np, min_pixels=10):
    """
    sketch → prompts → SAM → best binary mask

    Args:
        predictor  : SamPredictor from load_sam()
        image_np   : H×W×3 uint8
        sketch_np  : H×W float32 [0,1]

    Returns:
        mask_np  : H×W float32 [0,1]
        is_valid : bool
    """
    point_coords, point_labels, box, is_valid = sketch_to_prompts(
        sketch_np, min_pixels)

    if not is_valid:
        H, W = sketch_np.shape
        return np.zeros((H, W), dtype=np.float32), False

    # Encode image with SAM ViT backbone
    predictor.set_image(image_np)

    # Predict — SAM returns 3 candidates, we pick highest score
    masks, scores, _ = predictor.predict(
        point_coords     = point_coords,
        point_labels     = point_labels,
        box              = box,
        multimask_output = True
    )

    best_mask = masks[int(scores.argmax())].astype(np.float32)
    return best_mask, True


# ════════════════════════════════════════════════════════════════
#  Batch Helper  (inference time)
# ════════════════════════════════════════════════════════════════

def get_masks_for_batch(predictor, images_np, sketches_np, device='cuda'):
    """
    Run SAM on every sample in a batch.
    Returns (N,1,H,W) float32 tensor.
    """
    mask_list = []

    for img_np, sk_np in zip(images_np, sketches_np):
        mask_np, is_valid = predict_mask_with_sam(predictor, img_np, sk_np)

        if not is_valid:
            # Fallback: bbox of sketch strokes as mask
            H, W     = sk_np.shape
            mask_np  = np.zeros((H, W), dtype=np.float32)
            ys, xs   = np.where(sk_np > 0)
            if len(ys) > 0:
                mask_np[ys.min():ys.max(), xs.min():xs.max()] = 1.0

        mask_list.append(mask_np)

    masks_np = np.stack(mask_list, axis=0)               # (N,H,W)
    return torch.from_numpy(masks_np).unsqueeze(1).to(device)  # (N,1,H,W)


# ════════════════════════════════════════════════════════════════
#  Training Helper  (bbox → mask, faster than SAM)
# ════════════════════════════════════════════════════════════════

def bbox_to_mask(bbox_tensor, img_size=256, device='cuda'):
    """
    Convert batch of bboxes → binary masks.
    Used DURING TRAINING — we already know the exact region
    from random_region(), so no need to run SAM every step.

    SAM is used at INFERENCE on real sketches.

    Args:
        bbox_tensor : (N,4) int tensor [x1,y1,x2,y2]

    Returns:
        masks : (N,1,H,W) float32
    """
    N     = bbox_tensor.shape[0]
    masks = torch.zeros(N, 1, img_size, img_size,
                        dtype=torch.float32, device=device)
    for i in range(N):
        x1, y1, x2, y2 = bbox_tensor[i].tolist()
        masks[i, 0, int(y1):int(y2), int(x1):int(x2)] = 1.0
    return masks
