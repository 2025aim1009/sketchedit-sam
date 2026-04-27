
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


# ════════════════════════════════════════════════════════════════
#  Helper Functions
# ════════════════════════════════════════════════════════════════

def random_region(img_size=256, min_frac=0.20, max_frac=0.50):
    region_w = int(np.random.uniform(min_frac, max_frac) * img_size)
    region_h = int(np.random.uniform(min_frac, max_frac) * img_size)
    x1 = np.random.randint(0, img_size - region_w)
    y1 = np.random.randint(0, img_size - region_h)
    return x1, y1, x1 + region_w, y1 + region_h


def apply_local_warp(image_np, bbox, strength=12):
    x1, y1, x2, y2 = bbox
    warped = image_np.copy()
    region = image_np[y1:y2, x1:x2].copy()
    rh, rw = region.shape[:2]

    dx = cv2.GaussianBlur(
        np.random.uniform(-strength, strength, (rh, rw)).astype(np.float32),
        (21, 21), 0)
    dy = cv2.GaussianBlur(
        np.random.uniform(-strength, strength, (rh, rw)).astype(np.float32),
        (21, 21), 0)

    gx, gy = np.meshgrid(np.arange(rw, dtype=np.float32),
                         np.arange(rh, dtype=np.float32))
    map_x  = np.clip(gx + dx, 0, rw - 1)
    map_y  = np.clip(gy + dy, 0, rh - 1)

    warped[y1:y2, x1:x2] = cv2.remap(
        region, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT)
    return warped


def extract_sketch_canny(image_np, bbox, low=50, high=120):
    x1, y1, x2, y2 = bbox
    gray    = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    edges   = cv2.Canny(gray, low, high)
    partial = np.zeros_like(edges, dtype=np.float32)
    partial[y1:y2, x1:x2] = edges[y1:y2, x1:x2].astype(np.float32) / 255.0
    return partial


def regional_dropout(x_sty_np, bbox, dropout_prob=0.5):
    x1, y1, x2, y2 = bbox
    dropped = x_sty_np.copy()
    rh, rw  = y2 - y1, x2 - x1
    ph, pw  = max(rh // 4, 1), max(rw // 4, 1)
    for py in range(y1, y2, ph):
        for px in range(x1, x2, pw):
            if np.random.rand() < dropout_prob:
                dropped[py:py+ph, px:px+pw] = 0.0
    return dropped


# ════════════════════════════════════════════════════════════════
#  Training Dataset
# ════════════════════════════════════════════════════════════════

class CelebAHQTrainDataset(Dataset):
    def __init__(self, root_dir, img_size=256, warp_strength=12):
        self.root_dir      = root_dir
        self.img_size      = img_size
        self.warp_strength = warp_strength

        valid = ('.jpg', '.jpeg', '.png')
        self.paths = sorted([
            os.path.join(root_dir, f)
            for f in os.listdir(root_dir)
            if f.lower().endswith(valid)
        ])
        if len(self.paths) == 0:
            raise RuntimeError(f"No images found in {root_dir}")

        print(f"[TrainDataset] {len(self.paths)} images | "
              f"size={img_size} | warp_strength={warp_strength}")

        self.to_tensor = transforms.ToTensor()
        self.normalise = transforms.Normalize([0.5]*3, [0.5]*3)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        # Load & resize
        img_pil = Image.open(self.paths[idx]).convert('RGB')
        img_pil = img_pil.resize((self.img_size, self.img_size), Image.BILINEAR)
        img_np  = np.array(img_pil, dtype=np.uint8)

        # Random region + warp + sketch
        bbox         = random_region(self.img_size)
        x1,y1,x2,y2 = bbox
        warped_np    = apply_local_warp(img_np, bbox, self.warp_strength)
        sketch_np    = extract_sketch_canny(warped_np, bbox)

        # GT mask (1 inside bbox)
        mask_np              = np.zeros((self.img_size, self.img_size), dtype=np.float32)
        mask_np[y1:y2, x1:x2] = 1.0

        # Style and static regions
        img_f32  = img_np.astype(np.float32) / 255.0
        x_sty_np = regional_dropout(img_f32 * mask_np[:,:,None], bbox)
        x_sta_np = img_f32 * (1.0 - mask_np[:,:,None])

        # To tensors
        def hwc_to_t(arr):
            return torch.from_numpy(arr).permute(2,0,1) * 2.0 - 1.0

        return {
            'image'  : self.normalise(self.to_tensor(img_pil)),
            'warped' : self.normalise(self.to_tensor(Image.fromarray(warped_np))),
            'sketch' : torch.from_numpy(sketch_np).unsqueeze(0),
            'mask'   : torch.from_numpy(mask_np).unsqueeze(0),
            'x_sty'  : hwc_to_t(x_sty_np),
            'x_sta'  : hwc_to_t(x_sta_np),
            'bbox'   : torch.tensor(list(bbox), dtype=torch.int32),
        }


# ════════════════════════════════════════════════════════════════
#  Inference Dataset (real hand-drawn sketches)
# ════════════════════════════════════════════════════════════════

class SketchInferenceDataset(Dataset):
    def __init__(self, test_root, img_size=256):
        self.img_size   = img_size
        self.image_dir  = os.path.join(test_root, 'images')
        self.sketch_dir = os.path.join(test_root, 'sketches')

        valid = ('.jpg', '.jpeg', '.png')
        self.filenames = sorted([
            f for f in os.listdir(self.image_dir)
            if f.lower().endswith(valid)
        ])
        if len(self.filenames) == 0:
            raise RuntimeError(f"No images in {self.image_dir}")

        print(f"[InferenceDataset] {len(self.filenames)} test samples")
        self.to_tensor = transforms.ToTensor()
        self.normalise = transforms.Normalize([0.5]*3, [0.5]*3)

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname     = self.filenames[idx]
        stem      = os.path.splitext(fname)[0]

        img_pil   = Image.open(
            os.path.join(self.image_dir, fname)).convert('RGB')
        img_pil   = img_pil.resize((self.img_size, self.img_size), Image.BILINEAR)
        img_np    = np.array(img_pil, dtype=np.uint8)

        sk_path   = os.path.join(self.sketch_dir, stem + '.png')
        if not os.path.exists(sk_path):
            sk_path = os.path.join(self.sketch_dir, stem + '.jpg')

        sk_pil    = Image.open(sk_path).convert('L')
        sk_pil    = sk_pil.resize((self.img_size, self.img_size), Image.NEAREST)
        sketch_np = (np.array(sk_pil) > 127).astype(np.float32)

        return {
            'image'     : self.normalise(self.to_tensor(img_pil)),
            'sketch'    : torch.from_numpy(sketch_np).unsqueeze(0),
            'image_np'  : img_np,
            'sketch_np' : sketch_np,
            'filename'  : fname,
        }


# ════════════════════════════════════════════════════════════════
#  DataLoader Factories
# ════════════════════════════════════════════════════════════════

def get_train_loader(root_dir, batch_size=8, img_size=256,
                     num_workers=2, warp_strength=12):
    dataset = CelebAHQTrainDataset(root_dir, img_size, warp_strength)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True,
                      num_workers=num_workers, pin_memory=True, drop_last=True)


def get_test_loader(test_root, img_size=256, num_workers=2):
    dataset = SketchInferenceDataset(test_root, img_size)
    return DataLoader(dataset, batch_size=1, shuffle=False,
                      num_workers=num_workers, pin_memory=True)
