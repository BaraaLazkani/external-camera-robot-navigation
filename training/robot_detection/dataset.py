"""
dataset.py

PyTorch dataset for robot detection.
Loads all camera COCO JSONs and merges them into a single dataset.

COCO bbox format : [x_topleft, y_topleft, w, h]  (pixels)
Training format  : [cx, cy, w, h]  normalized to [0, 1]

Each sample returns:
    image   : (3, H, W)  float [0, 1]
    target  : (4,)       [cx, cy, w, h]  normalized
    heatmap : (1, H_out, W_out)  Gaussian centred on (cx, cy)
"""

import os
import json
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from config_loader import load_config


def make_gaussian_heatmap(cx_norm: float, cy_norm: float,
                          H: int, W: int, sigma: float) -> torch.Tensor:
    """
    Build a 2-D Gaussian heatmap centred on (cx_norm, cy_norm).

    Args:
        cx_norm, cy_norm : centroid in [0, 1]
        H, W             : heatmap spatial size (rows, cols)
        sigma            : Gaussian σ in output pixels

    Returns:
        (1, H, W)  float32 in [0, 1]
    """
    xs = torch.arange(W, dtype=torch.float32)          # (W,)
    ys = torch.arange(H, dtype=torch.float32)          # (H,)
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')     # (H, W)

    cx_px = cx_norm * (W - 1)
    cy_px = cy_norm * (H - 1)

    hmap = torch.exp(-((gx - cx_px) ** 2 + (gy - cy_px) ** 2) / (2 * sigma ** 2))
    return hmap.unsqueeze(0)   # (1, H, W)


class RobotDetectionDataset(Dataset):
    """
    Loads images + COCO bboxes for all cameras listed in config.

    Args:
        cfg    : loaded config dict (from config_loader.load_config())
        split  : 'train' or 'val'
    """

    def __init__(self, cfg: dict, split: str = 'train'):
        ds_cfg = cfg['dataset']
        m_cfg  = cfg['model']
        self.cnn_w      = m_cfg['input_width']
        self.cnn_h      = m_cfg['input_height']
        self.hmap_h     = self.cnn_h // 8   # 3 stride-2 ops → 8× downsampled
        self.hmap_w     = self.cnn_w  // 8
        self.hmap_sigma = m_cfg.get('heatmap_sigma', 3.0)
        self.augment    = cfg['training']['augmentation'] and (split == 'train')
        self.aug_cfg    = cfg['training']['augmentation']
        data_dir        = ds_cfg['data_dir']

        all_samples = []
        for cam in ds_cfg['cameras']:
            ann_path = os.path.join(data_dir, 'annotations', f'{cam}.json')
            with open(ann_path, 'r') as f:
                coco = json.load(f)

            id2file = {img['id']: img['file_name'] for img in coco['images']}
            id2dim  = {img['id']: (img['width'], img['height'])
                       for img in coco['images']}

            for ann in coco['annotations']:
                img_id = ann['image_id']
                W, H   = id2dim[img_id]
                bx, by, bw, bh = ann['bbox']

                cx = (bx + bw / 2.0) / W
                cy = (by + bh / 2.0) / H
                nw = bw / W
                nh = bh / H

                img_path = os.path.join(data_dir, 'images', id2file[img_id])
                all_samples.append((img_path, [cx, cy, nw, nh]))

        rng = random.Random(ds_cfg['seed'])
        rng.shuffle(all_samples)
        n_val = int(len(all_samples) * ds_cfg['val_fraction'])
        self.samples = all_samples[:n_val] if split == 'val' else all_samples[n_val:]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, (cx, cy, nw, nh) = self.samples[idx]

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[1] != self.cnn_w or img.shape[0] != self.cnn_h:
            img = cv2.resize(img, (self.cnn_w, self.cnn_h), interpolation=cv2.INTER_LINEAR)

        if self.augment:
            img, cx, cy, nw, nh = self._augment(img, cx, cy, nw, nh)

        tensor  = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255.0
        target  = torch.tensor([cx, cy, nw, nh], dtype=torch.float32)
        heatmap = make_gaussian_heatmap(cx, cy, self.hmap_h, self.hmap_w, self.hmap_sigma)

        return tensor, target, heatmap

    def _augment(self, img: np.ndarray, cx, cy, nw, nh):
        aug = self.aug_cfg

        if aug.get('horizontal_flip') and random.random() < 0.5:
            img = img[:, ::-1, :]
            cx  = 1.0 - cx

        img = img.astype(np.float32)

        if aug.get('color_jitter'):
            img *= random.uniform(0.80, 1.20)
            mean = img.mean()
            img  = (img - mean) * random.uniform(0.85, 1.15) + mean
            img_u8 = np.clip(img, 0, 255).astype(np.uint8)
            hsv    = cv2.cvtColor(img_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[..., 1] *= random.uniform(0.80, 1.20)
            hsv    = np.clip(hsv, 0, 255).astype(np.uint8)
            img    = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32)

        if aug.get('gaussian_noise'):
            img += np.random.normal(0, random.uniform(0, 6), img.shape)

        img = np.clip(img, 0, 255).astype(np.uint8)
        cx  = float(np.clip(cx, 1e-3, 1 - 1e-3))
        cy  = float(np.clip(cy, 1e-3, 1 - 1e-3))
        nw  = float(np.clip(nw, 1e-3, 1.0))
        nh  = float(np.clip(nh, 1e-3, 1.0))
        return img, cx, cy, nw, nh
