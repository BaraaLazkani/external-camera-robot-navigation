import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


CAMERAS = ['cam1', 'cam2', 'cam3']


def _load_and_resize(path: str, w: int, h: int) -> np.ndarray:
    """Read BGR image, convert to RGB float32 [0,1], resize to (h, w)."""
    img = cv2.imread(path)
    if img is None:
        return np.zeros((h, w, 3), dtype=np.float32)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    return img.astype(np.float32) / 255.0


def _augment(img: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
    """Mild brightness and contrast jitter, applied independently per camera."""
    if random.random() > 0.5:
        img = img * random.uniform(1.0 - brightness, 1.0 + brightness)
    if random.random() > 0.5:
        mean = img.mean()
        img = mean + (img - mean) * random.uniform(1.0 - contrast, 1.0 + contrast)
    return np.clip(img, 0.0, 1.0)


class MultiViewDataset(Dataset):
    """
    Each sample is a triplet of resized RGB images (one per camera)
    paired with a ground-truth XYZ position.

    samples  : list of dicts with keys 'images' and 'gt' (from samples.json)
    data_dir : root of data/triangulation — image paths are relative to data_dir/images/
    """

    def __init__(self, samples: list, data_dir: str, img_w: int, img_h: int,
                 augment: bool = False, brightness: float = 0.3, contrast: float = 0.3):
        self.samples    = samples
        self.images_dir = os.path.join(data_dir, 'images')
        self.img_w      = img_w
        self.img_h      = img_h
        self.augment    = augment
        self.brightness = brightness
        self.contrast   = contrast

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]

        imgs = []
        for cam in CAMERAS:
            rel = s['images'][cam]          # e.g. 'cam1/00042.jpg'
            path = os.path.join(self.images_dir, rel)
            img = _load_and_resize(path, self.img_w, self.img_h)
            if self.augment:
                img = _augment(img, self.brightness, self.contrast)
            imgs.append(torch.from_numpy(img.transpose(2, 0, 1)))  # (3, H, W)

        imgs_stack = torch.stack(imgs, dim=0)   # (n_cams, 3, H, W)
        xyz = torch.tensor(
            [s['gt']['x'], s['gt']['y'], s['gt']['z']], dtype=torch.float32
        )
        return imgs_stack, xyz
