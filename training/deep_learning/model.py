"""
model.py — LearnableTriangulationNet

Architecture per camera (input: 160×120):
  Stem    Conv(3→8,  3×3, s=2) + BN + ReLU6   → 80×60
  Block1  DWSep(8→16,  s=2)                    → 40×30
  Block2  DWSep(16→32, s=2)                    → 20×15
  Block3  DWSep(32→48, s=1)                    → 20×15
  SE(48)  channel attention
  Extra   DWSep(48→48, s=1)                    → 20×15
  Head    Conv(48→1,   1×1)                    → heatmap 20×15
  SoftArgmax                                   → (cx, cy) in [0,1]

All three cameras share the same backbone weights.
Per-camera (cx,cy) are converted to pixel coords (u=cx*640, v=cy*480)
and fed into a differentiable DLT layer whose P matrices are fixed,
pre-calibrated constants registered as non-trainable buffers.
Gradients flow: 3D MSE → DLT → soft-argmax → heatmap head → backbone.

Building blocks are identical to RobotLocNet v2 (same codebase).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_CAM_W = 640.0   # original camera resolution — P matrices are calibrated to this
_CAM_H = 480.0


# ── Building blocks (identical to RobotLocNet v2) ─────────────────────────────

class _DWSep(nn.Module):
    """Depthwise-separable conv: DW → PW → BN → ReLU6."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.dw  = nn.Conv2d(in_ch, in_ch,  3, stride, 1, groups=in_ch, bias=False)
        self.pw  = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn  = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class _SE(nn.Module):
    """Squeeze-and-Excitation channel attention."""
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(ch // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(ch, mid), nn.ReLU(inplace=True),
            nn.Linear(mid, ch), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x).view(x.size(0), -1, 1, 1)


def soft_argmax2d(heatmap_logits: torch.Tensor):
    """
    Differentiable spatial argmax — identical to RobotLocNet.
    heatmap_logits: (B, 1, H, W)
    Returns: cx, cy — each (B,) in [0, 1]
    """
    B, _, H, W = heatmap_logits.shape
    w  = F.softmax(heatmap_logits.reshape(B, -1), dim=-1).reshape(B, 1, H, W)
    xs = torch.linspace(0, 1, W, device=heatmap_logits.device)
    ys = torch.linspace(0, 1, H, device=heatmap_logits.device)
    cx = (w.sum(2) * xs).sum(-1).squeeze(1)
    cy = (w.sum(3) * ys).sum(-1).squeeze(1)
    return cx, cy


# ── Differentiable DLT triangulation ──────────────────────────────────────────

def dlt_triangulate(uvs_px: torch.Tensor, Ps: torch.Tensor) -> torch.Tensor:
    """
    Cross-product DLT — the same formulation as localization/methods/dlt.py
    but implemented in PyTorch so gradients flow back through the 2D estimates.

    uvs_px : (B, n_cams, 2)  pixel coordinates in original 640×480 space
    Ps     : (n_cams, 3, 4)  projection matrices (registered buffer, no grad)
    Returns: (B, 3)          world XYZ in metres
    """
    B, N, _ = uvs_px.shape
    rows = []
    for i in range(N):
        u  = uvs_px[:, i, 0:1]              # (B, 1)
        v  = uvs_px[:, i, 1:2]              # (B, 1)
        P1 = Ps[i, 0:1]                     # (1, 4)
        P2 = Ps[i, 1:2]
        P3 = Ps[i, 2:3]
        rows.append(u * P3 - P1)            # (B, 4)
        rows.append(v * P3 - P2)            # (B, 4)
    A        = torch.stack(rows, dim=1)     # (B, 2N, 4)
    _, _, Vt = torch.linalg.svd(A, full_matrices=False)
    X_h      = Vt[:, -1, :]                 # (B, 4) — null space
    xyz      = X_h[:, :3] / (X_h[:, 3:4] + 1e-8)
    return xyz                              # (B, 3)


# ── GT projection helper ───────────────────────────────────────────────────────

def project_gt(xyz_gt: torch.Tensor, Ps: torch.Tensor) -> torch.Tensor:
    """
    Project ground-truth 3D positions into each camera to get GT 2D coords.
    Used for auxiliary heatmap and coordinate supervision during training.

    xyz_gt : (B, 3)
    Ps     : (N, 3, 4)
    Returns: (B, N, 2)  normalised pixel coords [0, 1]
    """
    B = xyz_gt.shape[0]
    ones  = torch.ones(B, 1, device=xyz_gt.device, dtype=xyz_gt.dtype)
    xyz_h = torch.cat([xyz_gt, ones], dim=1)       # (B, 4)
    out   = []
    for i in range(Ps.shape[0]):
        uvw = (Ps[i] @ xyz_h.T).T                  # (B, 3)
        u   = uvw[:, 0] / (uvw[:, 2] + 1e-8)
        v   = uvw[:, 1] / (uvw[:, 2] + 1e-8)
        out.append(torch.stack([u / _CAM_W, v / _CAM_H], dim=1))   # (B, 2)
    return torch.stack(out, dim=1)                 # (B, N, 2)


# ── GT heatmap builder ─────────────────────────────────────────────────────────

def make_gt_heatmaps(uvs_gt_norm: torch.Tensor,
                     H_out: int, W_out: int, sigma: float) -> torch.Tensor:
    """
    Build Gaussian heatmaps at GT 2D positions for auxiliary supervision.

    uvs_gt_norm : (B, N, 2)  normalised [0,1]
    Returns     : (B, N, 1, H_out, W_out)
    """
    B, N, _ = uvs_gt_norm.shape
    device  = uvs_gt_norm.device
    xs = torch.arange(W_out, device=device, dtype=torch.float32)
    ys = torch.arange(H_out, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')             # (H, W)

    cx_px = uvs_gt_norm[:, :, 0] * (W_out - 1)                 # (B, N)
    cy_px = uvs_gt_norm[:, :, 1] * (H_out - 1)

    dx = gx - cx_px.unsqueeze(-1).unsqueeze(-1)                 # (B, N, H, W)
    dy = gy - cy_px.unsqueeze(-1).unsqueeze(-1)
    return torch.exp(-(dx ** 2 + dy ** 2) / (2 * sigma ** 2)).unsqueeze(2)  # (B,N,1,H,W)


# ── Main model ─────────────────────────────────────────────────────────────────

class LearnableTriangulationNet(nn.Module):
    """
    Train mode  → (xyz, uvs_norm, hmap_logits)
    Eval mode   → xyz only
    """

    def __init__(self, Ps: np.ndarray, channels: tuple = (8, 16, 32, 48)):
        super().__init__()
        self.register_buffer('Ps', torch.from_numpy(Ps).float())

        c0, c1, c2, c3 = channels
        self.stem = nn.Sequential(
            nn.Conv2d(3, c0, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU6(inplace=True),
        )
        self.blocks = nn.Sequential(
            _DWSep(c0, c1, stride=2),
            _DWSep(c1, c2, stride=2),
            _DWSep(c2, c3, stride=1),
        )
        self.se    = _SE(c3)
        self.extra = _DWSep(c3, c3, stride=1)
        self.hmap  = nn.Conv2d(c3, 1, 1)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.se(x)
        return self.extra(x)

    def forward(self, imgs: torch.Tensor):
        """imgs: (B, n_cams, 3, H, W)"""
        B, N, C, H, W = imgs.shape

        feats       = self._encode(imgs.view(B * N, C, H, W))      # (B*N, c3, h, w)
        hmap_logits = self.hmap(feats)                              # (B*N, 1, h, w)

        cx, cy      = soft_argmax2d(hmap_logits)                    # (B*N,) each
        uvs_norm    = torch.stack([cx, cy], dim=1).view(B, N, 2)    # (B, N, 2) in [0,1]
        uvs_px      = uvs_norm * uvs_norm.new_tensor([_CAM_W, _CAM_H])

        xyz = dlt_triangulate(uvs_px, self.Ps)                      # (B, 3)

        if self.training:
            _, _, h, w = hmap_logits.shape
            return xyz, uvs_norm, hmap_logits.view(B, N, 1, h, w)
        return xyz


def build_model(cfg: dict, Ps: np.ndarray) -> LearnableTriangulationNet:
    return LearnableTriangulationNet(
        Ps=Ps,
        channels=tuple(cfg['model']['channels']),
    )


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
