"""
model.py — RobotLocNet v2 (heatmap)

Architecture (640×480 input):
  Stem      Conv(3→8,  3×3, s=2)        → 320×240
  Block1    DWSep(8→16,  s=2)           → 160×120
  Block2    DWSep(16→32, s=2)           → 80×60
  Block3    DWSep(32→48, s=1)           → 80×60
  SE(48)    channel attention
  Block4    DWSep(48→48, s=1)           → 80×60
  HmapHead  Conv(48→1,  1×1)            → 1×60×80  heatmap logits
  SoftArgmax                            → cx, cy ∈ [0,1]
  SizeHead  GAP → FC(48→32→2) Sigmoid   → w, h  ∈ [0,1]
  Output    [cx, cy, w, h]

Building blocks
───────────────
• Depthwise-separable convolution  (MobileNetV1, Howard et al. 2017)
• SE channel attention              (SENet,       Hu et al. CVPR 2018)
• Heatmap + soft-argmax            (SimpleBaseline, Xiao et al. ECCV 2018)
  — avoids spatial compression; gives sub-pixel centroid accuracy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Building blocks ──────────────────────────────────────────────────────────

class _DWSep(nn.Module):
    """Depthwise-separable conv — DW → PW → BN → ReLU6."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.dw  = nn.Conv2d(in_ch, in_ch,  3, stride, 1, groups=in_ch, bias=False)
        self.pw  = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn  = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class _SE(nn.Module):
    """Squeeze-and-Excitation channel attention (Hu et al. 2018)."""
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(ch // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x).view(x.size(0), -1, 1, 1)


# ── Soft-argmax ───────────────────────────────────────────────────────────────

def soft_argmax2d(heatmap_logits: torch.Tensor):
    """
    Differentiable spatial argmax.

    Args:
        heatmap_logits: (B, 1, H, W)  raw conv output

    Returns:
        cx, cy — each (B,) in [0, 1]

    Softmax over the flattened spatial dims makes the distribution peaky
    and the weighted average gives a sub-pixel centroid estimate.
    """
    B, _, H, W = heatmap_logits.shape
    weights = F.softmax(heatmap_logits.reshape(B, -1), dim=-1).reshape(B, 1, H, W)

    xs = torch.linspace(0, 1, W, device=heatmap_logits.device)   # (W,)
    ys = torch.linspace(0, 1, H, device=heatmap_logits.device)   # (H,)

    cx = (weights.sum(dim=2) * xs).sum(dim=-1).squeeze(1)        # (B,)
    cy = (weights.sum(dim=3) * ys).sum(dim=-1).squeeze(1)        # (B,)
    return cx, cy


# ── Model ─────────────────────────────────────────────────────────────────────

class RobotDetectorCNN(nn.Module):
    """
    Input  : (B, 3, H, W)  float [0,1]
    Output : (B, 4)         [cx, cy, w, h]  normalized [0,1]

    During training (model.train()):  returns (pred, heatmap_sigmoid)
      pred            — (B, 4)  [cx, cy, w, h]
      heatmap_sigmoid — (B, 1, H_out, W_out)  sigmoid of logits, used for MSE loss

    During eval/export (model.eval()):  returns pred only — (B, 4)
    """

    def __init__(self, channels=None, se_reduction=4, dropout=0.25):
        super().__init__()
        if channels is None:
            channels = [8, 16, 32, 48]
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
        self.se    = _SE(c3, reduction=se_reduction)
        self.extra = _DWSep(c3, c3, stride=1)

        # Heatmap head — 1×1 conv keeps full 80×60 spatial resolution
        self.hmap_head = nn.Conv2d(c3, 1, 1)

        # Size head — global context is fine for w, h
        self.size_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c3, 32),
            nn.ReLU6(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, 2),
            nn.Sigmoid(),
        )

        # w, h start near 0.08  (sigmoid(−2.4) ≈ 0.083)
        with torch.no_grad():
            self.size_head[-2].bias[0] = -2.4
            self.size_head[-2].bias[1] = -2.4

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.se(x)
        x = self.extra(x)

        hmap_logits = self.hmap_head(x)           # (B, 1, H_out, W_out)
        cx, cy      = soft_argmax2d(hmap_logits)  # both (B,)
        wh          = self.size_head(x)            # (B, 2)

        pred = torch.stack([cx, cy, wh[:, 0], wh[:, 1]], dim=1)  # (B, 4)

        if self.training:
            return pred, torch.sigmoid(hmap_logits)
        return pred


# ── Utilities ─────────────────────────────────────────────────────────────────

def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(cfg: dict) -> RobotDetectorCNN:
    m = cfg['model']
    return RobotDetectorCNN(
        channels     = m.get('channels',    [8, 16, 32, 48]),
        se_reduction = m.get('se_reduction', 4),
        dropout      = m.get('dropout',      0.25),
    )


if __name__ == '__main__':
    from config_loader import load_config
    cfg = load_config()
    m   = build_model(cfg)
    H, W = cfg['model']['input_height'], cfg['model']['input_width']

    m.train()
    pred, hmap = m(torch.randn(1, 3, H, W))
    print(f'[train] pred : {tuple(pred.shape)}   hmap : {tuple(hmap.shape)}')

    m.eval()
    with torch.no_grad():
        out = m(torch.randn(1, 3, H, W))
    print(f'[eval]  out  : {tuple(out.shape)}')
    print(f'Params : {count_params(m):,}')
