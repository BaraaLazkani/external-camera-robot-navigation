import torch
import torch.nn as nn


class RegressionMLP(nn.Module):
    def __init__(self, hidden=(128, 128, 64)):
        super().__init__()
        layers = []
        in_dim = 6
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU(inplace=True)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 3))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(cfg: dict) -> 'RegressionMLP':
    return RegressionMLP(hidden=cfg['model']['hidden'])


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
