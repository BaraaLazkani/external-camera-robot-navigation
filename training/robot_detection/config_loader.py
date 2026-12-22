"""config_loader.py — Load and resolve training config from config.yaml."""

import os
import yaml


def load_config(path: str | None = None) -> dict:
    if path is None:
        path = os.path.join(os.path.dirname(__file__), 'config.yaml')
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)
    # Expand ~ in path values
    _expand_paths(cfg)
    return cfg


def _expand_paths(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str):
                obj[k] = os.path.expanduser(v)
            else:
                _expand_paths(v)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, str):
                obj[i] = os.path.expanduser(v)
            else:
                _expand_paths(v)
