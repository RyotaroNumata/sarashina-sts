"""重みの読み込み。公開用の .safetensors (設定はメタデータの "config" に JSON で入っている) と、学習の出力の .pt の両方を読む"""
from __future__ import annotations

import json
from pathlib import Path

import torch


def load_ckpt(path, map_location="cpu") -> dict:
    """→ {"model": state_dict, "kind": ..., そのほかの設定}"""
    if Path(path).suffix != ".safetensors":
        return torch.load(path, map_location=map_location, weights_only=True, mmap=True)
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device=str(map_location)) as f:
        conf = json.loads(f.metadata()["config"])
        return {**conf, "model": {k: f.get_tensor(k) for k in f.keys()}}
