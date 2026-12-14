"""Voicer (66.5M): LM の内部状態 h から、自分の声 (DACVAE の潜在表現) を 1 マスずつ作る小型 TTS。

1 マス (80 ms) j ごと:
  入力  h(j+1 .. j+K+1) の窓 (K = delay、LM の h_layers 層目の出力を rms_norm → LayerNorm → 連結して射影)
        + 1 マス前の自分の声 patch(j-1) (j = 0 は audio_start)
  → 因果 Transformer (RoPE、窓付き注意) → z(j)
  ヘッドの条件 c(j) = z(j) + short(直前の声 patch(j-P .. j-1) を連結して射影)
  → FlowHead (rectified flow) で patch(j)。CFG は「h あり / なし (null_text)」の 2 本を並べる。
推論は engine.StreamVoicerKV (KV キャッシュ + CUDA graph) が 1 マスずつ計算する。ここは重みの入れ物。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from sarashina_sts.ckpt import load_ckpt
from sarashina_sts.parts import LAT_DIM, PATCH, FlowHead

PD = PATCH * LAT_DIM


def rope(x, pos):
    """x [B,H,S,Dh]、pos [S] → 回転を掛けた x"""
    Dh = x.shape[-1]
    half = Dh // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / half)
    ang = pos.float()[:, None] * freqs[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Block(nn.Module):
    def __init__(self, d, heads, ffn=4):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, ffn * d), nn.GELU(), nn.Linear(ffn * d, d))


class Voicer(nn.Module):
    def __init__(self, conf: dict):
        super().__init__()
        c = self.conf = dict(conf)
        assert c.get("src") == "h" and c.get("h_layers"), "入力が LM の h の Voicer (src=h)"
        assert not c.get("hold"), "hold は未対応"
        d, E, K = c["d"], c["d_wte"], c["delay"]
        self.wte = nn.Embedding(c["vocab"], E)                      # 学習時の名残 (src=h では使わない。重みを strict に読むため)
        self.h_proj = nn.Linear((K + 1) * len(c["h_layers"]) * E, d)
        self.null_text = nn.Parameter(torch.zeros(d))              # CFG の「h なし」
        self.audio_proj = nn.Linear(PD, d)
        self.audio_start = nn.Parameter(torch.zeros(d))
        self.blocks = nn.ModuleList([Block(d, c["heads"]) for _ in range(c["layers"])])
        self.norm = nn.LayerNorm(d)
        self.short_proj = nn.Linear(c["short"] * PD, d)
        self.head = FlowHead(PD, d, c["head_width"], c["head_depth"])
        self.register_buffer("lat_mean", torch.zeros(LAT_DIM))
        self.register_buffer("lat_std", torch.ones(LAT_DIM))

    @classmethod
    def load(cls, path, map_location="cpu"):
        ck = load_ckpt(path, map_location)
        assert ck.get("kind") == "voicer", "Voicer の ckpt"
        m = cls(ck["conf"])
        m.load_state_dict(ck["model"], strict=True)
        return m, ck
