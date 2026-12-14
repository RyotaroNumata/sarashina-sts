"""音声の部品: Voicer の flow head、耳のアダプタ、DACVAE の潜在表現との変換。
state_dict のキー名は学習時と同じ (学習済みの重みをそのまま読む)。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

LAT_DIM = 32          # DACVAE の潜在表現の次元 (Aratako/Semantic-DACVAE-Japanese-32dim、48 kHz、25 Hz)
PATCH = 2             # 1 マス (80 ms) = DACVAE 2 フレーム → 64 次元
NEMO_DIM = 1024       # Nemotron 3.5 ASR Streaming のエンコーダの出力 (ja-JP の prompt を混ぜた後、12.5 Hz = 1 マス 1 フレーム)


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class TimestepEmbedder(nn.Module):
    def __init__(self, width: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t):                                       # t [N] in [0,1]
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = (t.float() * 1000)[:, None] * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], -1))


class ResBlock(nn.Module):
    def __init__(self, w: int):
        super().__init__()
        self.norm = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(w, 3 * w))

    def forward(self, x, c):
        shift, scale, gate = self.ada(c).chunk(3, -1)
        return x + gate * self.mlp(modulate(self.norm(x), shift, scale))


class FlowHead(nn.Module):
    """rectified flow の速度 v = f(x_t [N,64], t [N], c [N,d])。1 マスぶんの声 (DACVAE 2 フレーム) を作る"""

    def __init__(self, d_in: int, d_cond: int, width: int = 1024, depth: int = 6):
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        self.t_emb = TimestepEmbedder(width)
        self.c_emb = nn.Linear(d_cond, width)
        self.blocks = nn.ModuleList([ResBlock(width) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.out = nn.Linear(width, d_in)

    def forward(self, x, t, c):
        c = self.t_emb(t) + self.c_emb(c)
        x = self.inp(x)
        for b in self.blocks:
            x = b(x, c)
        shift, scale = self.final_ada(c).chunk(2, -1)
        return self.out(modulate(self.final_norm(x), shift, scale))


class EarAdapter(nn.Module):
    """Nemotron の特徴 [., 1024] → LM の埋め込みの空間 [., d] の MLP
    (model.0 = LayerNorm, model.1 = Linear, model.2 = GELU, model.3 = Linear)"""

    def __init__(self, d_in: int, d: int):
        super().__init__()
        self.model = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, x):
        return self.model(x)


def from_patches(p, mean, std):
    """正規化した patch [B,S,64] → DACVAE の潜在表現 [B,32,2S]"""
    B, S, _ = p.shape
    z = p.view(B, S, PATCH, LAT_DIM).permute(0, 3, 1, 2).reshape(B, LAT_DIM, S * PATCH)
    return z * std[None, :, None] + mean[None, :, None]
