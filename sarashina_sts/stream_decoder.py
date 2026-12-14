"""DACVAE の分割デコード (左 left / 先読み right フレーム、CUDA graph)。出力は窓全体を一度にデコードしたものと一致する"""
from __future__ import annotations

import torch

from sarashina_sts.parts import LAT_DIM, PATCH


class StreamDecoder:
    def __init__(self, dec, tg, left=8, right=2, device="cuda", use_graph=True, half=True):
        self.dec, self.tg, self.L, self.R = dec, tg, left, right
        self.hop = int(dec.sample_rate) // 25
        self.lat = []                 # [32] フレームの list
        self.emitted = 0
        self.device = device
        # 窓が埋まった後 (左文脈 L フレームが揃った後) は形が固定 → CUDA graph (失敗したら eager のまま)
        for m in dec.modules():                       # 旧式 weight_norm は毎回 g,v から重みを作る → 外す (SNR 72dB で同一)
            try:
                torch.nn.utils.remove_weight_norm(m)
            except (ValueError, AttributeError):
                pass
        self.half = half                              # fp16 autocast: 5.1 → 4.1ms、元の出力との SNR 62dB
        self.z_buf = torch.zeros(1, LAT_DIM, left + PATCH + right, device=device)
        self.g = self.g_out = None
        if use_graph:
            try:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        self._region(self.z_buf, self.L)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self.g_out = self._region(self.z_buf, self.L)
                self.g = g
            except Exception as ex:                   # noqa: BLE001
                print(f"DACVAE の CUDA graph 化に失敗、eager で動かす: {ex}")
                self.g = self.g_out = None

    def _decode(self, z):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.half):
            return self.dec.decode(z).float()

    def _region(self, z, o0):
        """z [1, 32, T] のうち潜在フレーム [o0, o0+PATCH) に当たる波形 [1, 1, PATCH*hop]"""
        return self._decode(z)[..., o0 * self.hop:(o0 + PATCH) * self.hop]

    def push(self, patch: torch.Tensor) -> torch.Tensor | None:
        """patch [1, 64] → 出せる 80ms 分の波形 [hop*PATCH] (先読み不足なら None)"""
        lat = self.tg.from_patches(patch[:, None].float())[0]          # [32, 2]
        self.lat += list(lat.T)
        e = self.emitted
        if len(self.lat) < e + PATCH + self.R:
            return None
        st = max(0, e - self.L)
        z = torch.stack(self.lat[st:e + PATCH + self.R], 1)[None].to(self.device)
        full = z.shape[-1] == self.z_buf.shape[-1]
        if self.g is not None and full:
            self.z_buf.copy_(z)
            self.g.replay()
            w = self.g_out[0, 0]
        else:
            w = self._region(z, e - st)[0, 0]
        self.emitted += PATCH
        return w.clamp(-1, 1)

