"""特殊トークンとトークナイザ、サンプリング。

80 ms の 1 マスごとに、モデルは「1 トークン書く / 黙る (PAD) / 話し出しの印 (EPAD)」を出す。
特殊トークンの番号 (CBOS / CPAD / CEPAD = 32759 / 32764 / 32765) は学習時のまま使い、sarashina のトークナイザ側は
「その 3 つの番号の通常トークン」と「語彙の末尾に足した未使用の番号」を入れ替えた世界で扱う (入れ替えは自分自身が逆写像)。
"""
from __future__ import annotations

import torch

STEP_SEC = 0.08                     # 1 マス = 80 ms
CBOS, CPAD, CEPAD = 32759, 32764, 32765
SPECIAL_IDS = (CBOS, CPAD, CEPAD)
BAN_IDS = (366,)                    # 「<」を出力しないようにする


def model_vocab(n_tok: int, cfg_vocab: int) -> int:
    """特殊 3 つ分の未使用番号が無ければ (sarashina は語彙 = トークナイザ)、64 の倍数まで語彙を広げる"""
    return cfg_vocab if cfg_vocab - n_tok >= len(SPECIAL_IDS) else -(-(n_tok + len(SPECIAL_IDS)) // 64) * 64


def swap_map(n_tok: int, vocab: int) -> dict:
    free = list(range(vocab - 1, n_tok - 1, -1))[:len(SPECIAL_IDS)]  # 語彙の末尾の未使用番号
    assert len(free) == len(SPECIAL_IDS) and all(f >= n_tok for f in free)
    sw = {}
    for s, f in zip(SPECIAL_IDS, free):
        sw[s], sw[f] = f, s
    return sw


class Tokenizer:
    """sarashina のトークナイザを、特殊 3 つの番号を入れ替えた世界で decode する"""

    def __init__(self, path, vocab: int):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        self.vocab = vocab
        self.sw = swap_map(len(self.tok), vocab)

    def _m(self, ids):
        return [self.sw.get(i, i) for i in ids]

    def is_text(self, t: int) -> bool:
        """PAD / EPAD などの特殊トークンでない、ふつうの文字のトークンか"""
        return 0 <= t < self.vocab and t not in SPECIAL_IDS

    def decode(self, ids) -> str:
        return self.tok.decode(self._m([int(i) for i in ids if self.is_text(int(i))])).replace("�", "")


def sample(logits, g, temperature=0.8, top_k=50, pad_bias=0.0, epad_bias=0.0, prev=None, no_epad_repeat=False):
    """logits [..., V] → token [...]。PAD / EPAD の logit に bias を足し、BAN_IDS を外してから温度・top-k"""
    T = max(temperature, 1e-4)
    lg = logits.float() / T
    if no_epad_repeat and prev == CEPAD:
        lg[..., CEPAD] = -float("inf")
    lg[..., CPAD] += pad_bias / T
    lg[..., CEPAD] += epad_bias / T
    lg[..., list(BAN_IDS)] = -float("inf")
    if top_k:
        v, _ = torch.topk(lg, top_k, -1)
        lg[lg < v[..., -1:]] = -float("inf")
    return torch.multinomial(torch.softmax(lg.reshape(-1, lg.shape[-1]), -1), 1, generator=g).reshape(lg.shape[:-1])
