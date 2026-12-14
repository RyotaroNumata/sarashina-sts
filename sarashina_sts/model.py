"""全二重 STS の LM 部分: sarashina2.2-1b-instruct に、Nemotron の特徴を読む「耳」を付けたもの。

1 マス (80 ms) s ごとの入力:
  x_s = wte(a_{s-1})                         ← 1 マス前の自分の出力 (文字 / PAD / EPAD)
      + user_in(wte(PAD))                    ← 相手の文字の欄 (このモデルでは常に PAD)
      + user_audio_in(ear_adapter(f_s))      ← 音の耳: Nemotron の特徴 → MLP (話している・話し終わったの手がかり)
      + Σ_v P_s(v) C_v                       ← 文字の耳: CTC の確率で、LM の埋め込みを混ぜたもの
  sarashina の 24 層 (bf16 autocast) → h_s → lm_head → 自分の文字 a_s

文字の耳: e = text_ear_in(text_ear(f))、P(v) ∝ exp(−‖e − C_v‖² / τ)、C_v = user_in(wte(v)) − user_in(wte(PAD))
(PAD = 空白 → C = 0)。候補は学習時に絞った語彙 (text_ear_vocab)。
推論の工夫 (既定 edge, τ×0.5): edge = 同じトークンが続くフレームで何度も入らないよう、確率の増えた分だけ足す。

ckpt: {"model", "hf", "vocab", "sts", "args", "kind": "hfsts", ...} (学習側の HFSTS と同じ形)
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from sarashina_sts.ckpt import load_ckpt
from sarashina_sts.parts import NEMO_DIM, EarAdapter
from sarashina_sts.tokens import CPAD, SPECIAL_IDS, model_vocab

BASE_REPO = "sbintuitions/sarashina2.2-1b-instruct-v0.1"
TEXT_EAR_DEFAULT = dict(edge=True, delay=0, bb=0.0, tau=0.5)


def text_ear_opts():
    """文字の耳の推論設定。既定 = edge, τ×0.5 (記事の設定)。環境変数 TEXT_EAR_OPTS (例 "edge,tau=0.5") があればそれで決める"""
    env = os.environ.get("TEXT_EAR_OPTS")
    if env is None:
        return dict(TEXT_EAR_DEFAULT)
    o = dict(edge=False, delay=0, bb=0.0, tau=1.0)
    for kv in filter(None, env.split(",")):
        k, _, v = kv.partition("=")
        o[k] = True if v == "" else (int(v) if k == "delay" else float(v))
    return o


class SarashinaSTS(nn.Module):
    def __init__(self, base, sts_conf: dict):
        """base: sarashina の設定を読む場所 (ローカルのフォルダか HF のリポジトリ名)。重みは ckpt から読むので、ここでは形だけ作る"""
        super().__init__()
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        assert sts_conf.get("ear") == "nemo" and sts_conf.get("head_kind", "none") == "none" and not sts_conf.get("own_fb"), \
            "このリポジトリは「耳 = Nemotron、口なし (声は Voicer)、自分の声を戻さない」の ckpt だけを扱う"
        assert sts_conf.get("text_ear") and not sts_conf.get("text_ear_untied"), "文字の耳 (C_v を本体から計算する形) が要る"
        self.base, self.sts_conf = str(base), dict(sts_conf)
        cfg = AutoConfig.from_pretrained(base)
        self.lm = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="sdpa")
        self.vocab = model_vocab(len(AutoTokenizer.from_pretrained(base)), cfg.vocab_size)
        if self.vocab != cfg.vocab_size:
            self.lm.resize_token_embeddings(self.vocab, mean_resizing=False)
        d = cfg.hidden_size
        self.user_in = nn.Linear(d, d)
        self.ear_adapter = EarAdapter(NEMO_DIM, d)
        self.user_audio_in = nn.Linear(d, d)
        self.text_ear = EarAdapter(NEMO_DIM, d)
        self.text_ear_in = nn.Linear(d, d)
        self.register_buffer("text_ear_tau", torch.tensor(1.0))
        V = sts_conf.get("text_ear_vocab")
        self.register_buffer("text_vocab", torch.tensor(V if V is not None else [], dtype=torch.long), persistent=False)
        assert V is None or V[0] == CPAD, "文字の耳の候補の先頭は PAD (= 空白)"
        self._C = None
        self.ear_lookahead = sts_conf.get("ear_lookahead", 6)

    @property
    def hidden_size(self):
        return self.lm.config.hidden_size

    # ---------------------------------------------------------------- 耳
    def _text_C(self):
        """C_v [V', d] と ‖C_v‖² (推論中は 1 回だけ計算して使い回す)"""
        if self._C is None or self._C[0].device != self.user_in.weight.device:
            W = self.lm.get_input_embeddings().weight
            if len(self.text_vocab):
                W, blank = W[self.text_vocab], 0
            else:
                blank = CPAD
            E = self.user_in(W.float()).float()
            C = E - E[blank]
            self._C = (C, (C * C).sum(-1), blank)
        return self._C

    def text_ear_out(self, enc):
        C, C2, blank = self._text_C()
        o = text_ear_opts()
        e = self.text_ear_in(self.text_ear(enc.float())).float()
        lg = -((e * e).sum(-1, keepdim=True) - 2 * e @ C.T + C2) / (self.text_ear_tau * o["tau"])
        if o["bb"]:                                              # 空白の logit を下げる
            lg[..., blank] -= o["bb"]
        P = lg.softmax(-1)
        if o["edge"]:                                            # 増えた分だけ (前のフレームとの差、因果的)
            Q = P.clone(); Q[..., blank] = 0
            Q = (Q - F.pad(Q, (0, 0, 1, 0))[:, :-1]).clamp(min=0)
            out = Q @ C
        else:
            out = P @ C
        if o["delay"]:
            k = o["delay"]
            out = F.pad(out, (0, 0, k, 0))[:, :out.shape[1]]
        return out

    def ear(self, enc):
        """enc [B,S,1024] (Nemotron の特徴) → 耳の入力 [B,S,d] (音の耳 + 文字の耳)"""
        e = self.user_audio_in(self.ear_adapter(enc.float()))
        return e + self.text_ear_out(enc).to(e.dtype)

    # ---------------------------------------------------------------- 本体
    def embeds(self, a_in, u_in):
        emb = self.lm.get_input_embeddings()
        return emb(a_in).float(), self.user_in(emb(u_in).float()).float()

    def logits(self, h):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=h.is_cuda):
            lg = self.lm.lm_head(h)
        return lg.float()[..., :self.vocab]

    # ---------------------------------------------------------------- 読み込み
    @classmethod
    def load(cls, path, base=None, map_location="cpu"):
        """base: sarashina の設定の場所。None なら ckpt に書いてあるフォルダ、それが無ければ HF の sarashina2.2-1b-instruct"""
        ck = load_ckpt(path, map_location)
        assert ck.get("kind") == "hfsts" and not ck.get("ear_only"), "全二重 STS (sarashina) の全体の ckpt"
        base = base or (ck["hf"] if ck.get("hf") and Path(ck["hf"]).exists() else BASE_REPO)
        m = cls(base, ck["sts"])
        sd = {k: v for k, v in ck["model"].items() if not k.startswith("user_head.")}   # 書き起こしヘッド (推論では使わない)
        m.load_state_dict(sd, strict=True)
        assert m.vocab == ck["vocab"], (m.vocab, ck["vocab"])
        return m, ck


__all__ = ["SarashinaSTS", "SPECIAL_IDS", "BASE_REPO"]
