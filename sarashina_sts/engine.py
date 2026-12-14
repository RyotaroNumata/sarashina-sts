"""全二重 STS の実時間エンジン: 耳 (Nemotron 逐次) → LM 1 マス → Voicer 1 マス → DACVAE 分割デコード。

  耳: ear/nemo_worker.py を子プロセスで動かす (cache-aware ストリーミング。1 回の計算量は会話の長さによらず一定)。
      マス s の特徴は、先読み (ear_lookahead マス) ぶんの音声が届いたときに確定して返ってくる。
  LM: sarashina を StaticCache + CUDA graph で 1 マスずつ。Voicer に渡す層 (h_layers) の出力をフックで記録する。
      会話が max_ctx マスを超えたら、先頭 + 直近 keep マスで計算し直す。
  Voicer: h(j+1 .. j+K+1) がそろったら patch j (KV キャッシュ + CUDA graph)。
  DACVAE: stream_decoder.StreamDecoder (左 8 / 先読み 2 フレーム、CUDA graph)。
固定の遅れ = 耳の先読み + Voicer の窓 (K+1 マス) + DACVAE の先読み (1 マス) + 計算。

  models = load_models(lm_ckpt, voicer_ckpt)     # GPU のスレッドで呼ぶ (CUDA graph をそのスレッドで再生するため)
  ear = start_ear(models.lm.ear_lookahead)
  E = FdStsRT(models, ear) ; outs = E.push16(pcm16)   # 16 kHz の音声 (長さ任意)
    outs = [dict(s=マス, a_tok=自分の文字, wav=None) | dict(s=マス, a_tok=None, wav=48 kHz の 80 ms), ...]
"""
from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sarashina_sts.parts import PATCH, LAT_DIM, from_patches
from sarashina_sts.tokens import CBOS, CPAD, sample
from sarashina_sts.voicer import rope

DEV = os.environ.get("FDSTS_DEV", "cuda")             # 動作確認用に cpu も可 (実時間には間に合わない)
HOP16 = 1280                                           # 80 ms @ 16 kHz
ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Models:
    lm: "SarashinaSTS"
    train_args: dict
    voicer: "Voicer"
    dac: "DACVAEDecoder"


def load_models(lm_ckpt, voicer_ckpt, base=None) -> Models:
    from sarashina_sts.dacvae_decoder import DACVAEDecoder, resolve_weights_path
    from sarashina_sts.model import SarashinaSTS
    from sarashina_sts.voicer import Voicer
    torch.set_grad_enabled(False)
    lm, ck = SarashinaSTS.load(lm_ckpt, base=base)
    lm = lm.to(DEV).eval()
    for mod in lm.lm.model.layers.modules():           # 本体の Linear は bf16 で持つ (autocast の中で呼ぶので計算は同じ、メモリが減る)
        if isinstance(mod, torch.nn.Linear):
            mod.to(torch.bfloat16)
    vm, _ = Voicer.load(voicer_ckpt)
    vm = vm.to(DEV).eval()
    dac = DACVAEDecoder.load(resolve_weights_path(), device=DEV)
    _attach_hooks(lm, vm.conf["h_layers"])
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return Models(lm, ck.get("args", {}), vm, dac)


def _attach_hooks(lm, layers):
    """指定した層の出力 (最後の位置) を lm._cap に記録するフック"""
    lm._cap = {}
    for L in layers:
        lm.lm.model.layers[L - 1].register_forward_hook(
            lambda mod, inp, o, L=L: lm._cap.__setitem__(L, (o[0] if isinstance(o, tuple) else o)[:, -1].float()))


def start_ear(right: int, device=None):
    """Nemotron のワーカーを子プロセスで起動する (同じ venv)。HF の通常のキャッシュを使う (初回はダウンロード)"""
    p = subprocess.Popen([sys.executable, str(ROOT / "ear/nemo_worker.py"), "--right", str(right), "--device", device or DEV],
                         cwd=str(ROOT), env=dict(os.environ), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("nemo worker が終了した")
        if line.startswith("{") and json.loads(line).get("ready"):
            return p


def _ear_call(p, req):
    p.stdin.write(json.dumps(req) + "\n"); p.stdin.flush()
    return json.loads(p.stdout.readline())


class StreamVoicerKV:
    """Voicer を 1 マスずつ、KV キャッシュで計算する。窓付き注意なので各層は直近 窓 マスのキーしか見ない →
    層ごとに直近 窓-1 マスの K, V (RoPE をかける前) を持ち、RoPE はキャッシュの中の相対位置でかける"""

    def __init__(self, vm, flow_steps=8, guidance=2.0, seed=0, graph=True):
        self.vm, self.ns, self.gd = vm, flow_steps, guidance
        self.use_graph, self.graph = graph and DEV == "cuda", None
        self.kv_dtype = torch.bfloat16
        self.K, self.W, self.Ps = vm.conf["delay"], vm.conf["window"], vm.conf["short"]
        self.H, self.hbase, self.j = [], 0, 0                # 届いた h (絶対番号 hbase から)、次に作る patch の番号
        self.past = []                                       # 直近 short マスの patch
        n = len(vm.blocks)
        self.kc, self.vc = [None] * n, [None] * n
        self.g = torch.Generator(device=DEV).manual_seed(seed)
        self.ts = [torch.full((2,), i / flow_steps, device=DEV) for i in range(flow_steps)]

    def push_h(self, h):
        """h [Lh, E] (マス s) → 出せる patch [64] のリスト"""
        self.H.append(h)
        res = []
        while self.j + self.K + 1 < self.hbase + len(self.H):    # patch j には h(j+1..j+K+1) が要る
            res.append(self._step_graph() if self.use_graph else self._step_eager())
            while self.hbase < self.j + 1:                     # もう使わない h を捨てる
                self.H.pop(0); self.hbase += 1
        return res

    # ---- CUDA graph 版: KV は長さ 窓-1 の固定バッファ (まだ埋まっていない分はマスクで隠す)、過去の声も固定バッファ。
    #      位置は「今 = 窓-1、d マス前 = 窓-1-d」に固定 (相対なので同じ値)。乱数は graph の外で同じ順に作って渡す
    def _alloc_static(self, Lh, E):
        vm, W = self.vm, self.W
        b0 = vm.blocks[0]
        D, Hh = vm.conf["d"], b0.heads
        self.sH = torch.zeros(self.K + 1, Lh, E, device=DEV)
        self.sKb = [torch.zeros(2, Hh, W - 1, D // Hh, device=DEV, dtype=self.kv_dtype) for _ in vm.blocks]
        self.sVb = [torch.zeros(2, Hh, W - 1, D // Hh, device=DEV, dtype=self.kv_dtype) for _ in vm.blocks]
        self.sMask = torch.zeros(1, 1, 1, W, device=DEV, dtype=self.kv_dtype)
        self.sPast = torch.zeros(self.Ps, PATCH * LAT_DIM, device=DEV)
        self.sFirst = torch.ones(1, 1, device=DEV)
        self.sNoise = torch.zeros(1, PATCH * LAT_DIM, device=DEV)
        self.sOut = torch.zeros(1, PATCH * LAT_DIM, device=DEV)
        self.posk = torch.arange(W, device=DEV)
        self.posq = self.posk[-1:]

    def _body(self):
        vm = self.vm
        tf = vm.h_proj(F.layer_norm(self.sH, self.sH.shape[-1:]).flatten()[None])
        tfs = torch.cat([tf, vm.null_text[None]])
        sh = self.sPast.flatten()[None].expand(2, -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            au = self.sFirst * vm.audio_start[None] + (1 - self.sFirst) * vm.audio_proj(self.sPast[-1:])
            x = (tfs + au)[:, None]
            D = x.shape[-1]
            for l, b in enumerate(vm.blocks):
                q, k, v = b.qkv(b.n1(x)).view(2, 1, 3, b.heads, D // b.heads).permute(2, 0, 3, 1, 4)
                Kc = torch.cat([self.sKb[l], k.to(self.kv_dtype)], 2)
                Vc = torch.cat([self.sVb[l], v.to(self.kv_dtype)], 2)
                y = F.scaled_dot_product_attention(rope(q, self.posq).to(self.kv_dtype), rope(Kc, self.posk), Vc, attn_mask=self.sMask)
                x = x + b.proj(y.transpose(1, 2).reshape(2, 1, D))
                x = x + b.mlp(b.n2(x))
                self.sKb[l].copy_(Kc[:, :, 1:]); self.sVb[l].copy_(Vc[:, :, 1:])
            c = (vm.norm(x)[:, 0] + vm.short_proj(sh)).float()
        xs = self.sNoise
        for i in range(self.ns):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = vm.head(torch.cat([xs, xs]), self.ts[i], c).float()
            vc, vu = v.chunk(2)
            xs = xs + (vu + self.gd * (vc - vu)) / self.ns
        self.sOut.copy_(xs)
        self.sPast.copy_(torch.cat([self.sPast[1:], xs]))

    def _reset_static(self):
        for t in self.sKb + self.sVb:
            t.zero_()
        self.sPast.zero_(); self.sFirst.fill_(1.0)

    def _step_graph(self):
        j, K, W = self.j, self.K, self.W
        Hs = torch.stack([self.H[j + n - self.hbase] for n in range(1, K + 2)])
        if self.graph is None:
            self._alloc_static(Hs.shape[1], Hs.shape[2])
            self.sH.copy_(Hs)
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(3):
                    self._body()
            torch.cuda.current_stream().wait_stream(st)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._body()
            self._reset_static()
        self.sH.copy_(Hs)
        nv = min(j, W - 1)                                    # 埋まっている過去のキーの数
        self.sMask.zero_()
        if nv < W - 1:
            self.sMask[..., :W - 1 - nv] = float("-inf")
        self.sFirst.fill_(1.0 if j == 0 else 0.0)
        self.sNoise.copy_(torch.randn(1, PATCH * LAT_DIM, device=DEV, generator=self.g))
        self.graph.replay()
        self.j += 1
        return self.sOut[0].clone()

    def _step_eager(self):
        vm, j, K = self.vm, self.j, self.K
        Hs = torch.stack([self.H[j + n - self.hbase] for n in range(1, K + 2)])            # [K+1, Lh, E]
        tf = vm.h_proj(F.layer_norm(Hs.float(), Hs.shape[-1:]).flatten()[None])
        tfs = torch.cat([tf, vm.null_text[None]])
        sh = torch.cat([self.past[-n] if n <= len(self.past) else torch.zeros(PATCH * LAT_DIM, device=DEV)
                        for n in range(self.Ps, 0, -1)])[None].expand(2, -1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            au = vm.audio_start[None] if j == 0 else vm.audio_proj(self.past[-1][None])
            x = (tfs + au)[:, None]
            D = x.shape[-1]
            for l, b in enumerate(vm.blocks):
                q, k, v = b.qkv(b.n1(x)).view(2, 1, 3, b.heads, D // b.heads).permute(2, 0, 3, 1, 4)
                Kc = k if self.kc[l] is None else torch.cat([self.kc[l], k], 2)
                Vc = v if self.vc[l] is None else torch.cat([self.vc[l], v], 2)
                pos = torch.arange(Kc.shape[2], device=DEV)
                y = F.scaled_dot_product_attention(rope(q, pos[-1:]), rope(Kc, pos), Vc)
                x = x + b.proj(y.transpose(1, 2).reshape(2, 1, D))
                x = x + b.mlp(b.n2(x))
                self.kc[l], self.vc[l] = Kc[:, :, -(self.W - 1):], Vc[:, :, -(self.W - 1):]
            c = (vm.norm(x)[:, 0] + vm.short_proj(sh)).float()
        xs = torch.randn(1, PATCH * LAT_DIM, device=DEV, generator=self.g)
        for i in range(self.ns):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                v = vm.head(torch.cat([xs, xs]), self.ts[i], c).float()
            vc, vu = v.chunk(2)
            xs = xs + (vu + self.gd * (vc - vu)) / self.ns
        self.past.append(xs[0])
        if len(self.past) > self.Ps:
            self.past.pop(0)
        self.j += 1
        return xs[0]


class _Latents:                                            # StreamDecoder が使う from_patches だけ
    def __init__(self, vm):
        self.vm = vm

    def from_patches(self, p):
        return from_patches(p, self.vm.lat_mean, self.vm.lat_std)          # [1,1,64] → [1,32,2]


class FdStsRT:
    def __init__(self, models: Models, ear_proc, seed=0, temperature=0.8, top_k=50, flow_steps=8, guidance=2.0,
                 a_pad_bias=None, a_epad_bias=None, max_ctx=1500, keep=750, graph=True):
        from sarashina_sts.stream_decoder import StreamDecoder
        lm, vm = models.lm, models.voicer
        self.lm, self.vm, self.proc = lm, vm, ear_proc
        self.L = lm.ear_lookahead
        nl = lambda w: -math.log(w) if w and w > 0 else 0.0
        ta = models.train_args
        self.a_pad_bias = nl(ta.get("pad_w", 1.0)) if a_pad_bias is None else a_pad_bias
        self.a_epad_bias = nl(ta.get("epad_w", 1.0)) if a_epad_bias is None else a_epad_bias
        self.temperature, self.top_k = temperature, top_k
        self.HL = vm.conf["h_layers"]
        self.max_ctx, self.keep = max_ctx, keep
        self.cache, self.xs = None, []
        self.enc_prev = None                                # 耳の直前のマスの特徴 (文字の耳の edge は前のマスとの差を取るので、チャンクの境目で 1 マス付けて計算する)
        self.a_prev = torch.tensor([CBOS], device=DEV)
        self.u_pad = torch.tensor([CPAD], device=DEV)
        self.g = torch.Generator(device=DEV).manual_seed(seed)
        self.sv = StreamVoicerKV(vm, flow_steps, guidance, seed, graph=graph)
        self.dec = StreamDecoder(models.dac, _Latents(vm), 8, 2, device=DEV, use_graph=graph and DEV == "cuda", half=DEV == "cuda")
        self.feats = []                                     # 耳の出力 [d] のリスト
        self.s = 0                                          # 次に進めるマス
        self.a_st = []
        self.n_wav = 0                                      # 出した 80 ms の波形の数
        _ear_call(ear_proc, {"op": "reset"})
        self.fixed_frames = self.L + vm.conf["delay"] + 1 + 1     # 固定の遅れ (マス): 耳の先読み + Voicer の窓 + DACVAE の先読み
        self.graph = None
        if graph and DEV == "cuda":
            self._capture()

    def _capture(self):
        """StaticCache (長さ max_ctx) + 1 マスの forward を CUDA graph に。キャッシュの位置は固定のテンソルに毎回書き込む。
        Voicer に渡す層の出力 (フック) も graph の中で記録される"""
        from transformers import StaticCache
        m, cfg = self.lm.lm.model, self.lm.lm.config
        self.scache = StaticCache(config=cfg, max_cache_len=self.max_ctx)
        hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        # K は RoPE の後で fp32、V は bf16 (autocast の Linear の出力) なので、型の違うバッファを先に作る
        self.scache.early_initialization(1, cfg.num_key_value_heads, hd, torch.float32, torch.device(DEV))
        for layer in self.scache.layers:
            layer.values = torch.zeros_like(layer.values, dtype=torch.bfloat16)
        self.hx = torch.zeros(1, 1, self.lm.hidden_size, device=DEV)
        self.hpos = torch.zeros(1, dtype=torch.long, device=DEV)

        def body():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = m(inputs_embeds=self.hx, past_key_values=self.scache, cache_position=self.hpos,
                        position_ids=self.hpos[None], use_cache=True)
            return out.last_hidden_state[:, -1:], dict(self.lm._cap)
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(st)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.hh, self.hcap = body()
        self.scache.reset()
        self.ncache = 0                                      # キャッシュに入っているマスの数
        self.graph = g

    @torch.no_grad()
    def push16(self, pcm16: np.ndarray):
        r = _ear_call(self.proc, {"op": "push", "pcm16": base64.b64encode(np.asarray(pcm16, np.float32).tobytes()).decode()})
        if r["n"]:
            f = torch.from_numpy(np.frombuffer(base64.b64decode(r["feat"]), np.float16).copy().reshape(r["n"], -1)).to(DEV).float()
            k = 0 if self.enc_prev is None else 1
            fe = f if k == 0 else torch.cat([self.enc_prev, f])
            self.feats += list(self.lm.ear(fe[None])[0][k:])
            self.enc_prev = f[-1:]
        outs = []
        while self.s < len(self.feats):
            outs += self._step(self.s)
            self.feats[self.s] = None                       # 使い終わった耳の出力は捨てる
            self.s += 1
        return outs

    def _lm_step(self, x):
        """x [1,1,d] → h [1,1,d]"""
        self.xs.append(x[0, 0])
        if self.graph is not None:
            if self.ncache >= self.max_ctx:                  # 長くなった: 先頭 + 直近 keep-1 マスで計算し直す (graph なし)
                self.xs = self.xs[:1] + self.xs[-(self.keep - 1):]
                self.scache.reset()
                self.lm._cap = {}                           # graph の層出力 (hcap) をフックが上書きしないように
                n = len(self.xs)
                cp = torch.arange(n, device=DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = self.lm.lm.model(inputs_embeds=torch.stack(self.xs)[None].float(), past_key_values=self.scache,
                                           cache_position=cp, position_ids=cp[None], use_cache=True)
                self.ncache = n
                return out.last_hidden_state[:, -1:]
            self.hx.copy_(x)
            self.hpos.fill_(self.ncache)
            self.graph.replay()
            self.ncache += 1
            self.lm._cap = self.hcap
            return self.hh
        if len(self.xs) > self.max_ctx:
            self.xs = self.xs[:1] + self.xs[-(self.keep - 1):]
            self.cache = None
            xin = torch.stack(self.xs)[None]
        else:
            xin = x
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            out = self.lm.lm.model(inputs_embeds=xin.float(), past_key_values=self.cache, use_cache=True)
        self.cache = out.past_key_values
        return out.last_hidden_state[:, -1:]

    def _step(self, s):
        lm = self.lm
        ea, eu = lm.embeds(self.a_prev[:, None], self.u_pad[:, None])
        x = ea + eu + self.feats[s][None, None]
        h = self._lm_step(x.float())
        a_t = sample(lm.logits(h), self.g, temperature=self.temperature, top_k=self.top_k, pad_bias=self.a_pad_bias,
                     epad_bias=self.a_epad_bias, prev=int(self.a_prev), no_epad_repeat=True)
        a_t = int(a_t.view(-1)[0])
        self.a_st.append(a_t)
        self.a_prev = torch.tensor([a_t], device=DEV)
        H = torch.stack([F.rms_norm(lm._cap[L].float(), (lm._cap[L].shape[-1],))[0] for L in self.HL])
        outs = [dict(s=s, a_tok=a_t, wav=None)]
        for pt in self.sv.push_h(H):
            w = self.dec.push(pt[None])
            if w is not None:
                outs.append(dict(s=s, a_tok=None, wav=w, wav_idx=self.n_wav))
                self.n_wav += 1
        return outs
