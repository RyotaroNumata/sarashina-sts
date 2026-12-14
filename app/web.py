"""sarashina 全二重 STS をブラウザのマイクで動かすアプリ。

80 ms (16 kHz 1280 サンプル) 届くたびに耳に渡し、確定したマスを進め、モデルの声 (48 kHz、80 ms 分) を切れ目なく返す。
このモデルは聞き取りの文字を出さないので、表示は自分の文字だけ。

プロトコル (WebSocket /ws):
  client → server: バイナリ = Float32 PCM mono 16 kHz (長さは任意)
                   {"type":"start"} = 会話を最初から (エンジンを作り直す)
  server → client: {"type":"ready", "sample_rate":48000, "ckpt":...}
                   {"type":"asst", "text":..., "final":bool}
                   {"type":"stats", "ms_per_step":..., "lookahead_ms": 固定の遅れ, "ear_ms": 耳の先読み}  約 1 秒ごと
                   バイナリ = Float32 PCM mono 48 kHz (モデルの声、無音も含めて連続)

Run:
  uv run python -m app.web --lm-ckpt LM.safetensors --voicer VOICER.safetensors
  ブラウザで http://localhost:8031 (ヘッドホン推奨)
"""
from __future__ import annotations

import argparse
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from sarashina_sts.engine import FdStsRT, HOP16, load_models, start_ear
from sarashina_sts.tokens import Tokenizer

STEP_SEC = 0.08
GPU = ThreadPoolExecutor(max_workers=1)   # GPU は 1 本のスレッドで直列に
MODELS = EAR = TOK = ARGS = None
app = FastAPI()


@app.get("/")
async def root():
    return HTMLResponse((Path(__file__).parent / "ui.html").read_text(encoding="utf-8"))


class Session:
    @torch.no_grad()
    def __init__(self, seed: int):
        self.E = FdStsRT(MODELS, EAR, seed=seed, temperature=ARGS.temperature, flow_steps=ARGS.flow_steps,
                         a_pad_bias=ARGS.pad_bias, a_epad_bias=ARGS.epad_bias)
        self.buf = np.zeros(0, dtype=np.float32)
        self.cur, self.last = [], -10**9
        self.t_proc, self.n_proc = 0.0, 0

    @torch.no_grad()
    def feed(self, pcm: np.ndarray):
        self.buf = np.concatenate([self.buf, pcm])
        wavs, events = [], []
        while self.buf.size >= HOP16:
            chunk, self.buf = self.buf[:HOP16], self.buf[HOP16:]
            t = time.perf_counter()
            for o in self.E.push16(chunk):
                if o["wav"] is not None:
                    wavs.append(o["wav"].float().cpu().numpy())
                if o["a_tok"] is not None:
                    self._text(o["s"], o["a_tok"], events)
            self.t_proc += time.perf_counter() - t
            self.n_proc += 1
        return (np.concatenate(wavs) if wavs else None), events

    def _text(self, s, tok, events):
        if TOK.is_text(tok):
            self.cur.append(tok)
            self.last = s
            events.append({"type": "asst", "text": TOK.decode(self.cur), "final": False})
        elif self.cur and s - self.last > ARGS.asst_end:      # しばらく文字が出なければ 1 発話として確定
            events.append({"type": "asst", "text": TOK.decode(self.cur), "final": True})
            self.cur = []

    def stats(self):
        ms = 1000 * self.t_proc / max(self.n_proc, 1)
        self.t_proc, self.n_proc = 0.0, 0
        return {"type": "stats", "ms_per_step": round(ms, 1), "lookahead_ms": round(1000 * self.E.fixed_frames * STEP_SEC),
                "ear_ms": round(1000 * self.E.L * STEP_SEC)}


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    seed, sess = 0, None
    await websocket.send_json({"type": "ready", "sample_rate": int(MODELS.dac.sample_rate),
                               "ckpt": f"{Path(ARGS.lm_ckpt).parent.name}/{Path(ARGS.lm_ckpt).stem} + {Path(ARGS.voicer).parent.name}"})
    last_stats = time.time()
    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text"):
                if '"start"' in msg["text"]:
                    seed += 1
                    sess = await loop.run_in_executor(GPU, Session, seed)
                continue
            data = msg.get("bytes")
            if not data or sess is None:
                continue
            wav, events = await loop.run_in_executor(GPU, sess.feed, np.frombuffer(data, dtype="<f4"))
            for e in _squash(events):
                await websocket.send_json(e)
            if wav is not None:
                await websocket.send_bytes(wav.astype("<f4").tobytes())
            if time.time() - last_stats > 1.0:
                await websocket.send_json(sess.stats())
                last_stats = time.time()
    except WebSocketDisconnect:
        pass


def _squash(events):
    out = []
    for e in events:
        if out and out[-1]["type"] == e["type"] and not out[-1]["final"]:
            out[-1] = e
        else:
            out.append(e)
    return out


def main():
    global MODELS, EAR, TOK, ARGS
    p = argparse.ArgumentParser()
    p.add_argument("--lm-ckpt", required=True, help="全二重 STS (sarashina) の ckpt")
    p.add_argument("--voicer", required=True, help="Voicer の ckpt")
    p.add_argument("--base", default=None, help="sarashina の設定の場所 (既定 = ckpt に書いてあるフォルダ、無ければ HF の sarashina2.2-1b-instruct)")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--flow-steps", type=int, default=8, help="Voicer の flow の回数 (16 だと RTX 3090 で実時間に追いつかない)")
    p.add_argument("--pad-bias", type=float, default=None, help="自分の文字の PAD の logit 補正 (既定 = -log pad_w、ckpt の学習設定から)")
    p.add_argument("--epad-bias", type=float, default=None)
    p.add_argument("--asst-end", type=int, default=15, help="表示だけ: この step 数 (×80ms) 文字が出なければ吹き出しを確定")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8031)
    p.add_argument("--ssl-cert", default="")
    p.add_argument("--ssl-key", default="")
    ARGS = p.parse_args()

    torch.set_grad_enabled(False)

    def load():
        global MODELS, EAR
        torch.set_grad_enabled(False)
        MODELS = load_models(ARGS.lm_ckpt, ARGS.voicer, base=ARGS.base)
        EAR = start_ear(MODELS.lm.ear_lookahead)
    print(f"loading {ARGS.lm_ckpt} + {ARGS.voicer} ...", flush=True)
    GPU.submit(load).result()
    TOK = Tokenizer(MODELS.lm.base, MODELS.lm.vocab)
    scheme = "https" if ARGS.ssl_cert else "http"
    print(f"ready → {scheme}://{ARGS.host}:{ARGS.port}", flush=True)
    import uvicorn
    kw = {"ssl_certfile": ARGS.ssl_cert, "ssl_keyfile": ARGS.ssl_key} if ARGS.ssl_cert else {}
    uvicorn.run(app, host=ARGS.host, port=ARGS.port, ws_max_size=16 * 1024 * 1024, **kw)


if __name__ == "__main__":
    main()
