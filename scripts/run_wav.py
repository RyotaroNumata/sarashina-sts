"""wav ファイルを相手の声として 80 ms ずつ流し、モデルの返事 (声と文字) を書き出す。マイクなしの動作確認用。

  uv run python scripts/run_wav.py --lm-ckpt LM.safetensors --voicer VOICER.safetensors --wav in.wav --out out/ [--tail 8] [--seed 0]

出力: out/reply.wav (48 kHz、入力と同じ時刻に並べた 2 ch: ch0 = 入力、ch1 = モデルの声)、out/reply.json (文字のトークン列と発話)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sarashina_sts.engine import FdStsRT, HOP16, load_models, start_ear  # noqa: E402
from sarashina_sts.tokens import STEP_SEC, Tokenizer  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lm-ckpt", required=True)
    p.add_argument("--voicer", required=True)
    p.add_argument("--base", default=None)
    p.add_argument("--wav", required=True, help="相手の声 (何 Hz でもよい。16 kHz mono に変換して流す)")
    p.add_argument("--out", required=True)
    p.add_argument("--tail", type=float, default=8.0, help="入力のあとに流す無音 (秒)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--flow-steps", type=int, default=8)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    x, sr = sf.read(a.wav, dtype="float32")
    x = x.mean(1) if x.ndim == 2 else x
    g = np.gcd(sr, 16000)
    x16 = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    x16 = np.concatenate([x16, np.zeros(int(a.tail * 16000), np.float32)])
    x16 = np.pad(x16, (0, (-len(x16)) % HOP16))

    models = load_models(a.lm_ckpt, a.voicer, base=a.base)
    ear = start_ear(models.lm.ear_lookahead)
    tok = Tokenizer(models.lm.base, models.lm.vocab)
    E = FdStsRT(models, ear, seed=a.seed, temperature=a.temperature, flow_steps=a.flow_steps)
    wavs = []
    t0 = time.time()
    for i in range(0, len(x16), HOP16):
        for o in E.push16(x16[i:i + HOP16]):
            if o["wav"] is not None:
                wavs.append(o["wav"].float().cpu().numpy().reshape(-1))
    dt = time.time() - t0
    ear.stdin.close(); ear.terminate()

    sr_out = int(models.dac.sample_rate)
    y = np.concatenate(wavs) if wavs else np.zeros(0, np.float32)
    xin = resample_poly(x16, sr_out // 16000, 1).astype(np.float32)
    n = max(len(xin), len(y))
    sf.write(out / "reply.wav", np.stack([np.pad(xin, (0, n - len(xin))), np.pad(y, (0, n - len(y)))], 1), sr_out)

    utts, cur, last = [], [], -99                          # 文字が 1 秒出なければ発話の区切り
    for s, t in enumerate(E.a_st):
        if tok.is_text(t):
            if cur and s - last > 12:
                utts.append(cur); cur = []
            cur.append((s, t)); last = s
    if cur:
        utts.append(cur)
    utts = [dict(t=round((u[0][0] + E.L) * STEP_SEC, 2), text=tok.decode([t for _, t in u])) for u in utts]
    json.dump(dict(a_st=E.a_st, utts=utts, seconds=len(x16) / 16000, compute_sec=round(dt, 2)),
              open(out / "reply.json", "w"), ensure_ascii=False, indent=1)
    for u in utts:
        print(f"[{u['t']:6.2f} s] {u['text']}")
    print(f"{out / 'reply.wav'} ({len(x16) / 16000:.1f} s、計算 {dt:.1f} s)")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
