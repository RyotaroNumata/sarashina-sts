"""Nemotron 3.5 ASR Streaming の特徴を返すワーカー。sarashina_sts/engine.py が子プロセスで使う。
学習の特徴と同じ計算: 16 kHz → エンコーダ (att_context [56, right]、chunked_limited) → ja-JP の prompt_kernel。
チャンク = right + 1 マス (既定 7 マス = 560ms)。マス s の特徴は「s を含むチャンクの終わりまでの音声」だけで決まるので、
届いた音声だけで一括計算すると、届き切ったチャンクのマスは全体で計算した値と同じになる。

  .venv/bin/python ear/nemo_worker.py [--right 6]   (このリポジトリの venv)
stdin 1 行 = 要求の JSON、stdout 1 行 = 応答の JSON:
  起動時 {"ready": true, "right": right}
逐次 (cache-aware ストリーミング。会話が長くなっても 1 回の計算量が一定):
  {"op": "reset"} → {"ok": true}
  {"op": "push", "pcm16": <base64 float32、16 kHz mono、長さ任意>} → {"n": 新しく確定したフレーム数, "feat": <base64 float16 [n, 1024]>}
  メル特徴量は届いた音声の末尾 (確定済みのフレームの少し前から) だけを計算し直し、エンコーダは cache_aware_stream_step で
  チャンク (right + 1 フレーム) ごとに状態を引き継ぐ。最初の push からのフレーム番号は、音声全体を一括で計算したときと同じ。
"""
import argparse
import base64
import json
import sys

import numpy as np
import torch


DEV = "cuda"
NEMO_REPO = "nvidia/nemotron-3.5-asr-streaming-0.6b"             # OpenMDW-1.1
NEMO_FILE = "nemotron-3.5-asr-streaming-0.6b.nemo"
NEMO_REVISION = "ea30d66debe3740a08b573244286791d423d6b3e"


def load(right=6):
    import nemo.collections.asr as nemo_asr
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(NEMO_REPO, NEMO_FILE, revision=NEMO_REVISION)   # 版を固定して配布元から取得 (初回はダウンロード)
    m = nemo_asr.models.ASRModel.restore_from(path, map_location=DEV).eval()
    m.set_inference_prompt("ja-JP")
    m.preprocessor.featurizer.dither = 0.0
    m.preprocessor.featurizer.pad_to = 0
    m.encoder.set_default_att_context_size([56, right])
    return m


class Streamer:
    """cache-aware ストリーミング (NeMo の CacheAwareStreamingAudioBuffer の __iter__ と同じ区切り方を、音声を足しながら行う)"""
    MARGIN = 4                                                  # メルを計算し直すとき、確定済みのフレームより何フレーム前から (STFT の端の影響を避ける)

    def __init__(self, m):
        self.m = m
        m.encoder.setup_streaming_params()
        self.cfg = m.encoder.streaming_cfg
        self.hop = int(m.preprocessor.featurizer.hop_length)
        self.reset()

    def reset(self):
        self.audio = np.zeros(0, np.float32)
        self.mel = None                                         # [1, F, T] 確定したメル (右端の数フレームは次の push で計算し直す)
        self.idx = 0                                            # 次のチャンクの先頭 (メルのフレーム)
        self.step = 0
        self.cache = self.m.encoder.get_initial_cache_state(batch_size=1)

    def _pick(self, v, first):
        return (v[0] if first else v[1]) if isinstance(v, list) else v

    @torch.inference_mode()
    def _update_mel(self):
        n_old = 0 if self.mel is None else max(0, self.mel.shape[-1] - self.MARGIN)       # 末尾の MARGIN フレームは作り直す
        s0 = max(0, (n_old - self.MARGIN) * self.hop)                                      # さらに MARGIN フレーム前から計算 (左端の影響を捨てる)
        x = torch.from_numpy(self.audio[s0:])[None].to(DEV)
        ps, pl = self.m.preprocessor(input_signal=x, length=torch.tensor([x.shape[1]], device=DEV))
        ps = ps[:, :, :int(pl[0])]
        k0 = s0 // self.hop
        new = ps[:, :, n_old - k0:]
        self.mel = new if self.mel is None else torch.cat([self.mel[:, :, :n_old], new], -1)

    @torch.inference_mode()
    def push(self, w16):
        self.audio = np.concatenate([self.audio, w16.astype(np.float32)])
        self._update_mel()
        outs = []
        while True:
            first = self.idx == 0
            cs, sh = self._pick(self.cfg.chunk_size, first), self._pick(self.cfg.shift_size, first)
            if self.idx + cs > self.mel.shape[-1] - self.MARGIN:                           # 右端の MARGIN フレームは未確定 → 待つ
                break
            chunk = self.mel[:, :, self.idx:self.idx + cs]
            pc = self._pick(self.cfg.pre_encode_cache_size, first)
            if first:
                pre = torch.zeros(1, chunk.shape[1], pc, device=DEV, dtype=chunk.dtype)
            else:
                pre = self.mel[:, :, max(0, self.idx - pc):self.idx]
                if pre.shape[-1] < pc:
                    pre = torch.cat([torch.zeros(1, chunk.shape[1], pc - pre.shape[-1], device=DEV, dtype=chunk.dtype), pre], -1)
            x = torch.cat([pre, chunk], -1)
            c_ch, c_t, c_len = self.cache
            enc, el, c_ch, c_t, c_len = self.m.encoder.cache_aware_stream_step(
                processed_signal=x, processed_signal_length=torch.tensor([x.shape[-1]], device=DEV),
                cache_last_channel=c_ch, cache_last_time=c_t, cache_last_channel_len=c_len, keep_all_outputs=False,
                drop_extra_pre_encoded=0 if self.step == 0 else self.cfg.drop_extra_pre_encoded)
            self.cache = (c_ch, c_t, c_len)
            outs.append(enc[0].T[:int(el[0])])
            self.idx += sh
            self.step += 1
        if not outs:
            return np.zeros((0, 1024), np.float16)
        enc = torch.cat(outs)
        pr = torch.zeros(enc.shape[0], self.m.num_prompts, device=enc.device, dtype=enc.dtype)
        pr[:, self.m._inference_prompt_index] = 1.0
        return self.m.prompt_kernel(torch.cat([enc, pr], -1)).half().cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--right", type=int, default=6)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    global DEV
    DEV = a.device
    torch.set_grad_enabled(False)
    m = load(a.right)
    st = None
    print(json.dumps({"ready": True, "right": a.right}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        if req["op"] == "reset":
            st = Streamer(m) if st is None else (st.reset() or st)
            print(json.dumps({"ok": True}), flush=True)
            continue
        if req["op"] == "push":
            st = st or Streamer(m)
            f = st.push(np.clip(np.frombuffer(base64.b64decode(req["pcm16"]), np.float32), -1, 1))
            print(json.dumps({"n": int(f.shape[0]), "feat": base64.b64encode(f.tobytes()).decode()}), flush=True)
            continue
        print(json.dumps({"error": f"unknown op {req['op']}"}), flush=True)


if __name__ == "__main__":
    main()
