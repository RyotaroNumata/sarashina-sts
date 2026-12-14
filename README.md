# sarashina-sts

[sarashina2.2-1b-instruct](https://huggingface.co/sbintuitions/sarashina2.2-1b-instruct-v0.1) を土台にした、日本語の全二重音声対話モデル (全二重 STS、Speech-to-Speech) のリアルタイム推論です。
相手が話している最中も聞き続け、80 ms ごとに「話す / 黙る / 話し出す」を自分で決めます。ブラウザのマイクで会話できるアプリと、wav ファイルを流す確認用のスクリプトが入っています (学習コードは含みません)。

## しくみ

```
相手の声 (16 kHz)
  → 音声エンコーダ: Nemotron 3.5 ASR Streaming (凍結、先読み 480 ms)
  → 耳のアダプタ: 文字の耳 (CTC の確率で LM の埋め込みを混ぜる) + 音の耳 (話している・話し終わったの手がかり)
  → LM: sarashina2.2-1b-instruct (24 層、KV キャッシュで 80 ms ずつ) → 自分の文字 (文字 / PAD / EPAD)
  → Voicer (66.5M): LM の 6 層目と 24 層目の内部状態 h から、自分の声の潜在表現を作る
  → DACVAE デコーダ (48 kHz の波形)
```

| 場所 | 中身 |
|---|---|
| `sarashina_sts/model.py` | LM + 耳のアダプタ |
| `sarashina_sts/voicer.py` | Voicer (重みの入れ物) |
| `sarashina_sts/engine.py` | リアルタイムエンジン (StaticCache + CUDA graph、Voicer は KV キャッシュ + CUDA graph) |
| `sarashina_sts/dacvae_decoder.py`, `stream_decoder.py` | DACVAE のデコーダと分割デコード |
| `ear/nemo_worker.py` | Nemotron の特徴を返すワーカー (同じ venv の子プロセス) |
| `app/` | Web サーバー (FastAPI + WebSocket) と UI |
| `scripts/run_wav.py` | wav を流して、返事の声と文字を書き出す |

## セットアップ

```bash
uv sync --locked
```

`uv.lock` のとおりの版で `.venv` を作ります (約 7.6 GB。PyTorch は CUDA 12.8 版)。音声エンコーダ (NeMo) も同じ venv に入ります。
NVIDIA の GPU が要ります (RTX 3090 24 GB で動作確認)。

依存パッケージには 1 週間の検疫を入れています (`pyproject.toml` の `exclude-newer = "1 week"`)。公開から 1 週間たっていない版は使わないので、
乗っ取られたパッケージの新しい版をすぐに取り込む危険を減らせます。`uv lock` で更新するときも、この条件で解決されます。

### 重み

| 部品 | 取得元 | ライセンス |
|---|---|---|
| LM + 耳のアダプタ、Voicer | [`kikyo0114/Sarashina-FD-STS`](https://huggingface.co/kikyo0114/Sarashina-FD-STS) (下のコマンドで取得) | CC BY-SA 4.0 |
| sarashina の設定とトークナイザ | `sbintuitions/sarashina2.2-1b-instruct-v0.1` (自動で取得) | MIT |
| 音声エンコーダ | `nvidia/nemotron-3.5-asr-streaming-0.6b` (自動で取得、版は固定) | OpenMDW-1.1 |
| DACVAE | `Aratako/Semantic-DACVAE-Japanese-32dim` (自動で取得、版は固定) | MIT |

LM と Voicer は先に取得しておきます (約 6 GB)。

```bash
uv run hf download kikyo0114/Sarashina-FD-STS --local-dir weights
```

そのほかの 3 つは、初回の実行時に Hugging Face のキャッシュへ自動でダウンロードします。

## 使い方

### ブラウザで会話する

```bash
uv run python -m app.web --lm-ckpt weights/lm.safetensors --voicer weights/voicer.safetensors
```

`ready → http://127.0.0.1:8031` が出たらブラウザで開いて「会話を開始」。ヘッドホンを使ってください (スピーカーだとモデルが自分の声を聞いてしまいます)。

別の PC から使うときは、サーバーは `127.0.0.1` のまま、SSH のポート転送 (VS Code の Remote-SSH なら「ポート」タブ) で手元の `localhost:8031` に持ってきます。ブラウザは `localhost` ならマイクを許可するので、HTTPS は要りません。

### wav ファイルで試す

```bash
uv run python scripts/run_wav.py --lm-ckpt weights/lm.safetensors --voicer weights/voicer.safetensors --wav in.wav --out out/
```

`out/reply.wav` (ch0 = 入力、ch1 = モデルの声、同じ時刻に並べた 2 ch) と `out/reply.json` (文字と発話) を書き出します。

### 設定

| 項目 | 既定 | 説明 |
|---|---|---|
| `--temperature` | 0.8 | 自分の文字のサンプリング温度 |
| `--flow-steps` | 8 | Voicer の flow の回数 (16 だと RTX 3090 で実時間に追いつかない) |
| `TEXT_EAR_OPTS` | `edge,tau=0.5` | 文字の耳の推論設定 (環境変数) |
| `FDSTS_DEV` | `cuda` | `cpu` も可 (実時間には間に合わない) |

固定の遅れは約 0.8 秒 (耳の先読み 480 ms + Voicer の窓 3 マス + DACVAE の先読み 1 マス) に、計算の時間が加わります。

## 制限

- 学習データは雑談 (RealPersonaChat) なので、議論や口喧嘩を持ちかけても雑談の口調で返します。
- 聞き間違いや、返事が噛み合わないことがあります。声の聞き取りやすさは CER 約 20% です。
- sarashina2.2-1b-instruct と同じく、安全のための学習は限られています。
- 声は合成音声 1 種類だけです (実在の人物の声ではありません)。

## ライセンス

- このリポジトリのコード: [Apache License 2.0](LICENSE)
- モデルの重み: CC BY-SA 4.0。学習データ RealPersonaChat (CC BY-SA 4.0) に合わせます。
- 含まれる部品・取得する部品のライセンスは「重み」の表と [`NOTICE`](NOTICE) を見てください。
