"""Self-contained pure-torch DACVAE **decoder** for in-process latent→wav.

Ported from the `dacvae` package (facebookresearch/dacvae) as used by Irodori-TTS,
stripped of its `audiotools`/`descript-audiotools` dependency so it runs in a plain
Python 3.12 + torch environment.

Only the decode path is kept. The upstream `audiotools.ml.BaseModel` base class is
just a thin `torch.save({"state_dict":…, "metadata":{"kwargs":…}})` wrapper, so
`DACVAEDecoder.load` reconstructs the model from the checkpoint's stored kwargs and
loads the state_dict directly — no audiotools import at all.

Decode behavior mirrors Irodori's `irodori_tts.codec.DACVAECodec`:
  - `decoder.alpha = 0.0` (watermark disabled — Irodori ckpts have no real watermark)
  - the "watermark" step is replaced by `wm_model.encoder_block.forward_no_conv`,
    which is what actually projects the decoder trunk output down to a mono waveform.

Layer/module attribute names are kept byte-identical to the upstream package so the
published checkpoint's state_dict loads with strict=True.
"""
from __future__ import annotations

import math
from typing import List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm  # old API → weight_g/weight_v keys (match ckpt)


# ----------------------------------------------------------------------- layers
@torch.jit.script
def snake(x, alpha):
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    x = x.reshape(shape)
    return x


def activation(act: str, **act_params):
    if act == "ELU":
        return nn.ELU(**act_params)
    elif act == "Snake":
        return Snake1d(**act_params)
    elif act == "Tanh":
        return nn.Tanh()
    else:
        raise ValueError(f"Unsupported activation: {act}")


class Snake1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        return snake(x, self.alpha)


def apply_parametrization_norm(module: nn.Module, norm: str = "none"):
    assert norm in ["none", "weight_norm"]
    if norm == "weight_norm":
        return weight_norm(module)
    else:
        return module


class NormConv1d(nn.Conv1d):
    """1D Convolution with padding (+ optional weight_norm)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        norm: str = "weight_norm",
        causal: bool = False,
        pad_mode: str = "none",
        **kwargs,
    ):
        if pad_mode == "none":
            pad = (kernel_size - stride) * dilation // 2
        else:
            pad = 0

        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            dilation=dilation,
            **kwargs,
        )

        apply_parametrization_norm(self, norm)

        self.causal = causal
        self.pad_mode = pad_mode

    def pad(self, x: torch.Tensor):
        if self.pad_mode == "none":
            return x

        length = x.shape[-1]
        kernel_size = self.kernel_size if isinstance(self.kernel_size, int) else self.kernel_size[0]
        dilation = self.dilation if isinstance(self.dilation, int) else self.dilation[0]
        stride = self.stride if isinstance(self.stride, int) else self.stride[0]

        effective_kernel_size = (kernel_size - 1) * dilation + 1
        padding_total = (effective_kernel_size - stride)
        n_frames = (length - effective_kernel_size + padding_total) / stride + 1
        ideal_length = (math.ceil(n_frames) - 1) * stride + (kernel_size - padding_total)
        extra_padding = ideal_length - length

        if self.causal:
            pad_x = F.pad(x, (padding_total, extra_padding))
        else:
            padding_right = extra_padding // 2
            padding_left = padding_total - padding_right
            pad_x = F.pad(x, (padding_left, padding_right + extra_padding))

        return pad_x

    def forward(self, x: torch.Tensor):
        x = self.pad(x)
        return super().forward(x)


class NormConvTranspose1d(nn.ConvTranspose1d):
    """1D Transposed Convolution with padding (+ optional weight_norm)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        norm: str = "weight_norm",
        causal: bool = False,
        pad_mode: str = "none",
        **kwargs,
    ):
        if pad_mode == "none":
            padding = (stride + 1) // 2
            output_padding = 1 if stride % 2 else 0
        else:
            padding = 0
            output_padding = 0

        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            padding=padding,
            output_padding=output_padding,
            **kwargs,
        )

        self = apply_parametrization_norm(self, norm)
        self.causal = causal
        self.pad_mode = pad_mode

    def unpad(self, x: torch.Tensor):
        if self.pad_mode == "none":
            return x
        length = x.shape[-1]
        kernel_size = self.kernel_size if isinstance(self.kernel_size, int) else self.kernel_size[0]
        stride = self.stride if isinstance(self.stride, int) else self.stride[0]

        padding_total = kernel_size - stride
        if self.causal:
            padding_left = 0
            end = length - padding_total
        else:
            padding_right = padding_total // 2
            padding_left = padding_total - padding_right
            end = length - padding_right

        x = x[..., padding_left:end]
        return x

    def forward(self, x):
        y = super().forward(x)
        return self.unpad(y)


class MsgProcessor(torch.nn.Module):
    def __init__(self, nbits: int, hidden_size: int):
        super().__init__()
        assert nbits > 0, "MsgProcessor should not be built in 0bit watermarking"
        self.nbits = nbits
        self.hidden_size = hidden_size
        self.msg_processor = nn.Embedding(2 * nbits, hidden_size)

    def forward(self, hidden: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        indices = 2 * torch.arange(msg.shape[-1]).to(hidden.device)
        indices = indices.repeat(msg.shape[0], 1)
        indices = (indices + msg).long()
        msg_aux = self.msg_processor(indices)
        msg_aux = msg_aux.sum(dim=-2)
        msg_aux = msg_aux.unsqueeze(-1).repeat(1, 1, hidden.shape[2])
        hidden = hidden + msg_aux
        return hidden


# ------------------------------------------------------------------- bottleneck
class VAEBottleneck(nn.Module):
    def __init__(
        self,
        input_dim: int = 512,
        codebook_size: int = 0,
        codebook_dim: Union[int, list] = 512,
    ):
        super().__init__()
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.in_proj = NormConv1d(input_dim, codebook_dim * 2, kernel_size=1)
        self.out_proj = NormConv1d(codebook_dim, input_dim, kernel_size=1)


# ----------------------------------------------------------------- model blocks
class ResidualUnit(nn.Module):
    def __init__(
        self,
        dim: int = 16,
        kernel: int = 7,
        dilation: int = 1,
        act: str = "Snake",
        stride: int = 1,
        compress: int = 1,
        pad_mode: str = "none",
        causal: bool = False,
        norm: str = "weight_norm",
        true_skip: bool = False,
    ):
        super().__init__()
        kernels = [kernel, 1]
        dilations = [dilation, 1]

        hidden = dim // compress

        if act == "Snake":
            act_params = {"channels": dim}
        elif act == "ELU":
            act_params = {"alpha": 1.0}
        else:
            raise ValueError(f"Unsupported activation: {act}")

        layers = []
        for i, (kernel_size, dilation) in enumerate(zip(kernels, dilations)):
            in_chs = dim if i == 0 else hidden
            out_chs = dim if i == len(kernels) - 1 else hidden

            layers += [
                activation(act=act, **act_params),
                NormConv1d(
                    in_chs,
                    out_chs,
                    kernel_size=kernel_size,
                    stride=stride,
                    dilation=dilation,
                    norm=norm,
                    causal=causal,
                    pad_mode=pad_mode,
                ),
            ]

        self.block = nn.Sequential(*layers)
        self.true_skip = true_skip

    def shortcut(self, x: torch.Tensor, y: torch.Tensor):
        if self.true_skip:
            return x
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return x

    def forward(self, x):
        y = self.block(x)
        return y + self.shortcut(x, y)


class EncoderBlock(nn.Module):
    def __init__(self, dim: int = 16, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            ResidualUnit(dim // 2, kernel=7, dilation=1),
            ResidualUnit(dim // 2, kernel=7, dilation=3),
            ResidualUnit(dim // 2, kernel=7, dilation=9),
            Snake1d(dim // 2),
            NormConv1d(dim // 2, dim, kernel_size=2 * stride, stride=stride, pad_mode="none"),
        )

    def forward(self, x):
        return self.block(x)


class LSTMBlock(nn.Module):
    def __init__(self, *args, skip: bool = True, **kwargs):
        super().__init__()
        self.skip = skip
        self.lstm = nn.LSTM(*args, **kwargs)

    def forward(self, x):
        x = x.permute(2, 0, 1)
        y, _ = self.lstm(x)
        if self.skip:
            y = y + x
        return y.permute(1, 2, 0)


class Encoder(nn.Module):
    def __init__(self, d_model: int = 64, strides: list = [2, 4, 8, 8], d_latent: int = 64):
        super().__init__()
        layers = [NormConv1d(1, d_model, kernel_size=7, pad_mode="none")]
        for stride in strides:
            d_model *= 2
            layers += [EncoderBlock(d_model, stride=stride)]
        layers += [
            Snake1d(d_model),
            NormConv1d(d_model, d_latent, kernel_size=3, pad_mode="none"),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


default_decoder_convtr_kwargs = {
    "acts": ["Snake", "ELU"],
    "pad_mode": ["none", "auto"],
    "norm": ["weight_norm", "none"],
}


class DecoderBlock(nn.Module):
    def __init__(
        self,
        input_dim: int = 16,
        output_dim: int = 8,
        stride: int = 1,
        stride_wm: int = 1,
        acts: Optional[List[str]] = None,
        pad_modes: Optional[List[str]] = None,
        norms: Optional[List[str]] = None,
        downsampling_factor: int = 3,
        last_kernel_size: Optional[int] = None,
    ):
        super().__init__()

        if acts is None:
            acts = default_decoder_convtr_kwargs["acts"]
        if pad_modes is None:
            pad_modes = default_decoder_convtr_kwargs["pad_mode"]
        if norms is None:
            norms = default_decoder_convtr_kwargs["norm"]

        conv_strides = [stride, stride_wm]
        conv_in_dim = input_dim
        conv_out_dim = output_dim
        layers = []
        for act, norm, pad_mode, conv_stride in zip(acts, norms, pad_modes, conv_strides):
            if act == "Snake":
                act_params = {"channels": input_dim}
                causal = False
            else:  # ELU
                act_params = {"alpha": 1.0}
                causal = True
                conv_in_dim //= downsampling_factor
                conv_out_dim //= downsampling_factor
            layers += [
                activation(act=act, **act_params),
                NormConvTranspose1d(
                    conv_in_dim,
                    conv_out_dim,
                    kernel_size=2 * conv_stride,
                    stride=conv_stride,
                    causal=causal,
                    pad_mode=pad_mode,
                    norm=norm,
                ),
            ]

        layers += [
            ResidualUnit(output_dim, dilation=1, act="Snake", compress=1, causal=False, pad_mode="none", norm="weight_norm", true_skip=False),
            ResidualUnit(output_dim, dilation=3, act="Snake", compress=1, causal=False, pad_mode="none", norm="weight_norm", true_skip=False),
            ResidualUnit(output_dim // downsampling_factor, kernel=3, act="ELU", compress=2, causal=True, pad_mode="auto", norm="none", true_skip=True),
            ResidualUnit(output_dim // downsampling_factor, kernel=3, act="ELU", compress=2, causal=True, pad_mode="auto", norm="none", true_skip=True),
            ResidualUnit(output_dim, dilation=9, act="Snake", compress=1, causal=False, pad_mode="none", norm="weight_norm", true_skip=False),
        ]

        if last_kernel_size is not None:
            layers += [ResidualUnit(output_dim, kernel=last_kernel_size, act="Snake", pad_mode="none", norm="weight_norm", causal=False, true_skip=True)]
        else:
            layers += [nn.Identity()]

        layers += [
            nn.ELU(alpha=1.0),
            NormConv1d(conv_out_dim, conv_in_dim, kernel_size=2 * stride_wm, stride=stride_wm, causal=True, pad_mode="auto", norm="none"),
        ]

        self.block = nn.ModuleList(layers)
        self._chunk_size = len(acts)

    def forward(self, x):
        layer_cnt = len(self.block)
        chunks = [self.block[i:i + self._chunk_size] for i in range(0, layer_cnt, self._chunk_size)]
        group = [layer for j, chunk in enumerate(chunks) if j % self._chunk_size == 0 for layer in chunk]
        group = nn.Sequential(*group)
        return group(x)


default_wm_encoder_kwargs = {
    "acts": ["Snake", "Tanh"],
    "pad_mode": ["none", "auto"],
    "norm": ["weight_norm", "none"],
}


class WatermarkEncoderBlock(nn.Module):
    def __init__(
        self,
        in_dim: int = 96,
        out_dim: int = 128,
        wm_channels: int = 32,
        hidden: int = 512,
        lstm_layers: Optional[int] = None,
        acts: Optional[List[str]] = None,
        pad_modes: Optional[List[str]] = None,
        norms: Optional[List[str]] = None,
    ):
        super().__init__()

        if acts is None:
            acts = default_wm_encoder_kwargs["acts"]
        if pad_modes is None:
            pad_modes = default_wm_encoder_kwargs["pad_mode"]
        if norms is None:
            norms = default_wm_encoder_kwargs["norm"]

        pre_layers = []
        for i, (act, norm, pad_mode) in enumerate(zip(acts, norms, pad_modes)):
            input_dim = in_dim if i == 0 else 1
            output_dim = 1 if i == 0 else wm_channels
            if act == "Snake":
                act_params = {"channels": in_dim}
                causal = False
            else:  # Tanh
                act_params = {}
                causal = True
            pre_layers += [
                activation(act=act, **act_params),
                NormConv1d(input_dim, output_dim, kernel_size=7, causal=causal, pad_mode=pad_mode, norm=norm),
            ]
        self.pre = nn.Sequential(*pre_layers)

        if lstm_layers is not None:
            post_layers = [LSTMBlock(hidden, hidden, lstm_layers)]
        else:
            post_layers = []

        post_layers += [
            nn.ELU(alpha=1.0),
            NormConv1d(hidden, out_dim, kernel_size=7, causal=True, norm="none", pad_mode="auto"),
        ]

        self.post = nn.Sequential(*post_layers)

    def forward_no_conv(self, x):
        """Project decoder trunk output to a mono waveform (Snake→Conv→Tanh),
        dropping the final wm projection conv. This is the real decode tail used
        by Irodori's codec when the watermark branch is disabled."""
        _conv = self.pre[-1]
        try:
            self.pre[-1] = nn.Identity()
            return self.pre(x)
        finally:
            self.pre[-1] = _conv


class WatermarkDecoderBlock(nn.Module):
    def __init__(
        self,
        in_dim: int = 128,
        out_dim: int = 1,
        channels: int = 32,
        hidden: int = 512,
        lstm_layers: Optional[int] = None,
    ):
        super().__init__()

        pre_layers = [NormConv1d(in_dim, hidden, kernel_size=7, causal=True, norm="none", pad_mode="auto")]
        if lstm_layers is not None:
            pre_layers += [LSTMBlock(hidden, hidden, lstm_layers)]
        self.pre = nn.Sequential(*pre_layers)

        post_layers = [
            nn.ELU(alpha=1.0),
            NormConv1d(channels, out_dim, kernel_size=7, causal=True, norm="none", pad_mode="auto"),
        ]
        self.post = nn.Sequential(*post_layers)


class Watermarker(nn.Module):
    def __init__(
        self,
        dim: int,
        d_out: int = 1,
        d_latent: int = 128,
        channels: int = 32,
        hidden: int = 512,
        nbits: int = 16,
        lstm_layers: Optional[int] = None,
    ):
        super().__init__()
        self.encoder_block = WatermarkEncoderBlock(dim, d_latent, channels, hidden=hidden, lstm_layers=lstm_layers)
        self.msg_processor = MsgProcessor(nbits, d_latent)
        self.decoder_block = WatermarkDecoderBlock(d_latent, d_out, channels, hidden=hidden, lstm_layers=lstm_layers)


class Decoder(nn.Module):
    def __init__(
        self,
        input_channel,
        channels,
        rates,
        wm_rates,
        wm_channels: int = 32,
        nbits: int = 16,
        d_out: int = 1,
        d_wm_out: int = 128,
        blending: str = "linear",
    ):
        super().__init__()

        layers = [NormConv1d(input_channel, channels, kernel_size=7, stride=1)]
        for i, (stride, wm_stride) in enumerate(zip(rates, wm_rates)):
            input_dim = channels // 2 ** i
            output_dim = channels // 2 ** (i + 1)
            layers += [DecoderBlock(input_dim, output_dim, stride, wm_stride)]

        self.model = nn.ModuleList(layers)

        self.wm_model = Watermarker(
            output_dim, d_out, d_wm_out, wm_channels, hidden=512, nbits=nbits, lstm_layers=2,
        )
        self.alpha = wm_channels / d_wm_out
        self.blending = blending

    def forward(self, x):
        for layer in self.model:
            x = layer(x)
        # Irodori ckpts: watermark disabled; the wm encoder_block (minus its final
        # projection conv) is what maps the trunk output to a mono waveform.
        return self.wm_model.encoder_block.forward_no_conv(x)


# ------------------------------------------------------------------ full model
class DACVAEDecoder(nn.Module):
    """Decode-only DACVAE. Built to match the published checkpoint's module graph
    so the state_dict loads strict=True; only `decode()` is exercised."""

    def __init__(
        self,
        encoder_dim: int = 64,
        encoder_rates: List[int] = [2, 4, 8, 8],
        latent_dim: Optional[int] = None,
        decoder_dim: int = 1536,
        decoder_rates: List[int] = [8, 8, 4, 2],
        wm_rates: Optional[List[int]] = None,
        n_codebooks: int = 9,
        codebook_size: int = 1024,
        codebook_dim: Union[int, list] = 8,
        quantizer_dropout: bool = False,
        sample_rate: int = 44100,
        **_ignored,
    ):
        super().__init__()

        self.encoder_dim = encoder_dim
        self.encoder_rates = encoder_rates
        self.decoder_dim = decoder_dim
        self.decoder_rates = decoder_rates
        self.sample_rate = sample_rate

        if latent_dim is None:
            latent_dim = encoder_dim * (2 ** len(encoder_rates))
        assert isinstance(latent_dim, int)

        if wm_rates is None:
            wm_rates = [8, 5, 4, 2]

        self.latent_dim = latent_dim
        self.hop_length = int(np.prod(encoder_rates))

        # Encoder is present only so the checkpoint loads strict=True; unused at decode.
        self.encoder = Encoder(encoder_dim, encoder_rates, latent_dim)

        self.n_codebooks = n_codebooks
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.quantizer = VAEBottleneck(
            input_dim=latent_dim,
            codebook_size=codebook_size,
            codebook_dim=codebook_dim,
        )

        self.decoder = Decoder(latent_dim, decoder_dim, decoder_rates, wm_rates)

    def decode(self, encoded_frames: torch.Tensor) -> torch.Tensor:
        """encoded_frames: (B, codebook_dim, T) -> audio (B, 1, samples)."""
        emb = self.quantizer.out_proj(encoded_frames)
        return self.decoder(emb)

    @classmethod
    def load(cls, path: str, device: str = "cuda", dtype: Optional[torch.dtype] = None) -> "DACVAEDecoder":
        """Reconstruct from a dacvae `weights.pth` checkpoint
        ({"state_dict":…, "metadata":{"kwargs":…}}) — no audiotools needed."""
        blob = torch.load(path, map_location="cpu", weights_only=True)
        kwargs = dict(blob["metadata"]["kwargs"])
        model = cls(**kwargs)
        model.load_state_dict(blob["state_dict"], strict=True)
        model = model.eval().to(device)
        if dtype is not None:
            model = model.to(dtype=dtype)
        return model


DACVAE_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"                # MIT (派生元 facebook/dacvae-watermarked)
DACVAE_REVISION = "47376ee24834d7a05a48ebabfe3cde29b3c5e214"


def resolve_weights_path(repo_id: str = DACVAE_REPO, revision: str | None = DACVAE_REVISION) -> str:
    """Return a local path to weights.pth, downloading from HF if needed."""
    from pathlib import Path

    if Path(repo_id).exists():
        return repo_id
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_id, filename="weights.pth", revision=revision if repo_id == DACVAE_REPO else None)
