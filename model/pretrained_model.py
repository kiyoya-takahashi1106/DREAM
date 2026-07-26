"""DREAM Stage 1 の分類モデル。"""

from __future__ import annotations

import math

import torch
from torch import nn

EMBEDDING_DIM = 200


# sinusoidal positional encoding を作る。
def make_positional_encoding(max_len: int, dim: int) -> torch.Tensor:
    # position は時刻番号、div_term は各次元ごとの周期を表す。
    position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))

    # 偶数次元に sin、奇数次元に cos を入れる。
    pe = torch.zeros(max_len, dim)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
    return pe.unsqueeze(0)


class ConvProjection(nn.Module):
    """Pretrained Model に入れる前に各モダリティを200次元へそろえる層。"""

    # Text/Audio/Visual それぞれに Conv1D を用意する。
    def __init__(
        self,
        text_input_dim: int,
        audio_input_dim: int,
        visual_input_dim: int,
        conv_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        # モダリティごとに元の特徴次元が違うので、Convも3つ別々に持つ。
        self.text_conv = self._make_conv(text_input_dim, conv_kernel_size)
        self.audio_conv = self._make_conv(audio_input_dim, conv_kernel_size)
        self.visual_conv = self._make_conv(visual_input_dim, conv_kernel_size)

    # 1モダリティを元次元から200次元へ変換するConv1D。
    def _make_conv(self, input_dim: int, kernel_size: int) -> nn.Conv1d:
        if kernel_size < 1:
            raise ValueError(f"conv_kernel_size must be >= 1, got {kernel_size}")
        return nn.Conv1d(
            input_dim,
            EMBEDDING_DIM,
            kernel_size=kernel_size,
            padding="same",
        )

    # [B,T,D] の3モダリティを、それぞれ [B,T,200] に変換する。
    def forward(self, text, audio, visual):
        # Conv1D は [B,D,T] を受け取るので、一度 transpose してから戻す。
        text = self.text_conv(text.transpose(1, 2)).transpose(1, 2)
        audio = self.audio_conv(audio.transpose(1, 2)).transpose(1, 2)
        visual = self.visual_conv(visual.transpose(1, 2)).transpose(1, 2)
        return text, audio, visual


class PretrainedModel(nn.Module):
    """200次元化済みの3モダリティをTransformerでエンコードして分類する。"""

    # ConvProjection と Pretrained Model 本体を初期化する。
    def __init__(
        self,
        text_input_dim: int,
        audio_input_dim: int,
        visual_input_dim: int,
        num_classes: int = 2,
        conv_kernel_size: int = 3,
        max_len: int = 50,
        num_heads: int = 10,
        num_layers: int = 1,
        dim_feedforward: int = 800,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        # checkpoint保存やtest復元で使うため、入力次元と主要設定を保持する。
        self.input_dims = {
            "text": text_input_dim,
            "audio": audio_input_dim,
            "visual": visual_input_dim,
        }
        self.embedding_dim = EMBEDDING_DIM
        self.num_classes = num_classes

        # まず元特徴を3モダリティとも200次元にそろえる。
        self.conv_projection = ConvProjection(
            text_input_dim, audio_input_dim, visual_input_dim, conv_kernel_size
        )
        # 200次元化後は、各モダリティを別々のTransformerで読む。
        self.text_encoder = self._make_encoder(
            num_heads, num_layers, dim_feedforward, dropout
        )
        self.audio_encoder = self._make_encoder(
            num_heads, num_layers, dim_feedforward, dropout
        )
        self.visual_encoder = self._make_encoder(
            num_heads, num_layers, dim_feedforward, dropout
        )
        # 3モダリティを結合するので、分類器の入力は 200 * 3。
        self.classifier = nn.Linear(EMBEDDING_DIM * 3, num_classes)
        # positional encoding は学習しない固定値なので buffer として保存する。
        self.register_buffer(
            "positional_encoding",
            make_positional_encoding(max_len, EMBEDDING_DIM),
        )

        self.model_config = {
            "embedding_dim": EMBEDDING_DIM,
            "num_classes": num_classes,
            "conv_kernel_size": conv_kernel_size,
            "max_len": max_len,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
        }

    # 1モダリティ分のTransformer Encoder。
    def _make_encoder(
        self,
        num_heads: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
    ) -> nn.TransformerEncoder:
        # batch_first=True にして、入力形式を [B,T,D] のまま扱う。
        layer = nn.TransformerEncoderLayer(
            d_model=EMBEDDING_DIM,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        return nn.TransformerEncoder(layer, num_layers=num_layers)

    # positional encoding -> Transformer の順に処理する。
    def encode(self, x, encoder, valid_mask):
        # 時刻情報を足してからTransformerへ入れる。
        x = x + self.positional_encoding[:, : x.size(1)].to(x.device)
        # valid_mask=False のpadding時刻はattention対象から外す。
        x = encoder(x, src_key_padding_mask=~valid_mask)
        # 出力側もpadding位置を0に戻して、後続の平均poolingに混ざらないようにする。
        return x * valid_mask.unsqueeze(-1).to(x.dtype)

    # 3モダリティを結合し、validな時刻だけ平均して分類する。
    def forward(self, text, audio, visual, valid_mask, missing_mask=None):
        valid_mask = valid_mask.bool().to(text.device)

        # 1. 元特徴次元 -> 200次元へ変換する。
        text, audio, visual = self.conv_projection(text, audio, visual)
        # 2. モダリティごとに系列をTransformerでエンコードする。
        text = self.encode(text, self.text_encoder, valid_mask)
        audio = self.encode(audio, self.audio_encoder, valid_mask)
        visual = self.encode(visual, self.visual_encoder, valid_mask)

        # 3. 3モダリティの表現を結合する。
        sequence = torch.cat([text, audio, visual], dim=-1)
        # 4. paddingを除いた時刻だけ平均して、動画/発話単位の表現にする。
        time_mask = valid_mask.unsqueeze(-1).to(sequence.dtype)
        representation = (sequence * time_mask).sum(dim=1) / time_mask.sum(dim=1).clamp_min(1.0)
        # 5. 最後に2値分類する。
        logits = self.classifier(representation)

        return {
            "logits": logits,
            "joint_representation": representation,
            "joint_sequence": sequence,
            "text_representation": text,
            "audio_representation": audio,
            "visual_representation": visual,
        }
