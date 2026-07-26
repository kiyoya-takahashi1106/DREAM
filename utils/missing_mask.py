"""Stage 1 のモダリティ欠損処理。"""

from __future__ import annotations

import json
import random
from collections import Counter
from typing import Dict, Mapping, Optional, Tuple

import torch
from torch import Tensor

MODALITY_PATTERNS: Dict[str, Tuple[int, int, int]] = {
    "TAV": (1, 1, 1),
    "TA": (1, 1, 0),
    "TV": (1, 0, 1),
    "AV": (0, 1, 1),
    "T": (1, 0, 0),
    "A": (0, 1, 0),
    "V": (0, 0, 1),
    "EMPTY": (0, 0, 0),
}
TRAIN_MISSING_PATTERNS = ("TA", "TV", "AV", "T", "A", "V")


# 文字列の欠損パターンを batch 用の bool missing_mask に変換する。
def pattern_mask(pattern: str, batch_size: int, device=None) -> Tensor:
    # 例: "TA" -> [True, True, False] をbatch_size分に広げる。
    return torch.tensor(
        MODALITY_PATTERNS[pattern], dtype=torch.bool, device=device
    ).unsqueeze(0).expand(batch_size, -1)


# missing_mask が False のモダリティを 0 にする。
def apply_modality_mask(
    text: Tensor, audio: Tensor, visual: Tensor, missing_mask: Tensor
) -> Tuple[Tensor, Tensor, Tensor]:
    missing_mask = missing_mask.to(text.device)
    # missing_maskの列順は Text, Audio, Visual。
    return (
        text * missing_mask[:, 0, None, None].to(text.dtype),
        audio * missing_mask[:, 1, None, None].to(audio.dtype),
        visual * missing_mask[:, 2, None, None].to(visual.dtype),
    )


# JSON 文字列の欠損パターン重みを読み込む。未指定なら等重み。
def parse_custom_probabilities(value: Optional[str]) -> Dict[str, float]:
    if value in (None, ""):
        # 未指定時は6種類の欠損パターンを同じ重みで使う。
        return {pattern: 1.0 for pattern in TRAIN_MISSING_PATTERNS}
    parsed = json.loads(value)
    return {pattern: float(parsed[pattern]) for pattern in TRAIN_MISSING_PATTERNS}


class MissingPatternSampler:
    """完全データと欠損データを混ぜてサンプリングする。"""

    # 欠損率と欠損パターン重みを保持する。
    def __init__(
        self,
        missing_policy: str,
        missing_rate: float,
        custom_probabilities: Optional[Mapping[str, float]] = None,
        seed: int = 0,
    ) -> None:
        self.missing_policy = missing_policy
        self.missing_rate = missing_rate
        self.random = random.Random(seed)

        # custom_probabilitiesは重みなので、合計1になるよう正規化する。
        weights = custom_probabilities or {p: 1.0 for p in TRAIN_MISSING_PATTERNS}
        total = sum(weights[p] for p in TRAIN_MISSING_PATTERNS)
        self.weights = [weights[p] / total for p in TRAIN_MISSING_PATTERNS]

    # batch 内の各サンプルに対して欠損パターンを作る。
    def sample(self, batch_size: int, device=None):
        if self.missing_policy == "complete_only":
            # 完全データのみで学習する設定。
            patterns = ["TAV"] * batch_size
        else:
            # missing_rateの確率で、6種類の欠損パターンから1つ選ぶ。
            patterns = [
                "TAV"
                if self.random.random() >= self.missing_rate
                else self.random.choices(TRAIN_MISSING_PATTERNS, self.weights)[0]
                for _ in range(batch_size)
            ]
        missing_mask = torch.tensor(
            [MODALITY_PATTERNS[p] for p in patterns], dtype=torch.bool, device=device
        )
        return patterns, missing_mask, Counter(patterns)
