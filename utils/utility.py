"""実験で使う最小限の共通関数。"""

from __future__ import annotations

import random
import re
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


# 乱数 seed を固定する。
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# accuracy と F1 を計算する。
def calculate_metrics(predictions, labels, num_classes=2):
    class_labels = list(range(num_classes))
    class_f1 = f1_score(
        labels, predictions, labels=class_labels, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(
                labels, predictions, labels=class_labels, average="macro", zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                labels,
                predictions,
                labels=class_labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "class_f1": {str(i): float(v) for i, v in enumerate(class_f1)},
        "label_distribution": dict(Counter(labels)),
        "prediction_distribution": dict(Counter(predictions)),
    }


# 主要な実験設定から保存名を作る。
def make_exp_name(args) -> str:
    learning_rate = format(float(args.learning_rate), ".0e")
    missing_rate = format(float(args.missing_rate), "g")
    dropout = format(float(args.dropout), "g")
    name = (
        f"lr{learning_rate}_d200_h{args.num_heads}"
        f"_l{args.num_layers}_ff{args.dim_feedforward}"
        f"_do{dropout}_k{args.conv_kernel_size}"
        f"_mp{args.missing_policy}_mr{missing_rate}"
    )
    return re.sub(r"[^A-Za-z0-9_.+-]", "-", name)


# checkpoint を読み込む。
def load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)
