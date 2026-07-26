"""CMU-MOSI の pickle を読む Dataset。"""

from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

DATASET_FILES = {
    "MOSI": Path("data") / "MOSI" / "mosi_raw.pkl",
}
ZERO_LABEL_POLICIES = {"positive", "negative", "exclude"}


# dataset 名から実データのパスを返す。
def resolve_dataset_path(dataset: str) -> Path:
    return DATASET_FILES[dataset.upper()].resolve()


# pickle を一度だけ読み込んで使い回す。
@lru_cache(maxsize=2)
def load_pickle(path: str):
    # MOSIのpickleは train/valid/test をまとめて持っている。
    with open(path, "rb") as f:
        return pickle.load(f)


# val / validation を valid にそろえる。
def normalize_split(split: str) -> str:
    if split in ("val", "validation"):
        return "valid"
    return split


# MOSI の連続スコアを2値ラベルにする。
def binary_label(score: float, zero_label_policy: str = "negative") -> int:
    # negative設定では、score=0 は positive に入れない。
    if zero_label_policy == "positive":
        return int(score >= 0)
    return int(score > 0)


# text の左 padding が終わる位置を探す。
def first_valid_step(text: np.ndarray) -> int:
    # textが全て0の時刻をpaddingとみなし、最初に非0になる時刻を探す。
    active = np.any(np.nan_to_num(text) != 0, axis=-1)
    return int(np.flatnonzero(active)[0])


# split 内の特徴次元を返す。
def input_dims(split_data) -> dict:
    return {
        "text": split_data["text"].shape[-1],
        "audio": split_data["audio"].shape[-1],
        "visual": split_data["vision"].shape[-1],
    }


# 学習前に使うデータ概要を返す。
def inspect_mosi_file(dataset: str = "MOSI", zero_label_policy: str = "negative"):
    # モデル初期化に必要な入力次元と最大系列長をここで確認する。
    path = resolve_dataset_path(dataset)
    data = load_pickle(str(path))

    report = {
        "dataset": dataset.upper(),
        "file": str(path),
        "zero_label_policy": zero_label_policy,
        "input_dims": input_dims(data["train"]),
        "splits": {},
    }

    max_len = 0
    for split in ("train", "valid", "test"):
        # labels は [N,1,1] のような形なので [N] に潰す。
        labels = np.asarray(data[split]["labels"]).reshape(len(data[split]["labels"]), -1)[:, 0]
        # 左paddingを落とした後の実系列長をsplitごとに見る。
        starts = [first_valid_step(text) for text in data[split]["text"]]
        lengths = [data[split]["text"].shape[1] - start for start in starts]
        max_len = max(max_len, max(lengths))

        report["splits"][split] = {
            "samples": len(labels),
            "text_shape": list(data[split]["text"].shape),
            "audio_shape": list(data[split]["audio"].shape),
            "visual_shape": list(data[split]["vision"].shape),
            "label_shape": list(np.asarray(data[split]["labels"]).shape),
            "min_length": min(lengths),
            "max_length": max(lengths),
            "label_min": float(labels.min()),
            "label_max": float(labels.max()),
            "zero_label_count": int(np.isclose(labels, 0).sum()),
        }

    report["max_sequence_length"] = max_len
    return report


class MosiDataset(Dataset):
    """MOSI の1サンプルを Text/Audio/Visual/Label で返す。"""

    # dataset名とsplitを指定して読み込む。
    def __init__(
        self,
        dataset: str,
        split: str,
        zero_label_policy: str = "negative",
    ) -> None:
        # splitごとの辞書を取り出す。中身は text/audio/vision/labels/id。
        self.dataset = dataset.upper()
        self.split = normalize_split(split)
        self.zero_label_policy = zero_label_policy
        self.data_path = resolve_dataset_path(dataset)
        self.data = load_pickle(str(self.data_path))[self.split]

        # labels は連続値なので、__getitem__で2値ラベルへ変換する。
        labels = np.asarray(self.data["labels"])
        self.labels = labels.reshape(labels.shape[0], -1)[:, 0].astype(np.float32)
        self.indices = np.arange(len(self.labels))
        if zero_label_policy == "exclude":
            # score=0 を使わない設定のときだけ、ここでindexから落とす。
            self.indices = np.flatnonzero(~np.isclose(self.labels, 0))

        # モデル作成時に使うため、元特徴次元と最大系列長を保持する。
        self.input_dims = input_dims(self.data)
        self.sequence_lengths = [
            self.data["text"].shape[1] - first_valid_step(self.data["text"][i])
            for i in self.indices
        ]
        self.max_sequence_length = max(self.sequence_lengths)

    # サンプル数を返す。
    def __len__(self) -> int:
        return len(self.indices)

    # 1サンプルを取り出す。
    def __getitem__(self, item: int):
        index = int(self.indices[item])
        # MOSIは左paddingされているので、先頭paddingを落としてから返す。
        start = first_valid_step(self.data["text"][index])

        # model側でConvするので、Datasetでは元特徴次元のまま返す。
        text = self._feature("text", index, start)
        audio = self._feature("audio", index, start)
        visual = self._feature("vision", index, start)
        raw_label = float(self.labels[index])

        return {
            "text": text,
            "audio": audio,
            "visual": visual,
            "label": torch.tensor(binary_label(raw_label, self.zero_label_policy)),
            "raw_label": torch.tensor(raw_label, dtype=torch.float32),
            "sample_id": str(np.asarray(self.data["id"])[index]),
        }

    # padding を落として float32 Tensor にする。
    def _feature(self, key: str, index: int, start: int):
        value = self.data[key][index, start:]
        value = np.nan_to_num(value).astype(np.float32)
        return torch.from_numpy(value.copy())
