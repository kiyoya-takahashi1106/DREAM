"""可変長のMOSIサンプルをbatchにまとめる。"""

from __future__ import annotations

import torch
from torch.nn.utils.rnn import pad_sequence


class MosiCollator:
    """Text/Audio/Visual を右 padding して valid_mask を作る。"""

    # DataLoader から呼ばれて batch を作る。
    def __call__(self, samples):
        lengths = torch.tensor([x["text"].size(0) for x in samples])
        max_len = int(lengths.max())
        valid_mask = torch.arange(max_len).unsqueeze(0) < lengths.unsqueeze(1)

        return {
            "text": pad_sequence([x["text"] for x in samples], batch_first=True),
            "audio": pad_sequence([x["audio"] for x in samples], batch_first=True),
            "visual": pad_sequence([x["visual"] for x in samples], batch_first=True),
            "valid_mask": valid_mask,
            "label": torch.stack([x["label"] for x in samples]).long(),
            "raw_label": torch.stack([x["raw_label"] for x in samples]),
            "sample_id": [x["sample_id"] for x in samples],
            "lengths": lengths,
        }
