#!/usr/bin/env python3
"""DREAM Stage 1 の評価スクリプト。"""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.mosi_dataset import MosiDataset
from model.pretrained_model import PretrainedModel
from utils.collate_fn import MosiCollator
from utils.missing_mask import MODALITY_PATTERNS, apply_modality_mask, pattern_mask
from utils.utility import calculate_metrics, load_checkpoint, set_seed

tqdm.write(torch.__version__)


# 評価に必要な引数を受け取る。
def args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", type=str)
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--exp_name", type=str, default=None)
    return parser.parse_args()


# checkpoint の設定からモデルを復元する。
def build_model(checkpoint):
    # 学習時にcheckpointへ保存した入力次元・モデル設定をそのまま使う。
    dims = checkpoint["input_dims"]
    config = checkpoint["model_config"]
    model = PretrainedModel(
        text_input_dim=dims["text"],
        audio_input_dim=dims["audio"],
        visual_input_dim=dims["visual"],
        num_classes=config["num_classes"],
        conv_kernel_size=config["conv_kernel_size"],
        max_len=config["max_len"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        dim_feedforward=config["dim_feedforward"],
        dropout=config["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


# 指定した欠損パターンで評価する。
def evaluate(model, dataloader, device, pattern, num_classes):
    model.eval()
    pred, true = [], []

    with torch.no_grad():
        for batch in tqdm(dataloader):
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            # 評価したい欠損パターンをbatch全体へ同じように適用する。
            missing_mask = pattern_mask(pattern, batch["text"].size(0), device)
            text, audio, visual = apply_modality_mask(
                batch["text"], batch["audio"], batch["visual"], missing_mask
            )
            output = model(text, audio, visual, batch["valid_mask"], missing_mask)
            # logitsの最大値を予測クラスとして集める。
            pred += output["logits"].argmax(dim=1).cpu().tolist()
            true += batch["label"].cpu().tolist()

    return calculate_metrics(pred, true, num_classes)


# 全モダリティパターンで test 評価する。
def test(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(args.checkpoint_path, device)

    # 誤って別seed/別実験のcheckpointを評価しないように確認する。
    if args.seed is not None and args.seed != checkpoint["seed"]:
        raise ValueError("seed is different from checkpoint")
    if args.exp_name is not None and args.exp_name != checkpoint["exp_name"]:
        raise ValueError("exp_name is different from checkpoint")

    # labelの0扱いは学習時と同じ設定をcheckpointから使う。
    dataset = MosiDataset(
        args.dataset, "test", zero_label_policy=checkpoint["zero_label_policy"]
    )
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, collate_fn=MosiCollator()
    )
    model = build_model(checkpoint).to(device)

    # TAV, TA, ..., EMPTY の全パターンを順番に評価する。
    for pattern in MODALITY_PATTERNS:
        metrics = evaluate(
            model,
            dataloader,
            device,
            pattern,
            checkpoint["model_config"]["num_classes"],
        )
        tqdm.write(
            f"{pattern}: accuracy={metrics['accuracy']:.4f}, "
            f"macro_f1={metrics['macro_f1']:.4f}, "
            f"weighted_f1={metrics['weighted_f1']:.4f}"
        )


if __name__ == "__main__":
    _args = args()
    for arg in vars(_args):
        tqdm.write(f"{arg}: {getattr(_args, arg)}")
    set_seed(_args.seed)
    test(_args)
