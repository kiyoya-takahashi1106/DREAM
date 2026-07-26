#!/usr/bin/env python3
"""DREAM Stage 1 の学習スクリプト。"""

from __future__ import annotations

import argparse
import os
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset.mosi_dataset import MosiDataset, inspect_mosi_file
from model.pretrained_model import PretrainedModel
from utils.collate_fn import MosiCollator
from utils.missing_mask import (
    MissingPatternSampler,
    apply_modality_mask,
    parse_custom_probabilities,
    pattern_mask,
)
from utils.utility import calculate_metrics, make_exp_name, set_seed

tqdm.write(torch.__version__)


# CLI 引数を定義し、学習条件・モデル構成・欠損設定を受け取る。
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DREAM's Stage 1 pretrained model"
    )
    parser.add_argument("--dataset", default="MOSI")
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)

    parser.add_argument("--conv_kernel_size", type=int, default=3)
    parser.add_argument("--num_heads", type=int, default=10)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dim_feedforward", type=int, default=800)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument(
        "--missing_policy",
        choices=("complete_only", "mixed_inter"),
        default="mixed_inter",
    )
    parser.add_argument("--missing_rate", type=float, default=0.5)
    parser.add_argument(
        "--custom_subset_probabilities",
        default=None,
        help='Conditional JSON weights, e.g. \'{"TA":1,"TV":1,"AV":1,"T":1,"A":1,"V":1}\'',
    )
    parser.add_argument(
        "--validation_pattern",
        choices=("TAV", "TA", "TV", "AV", "T", "A", "V"),
        default="TAV",
    )
    parser.add_argument("--exp_name", default=None)
    return parser.parse_args()


# Tensor をまとめて GPU/CPU に移す。
def to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


# 1 epoch 分の validation を行う。
def validate(model, dataloader, criterion, device, pattern, num_classes):
    model.eval()
    loss_sum = 0.0
    pred, true = [], []

    with torch.no_grad():
        for batch in tqdm(dataloader):
            batch = to_device(batch, device)
            # validationでは指定した1種類の欠損パターンだけで評価する。
            missing_mask = pattern_mask(pattern, batch["text"].size(0), device)
            text, audio, visual = apply_modality_mask(
                batch["text"], batch["audio"], batch["visual"], missing_mask
            )
            # modelの返り値は辞書なので、分類に使うlogitsだけlossに使う。
            output = model(text, audio, visual, batch["valid_mask"], missing_mask)
            loss_sum += criterion(output["logits"], batch["label"]).item()
            pred += output["logits"].argmax(dim=1).cpu().tolist()
            true += batch["label"].cpu().tolist()

    return loss_sum / len(dataloader), calculate_metrics(pred, true, num_classes)


# Stage 1 の学習を実行する。
def train(args):
    exp_name = args.exp_name or make_exp_name(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 実データを見て、元特徴次元と最大系列長を決める。
    data_report = inspect_mosi_file(args.dataset)
    input_dims = data_report["input_dims"]
    max_len = data_report["max_sequence_length"]

    # Datasetは元特徴次元のまま返し、200次元化はmodel内部で行う。
    model = PretrainedModel(
        text_input_dim=input_dims["text"],
        audio_input_dim=input_dims["audio"],
        visual_input_dim=input_dims["visual"],
        num_classes=args.num_classes,
        conv_kernel_size=args.conv_kernel_size,
        max_len=max_len,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
    ).to(device)

    # trainはshuffleあり、validationは固定順で読む。
    train_dataset = MosiDataset(args.dataset, "train")
    val_dataset = MosiDataset(args.dataset, "valid")
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=MosiCollator()
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=MosiCollator()
    )

    # 保存先は exp_name と seed で分ける。
    os.makedirs(f"saved_models/{args.dataset}/best_{exp_name}", exist_ok=True)
    log_dir = f"runs/train/{args.dataset}/{exp_name}/seed{args.seed}"
    writer = SummaryWriter(log_dir=log_dir)
    tqdm.write(f"TensorBoard logs will be saved to: {log_dir}")
    tqdm.write(f"Input dims: {input_dims}, max_len: {max_len}")

    # optimizerはDREAM設定に合わせてAdam、schedulerはCosineAnnealingLR。
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(args.learning_rate), weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=0
    )
    sampler = MissingPatternSampler(
        missing_policy=args.missing_policy,
        missing_rate=args.missing_rate,
        custom_probabilities=parse_custom_probabilities(args.custom_subset_probabilities),
        seed=args.seed,
    )

    best_f1 = 0.0
    best_model_path = f"saved_models/{args.dataset}/best_{exp_name}/seed{args.seed}.pth"

    for epoch in tqdm(range(args.epochs)):
        # まず1epoch分trainする。
        model.train()
        loss_list = []
        pattern_count = Counter()

        for batch in tqdm(train_loader):
            batch = to_device(batch, device)
            # 欠損マスクはbatchごとに作り直す。
            _, missing_mask, counts = sampler.sample(batch["text"].size(0), device)
            pattern_count.update(counts)
            text, audio, visual = apply_modality_mask(
                batch["text"], batch["audio"], batch["visual"], missing_mask
            )

            # forward -> loss -> backward -> update の通常の学習処理。
            output = model(text, audio, visual, batch["valid_mask"], missing_mask)
            loss = criterion(output["logits"], batch["label"])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_list.append(loss.item())

        # 1epoch終わったらvalidationし、weighted F1でbestを判断する。
        scheduler.step()
        train_loss = sum(loss_list) / len(loss_list)
        val_loss, metrics = validate(
            model, val_loader, criterion, device, args.validation_pattern, args.num_classes
        )
        weighted_f1 = metrics["weighted_f1"]

        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Validation", val_loss, epoch)
        writer.add_scalar("F1/Validation/Weighted", weighted_f1, epoch)

        tqdm.write(
            f"Epoch {epoch}: train_loss={train_loss:.6f}, "
            f"val_loss={val_loss:.6f}, weighted_f1={weighted_f1:.4f}"
        )
        tqdm.write(f"Training modality counts: {dict(pattern_count)}")

        if weighted_f1 >= best_f1:
            # test_stage1.pyで復元できるように、モデル設定も一緒に保存する。
            best_f1 = weighted_f1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "exp_name": exp_name,
                    "seed": args.seed,
                    "input_dims": input_dims,
                    "model_config": model.model_config,
                    "missing_config": {
                        "policy": args.missing_policy,
                        "rate": args.missing_rate,
                        "custom_probabilities": parse_custom_probabilities(
                            args.custom_subset_probabilities
                        ),
                    },
                    "zero_label_policy": data_report["zero_label_policy"],
                },
                best_model_path,
            )
            tqdm.write(f"We've saved the new model (Weighted F1: {weighted_f1:.4f})")
            tqdm.write(f"Best model: {best_model_path}")

    tqdm.write(f"Best Weighted F1 Score: {best_f1:.4f}")
    writer.close()


if __name__ == "__main__":
    _args = parse_args()
    for arg in vars(_args):
        tqdm.write(f"{arg}: {getattr(_args, arg)}")
    set_seed(_args.seed)
    train(_args)
