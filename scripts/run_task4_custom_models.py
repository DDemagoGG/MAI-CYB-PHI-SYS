#!/usr/bin/env python3
import argparse
import csv
import json
import math
import random
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms as T


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class EvalResult:
    loss: float
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    precision_per_class: Dict[str, float]
    recall_per_class: Dict[str, float]
    f1_per_class: Dict[str, float]
    roc_auc_binary: float
    confusion_matrix: List[List[int]]


@dataclass
class CustomConfig:
    run_stage: str
    model_name: str
    family: str
    augmentation: str
    use_scheduler: bool
    use_weighted_loss: bool
    use_weighted_sampler: bool
    use_tta: bool
    lr: float
    weight_decay: float
    batch_size: int
    epochs: int
    dropout: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 4: Custom model implementation and evaluation")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--task2-summary",
        type=Path,
        default=Path("outputs/baseline_run_20260421_080418/summary.csv"),
        help="Path to task 2 summary.csv",
    )
    parser.add_argument(
        "--task3-baseline-vs-improved",
        type=Path,
        default=Path("outputs/improved_run_20260421_085343/baseline_vs_improved.csv"),
        help="Path to task 3 baseline_vs_improved.csv",
    )
    parser.add_argument(
        "--task3-experiments-summary",
        type=Path,
        default=Path("outputs/improved_run_20260421_085343/experiments_summary.csv"),
        help="Path to task 3 experiments_summary.csv",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs-base", type=int, default=12)
    parser.add_argument("--epochs-improved", type=int, default=12)
    parser.add_argument("--fast", action="store_true", help="Quick sanity run with fewer epochs")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = 2, dropout: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32, dropout=dropout),
            ConvBlock(32, 64, dropout=dropout),
            ConvBlock(64, 128, dropout=dropout),
            ConvBlock(128, 256, dropout=dropout),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class PositionalEncoding(nn.Module):
    def __init__(self, seq_len: int, dim: int):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos_embed


class CustomTransformer(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")

        num_patches_side = image_size // patch_size
        num_patches = num_patches_side * num_patches_side

        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.pos_encoding = PositionalEncoding(seq_len=num_patches + 1, dim=embed_dim)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)

        cls_token = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls_token, x], dim=1)

        x = self.pos_encoding(x)
        x = self.dropout(x)
        x = self.encoder(x)
        x = self.norm(x[:, 0])
        return self.head(x)


def build_custom_model(model_name: str, num_classes: int, dropout: float) -> nn.Module:
    if model_name == "custom_cnn":
        return CustomCNN(num_classes=num_classes, dropout=dropout)
    if model_name == "custom_transformer":
        return CustomTransformer(num_classes=num_classes, dropout=dropout)
    raise ValueError(f"Unsupported custom model: {model_name}")


def build_transforms(augmentation: str) -> Tuple[object, object]:
    eval_transform = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    if augmentation == "none":
        train_transform = eval_transform
    elif augmentation == "light":
        train_transform = T.Compose(
            [
                T.Resize(256),
                T.RandomResizedCrop(224, scale=(0.85, 1.0)),
                T.RandomHorizontalFlip(p=0.5),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    elif augmentation == "strong":
        train_transform = T.Compose(
            [
                T.Resize(256),
                T.RandomResizedCrop(224, scale=(0.75, 1.0), ratio=(0.8, 1.25)),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomApply(
                    [T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)], p=0.8
                ),
                T.RandomRotation(degrees=12),
                T.ToTensor(),
                T.RandomErasing(p=0.2, scale=(0.01, 0.08), ratio=(0.3, 3.3), value="random"),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    else:
        raise ValueError(f"Unsupported augmentation mode: {augmentation}")

    return train_transform, eval_transform


def create_datasets(data_dir: Path, train_transform, eval_transform):
    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_transform)
    test_ds = datasets.ImageFolder(data_dir / "test", transform=eval_transform)
    result_ds = datasets.ImageFolder(data_dir / "result", transform=eval_transform)

    if train_ds.class_to_idx != test_ds.class_to_idx or train_ds.class_to_idx != result_ds.class_to_idx:
        raise RuntimeError("Class mapping mismatch between train/test/result")

    return train_ds, test_ds, result_ds


def class_weights_from_targets(targets: List[int], num_classes: int) -> np.ndarray:
    counts = np.bincount(np.array(targets), minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    total = counts.sum()
    return total / (num_classes * counts)


def create_loaders(
    train_ds,
    test_ds,
    result_ds,
    batch_size: int,
    workers: int,
    use_weighted_sampler: bool,
):
    sampler = None
    shuffle = True
    if use_weighted_sampler:
        wpc = class_weights_from_targets(train_ds.targets, len(train_ds.classes))
        sample_weights = [wpc[t] for t in train_ds.targets]
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
        shuffle = False

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    result_loader = DataLoader(result_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    return train_loader, test_loader, result_loader


def binary_roc_auc(y_true: np.ndarray, y_score_pos: np.ndarray) -> float:
    pos_mask = y_true == 1
    n_pos = int(pos_mask.sum())
    n_neg = int((~pos_mask).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score_pos)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score_pos) + 1)

    sum_ranks_pos = ranks[pos_mask].sum()
    u = sum_ranks_pos - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


def confusion_and_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score_pos: np.ndarray,
    class_names: List[str],
) -> Tuple[float, float, float, Dict[str, float], Dict[str, float], Dict[str, float], List[List[int]], float]:
    n_classes = len(class_names)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    precision_per_class = {}
    recall_per_class = {}
    f1_per_class = {}

    for i, name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        precision_per_class[name] = float(precision)
        recall_per_class[name] = float(recall)
        f1_per_class[name] = float(f1)

    precision_macro = float(np.mean(list(precision_per_class.values())))
    recall_macro = float(np.mean(list(recall_per_class.values())))
    f1_macro = float(np.mean(list(f1_per_class.values())))
    accuracy = float((y_true == y_pred).mean())
    roc_auc = binary_roc_auc(y_true, y_score_pos) if n_classes == 2 else float("nan")

    return (
        accuracy,
        precision_macro,
        recall_macro,
        precision_per_class,
        recall_per_class,
        f1_per_class,
        cm.tolist(),
        roc_auc,
    )


def forward_probs(model: nn.Module, x: torch.Tensor, use_tta: bool) -> torch.Tensor:
    logits = model(x)
    probs = torch.softmax(logits, dim=1)
    if not use_tta:
        return probs

    x_flip = torch.flip(x, dims=[3])
    probs_flip = torch.softmax(model(x_flip), dim=1)
    return 0.5 * (probs + probs_flip)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: List[str],
    use_tta: bool,
) -> EvalResult:
    model.eval()
    total_loss = 0.0
    total_count = 0

    true_list: List[np.ndarray] = []
    pred_list: List[np.ndarray] = []
    score_pos_list: List[np.ndarray] = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x)
            loss = criterion(logits, y)
            probs = forward_probs(model, x, use_tta=use_tta)
            preds = probs.argmax(dim=1)

            total_loss += loss.item() * y.size(0)
            total_count += y.size(0)

            true_list.append(y.cpu().numpy())
            pred_list.append(preds.cpu().numpy())
            if probs.size(1) == 2:
                score_pos_list.append(probs[:, 1].cpu().numpy())

    y_true = np.concatenate(true_list)
    y_pred = np.concatenate(pred_list)
    y_score_pos = np.concatenate(score_pos_list) if score_pos_list else np.array([])

    (
        accuracy,
        precision_macro,
        recall_macro,
        precision_per_class,
        recall_per_class,
        f1_per_class,
        confusion_matrix,
        roc_auc,
    ) = confusion_and_metrics(y_true, y_pred, y_score_pos, class_names)

    return EvalResult(
        loss=float(total_loss / max(total_count, 1)),
        accuracy=accuracy,
        precision_macro=precision_macro,
        recall_macro=recall_macro,
        f1_macro=float(np.mean(list(f1_per_class.values()))),
        precision_per_class=precision_per_class,
        recall_per_class=recall_per_class,
        f1_per_class=f1_per_class,
        roc_auc_binary=roc_auc,
        confusion_matrix=confusion_matrix,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_count = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        total_count += y.size(0)

    return total_loss / max(total_count, 1)


def save_json(path: Path, payload: Dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def save_confusion_csv(path: Path, class_names: List[str], cm: List[List[int]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred", *class_names])
        for cls, row in zip(class_names, cm):
            writer.writerow([cls, *row])


def write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_bool(v: str) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes"}


def load_task2_summary(path: Path) -> Dict[str, Dict[str, float]]:
    rows = load_csv_rows(path)
    out: Dict[str, Dict[str, float]] = {}
    for row in rows:
        model = row["model"]
        out[model] = {k: float(v) for k, v in row.items() if k != "model"}
    return out


def load_task3_best_techniques(
    baseline_vs_improved_path: Path,
    experiments_summary_path: Path,
) -> Dict[str, Dict[str, object]]:
    best_rows = load_csv_rows(baseline_vs_improved_path)
    exp_rows = load_csv_rows(experiments_summary_path)

    by_exp_id = {r["experiment_id"]: r for r in exp_rows}
    by_family: Dict[str, Dict[str, object]] = {}

    for row in best_rows:
        family = row["family"]
        exp_id = row["improved_experiment_id"]
        if exp_id not in by_exp_id:
            raise RuntimeError(f"Experiment {exp_id} from baseline_vs_improved not found in experiments_summary")

        exp = by_exp_id[exp_id]
        by_family[family] = {
            "source_experiment_id": exp_id,
            "augmentation": exp["augmentation"],
            "use_scheduler": parse_bool(exp["scheduler"]),
            "use_weighted_loss": parse_bool(exp["weighted_loss"]),
            "use_weighted_sampler": parse_bool(exp["weighted_sampler"]),
            "use_tta": parse_bool(exp["tta"]),
            "lr": float(exp["lr_head"]),
            "weight_decay": float(exp["weight_decay"]),
            "batch_size": int(float(exp["batch_size"])),
        }

    if "cnn" not in by_family or "transformer" not in by_family:
        raise RuntimeError("Task3 best-techniques must contain cnn and transformer rows")

    return by_family


def run_one_training(
    config: CustomConfig,
    data_dir: Path,
    workers: int,
    device: torch.device,
    model_dir: Path,
) -> Dict[str, object]:
    model_dir.mkdir(parents=True, exist_ok=True)

    train_transform, eval_transform = build_transforms(config.augmentation)
    train_ds, test_ds, result_ds = create_datasets(data_dir, train_transform, eval_transform)
    class_names = train_ds.classes

    train_loader, test_loader, result_loader = create_loaders(
        train_ds,
        test_ds,
        result_ds,
        batch_size=config.batch_size,
        workers=workers,
        use_weighted_sampler=config.use_weighted_sampler,
    )

    model = build_custom_model(config.model_name, num_classes=2, dropout=config.dropout).to(device)

    class_weights = None
    if config.use_weighted_loss:
        w = class_weights_from_targets(train_ds.targets, len(class_names))
        class_weights = torch.as_tensor(w, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(config.epochs, 1))
        if config.use_scheduler
        else None
    )

    history = []
    best_state = deepcopy(model.state_dict())
    best_test_f1 = -math.inf

    for epoch in range(1, config.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_result = evaluate(model, test_loader, criterion, device, class_names, use_tta=config.use_tta)

        if scheduler is not None:
            scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "test": asdict(test_result),
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        print(
            f"[{config.run_stage}/{config.model_name}] epoch={epoch}/{config.epochs} "
            f"train_loss={train_loss:.4f} test_f1={test_result.f1_macro:.4f}"
        )

        if test_result.f1_macro > best_test_f1:
            best_test_f1 = test_result.f1_macro
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), model_dir / "best.pt")

    metrics_test = evaluate(model, test_loader, criterion, device, class_names, use_tta=config.use_tta)
    metrics_result = evaluate(model, result_loader, criterion, device, class_names, use_tta=config.use_tta)

    save_json(model_dir / "config.json", asdict(config))
    save_json(model_dir / "history.json", {"history": history})
    save_json(model_dir / "metrics_test.json", {"class_names": class_names, **asdict(metrics_test)})
    save_json(model_dir / "metrics_result.json", {"class_names": class_names, **asdict(metrics_result)})
    save_confusion_csv(model_dir / "cm_test.csv", class_names, metrics_test.confusion_matrix)
    save_confusion_csv(model_dir / "cm_result.csv", class_names, metrics_result.confusion_matrix)

    return {
        "run_stage": config.run_stage,
        "model": config.model_name,
        "family": config.family,
        "augmentation": config.augmentation,
        "scheduler": config.use_scheduler,
        "weighted_loss": config.use_weighted_loss,
        "weighted_sampler": config.use_weighted_sampler,
        "tta": config.use_tta,
        "lr": config.lr,
        "weight_decay": config.weight_decay,
        "batch_size": config.batch_size,
        "epochs": config.epochs,
        "test_accuracy": metrics_test.accuracy,
        "test_precision_macro": metrics_test.precision_macro,
        "test_recall_macro": metrics_test.recall_macro,
        "test_f1_macro": metrics_test.f1_macro,
        "test_roc_auc_binary": metrics_test.roc_auc_binary,
        "result_accuracy": metrics_result.accuracy,
        "result_precision_macro": metrics_result.precision_macro,
        "result_recall_macro": metrics_result.recall_macro,
        "result_f1_macro": metrics_result.f1_macro,
        "result_roc_auc_binary": metrics_result.roc_auc_binary,
    }


def make_base_configs(epochs_base: int) -> List[CustomConfig]:
    return [
        CustomConfig(
            run_stage="custom_base",
            model_name="custom_cnn",
            family="cnn",
            augmentation="none",
            use_scheduler=False,
            use_weighted_loss=False,
            use_weighted_sampler=False,
            use_tta=False,
            lr=1e-3,
            weight_decay=1e-4,
            batch_size=32,
            epochs=epochs_base,
            dropout=0.2,
        ),
        CustomConfig(
            run_stage="custom_base",
            model_name="custom_transformer",
            family="transformer",
            augmentation="none",
            use_scheduler=False,
            use_weighted_loss=False,
            use_weighted_sampler=False,
            use_tta=False,
            lr=1e-3,
            weight_decay=1e-4,
            batch_size=16,
            epochs=epochs_base,
            dropout=0.1,
        ),
    ]


def make_improved_configs(
    epochs_improved: int,
    task3_techniques: Dict[str, Dict[str, object]],
) -> List[CustomConfig]:
    cnn_t = task3_techniques["cnn"]
    tr_t = task3_techniques["transformer"]

    return [
        CustomConfig(
            run_stage="custom_improved",
            model_name="custom_cnn",
            family="cnn",
            augmentation=str(cnn_t["augmentation"]),
            use_scheduler=bool(cnn_t["use_scheduler"]),
            use_weighted_loss=bool(cnn_t["use_weighted_loss"]),
            use_weighted_sampler=bool(cnn_t["use_weighted_sampler"]),
            use_tta=bool(cnn_t["use_tta"]),
            lr=float(cnn_t["lr"]),
            weight_decay=float(cnn_t["weight_decay"]),
            batch_size=int(cnn_t["batch_size"]),
            epochs=epochs_improved,
            dropout=0.2,
        ),
        CustomConfig(
            run_stage="custom_improved",
            model_name="custom_transformer",
            family="transformer",
            augmentation=str(tr_t["augmentation"]),
            use_scheduler=bool(tr_t["use_scheduler"]),
            use_weighted_loss=bool(tr_t["use_weighted_loss"]),
            use_weighted_sampler=bool(tr_t["use_weighted_sampler"]),
            use_tta=bool(tr_t["use_tta"]),
            lr=float(tr_t["lr"]),
            weight_decay=float(tr_t["weight_decay"]),
            batch_size=int(tr_t["batch_size"]),
            epochs=epochs_improved,
            dropout=0.1,
        ),
    ]


def by_model(rows: List[Dict[str, object]], model_name: str) -> Dict[str, object]:
    for r in rows:
        if r["model"] == model_name:
            return r
    raise RuntimeError(f"Row for model={model_name} not found")


def build_vs_task2(
    custom_base_rows: List[Dict[str, object]],
    task2_summary: Dict[str, Dict[str, float]],
) -> List[Dict[str, object]]:
    mapping = {
        "custom_cnn": "resnet18",
        "custom_transformer": "vit_b_16",
    }
    out = []
    for custom_model, base_model in mapping.items():
        row = by_model(custom_base_rows, custom_model)
        base = task2_summary[base_model]
        out.append(
            {
                "custom_model": custom_model,
                "family": row["family"],
                "task2_model": base_model,
                "task2_test_f1_macro": base["test_f1_macro"],
                "custom_test_f1_macro": row["test_f1_macro"],
                "delta_test_f1_macro": float(row["test_f1_macro"]) - float(base["test_f1_macro"]),
                "task2_result_f1_macro": base["result_f1_macro"],
                "custom_result_f1_macro": row["result_f1_macro"],
                "delta_result_f1_macro": float(row["result_f1_macro"]) - float(base["result_f1_macro"]),
                "task2_test_accuracy": base["test_accuracy"],
                "custom_test_accuracy": row["test_accuracy"],
                "delta_test_accuracy": float(row["test_accuracy"]) - float(base["test_accuracy"]),
                "task2_result_accuracy": base["result_accuracy"],
                "custom_result_accuracy": row["result_accuracy"],
                "delta_result_accuracy": float(row["result_accuracy"]) - float(base["result_accuracy"]),
            }
        )
    return out


def build_vs_task3(
    custom_improved_rows: List[Dict[str, object]],
    task3_baseline_vs_improved_rows: List[Dict[str, str]],
) -> List[Dict[str, object]]:
    by_family_task3 = {r["family"]: r for r in task3_baseline_vs_improved_rows}
    out = []
    for r in custom_improved_rows:
        family = r["family"]
        task3 = by_family_task3[family]
        task3_test_f1 = float(task3["improved_test_f1_macro"])
        task3_result_f1 = float(task3["improved_result_f1_macro"])
        task3_test_acc = float(task3["improved_test_accuracy"])
        task3_result_acc = float(task3["improved_result_accuracy"])

        out.append(
            {
                "custom_model": r["model"],
                "family": family,
                "task3_improved_model": task3["improved_model"],
                "task3_improved_experiment_id": task3["improved_experiment_id"],
                "task3_test_f1_macro": task3_test_f1,
                "custom_test_f1_macro": r["test_f1_macro"],
                "delta_test_f1_macro": float(r["test_f1_macro"]) - task3_test_f1,
                "task3_result_f1_macro": task3_result_f1,
                "custom_result_f1_macro": r["result_f1_macro"],
                "delta_result_f1_macro": float(r["result_f1_macro"]) - task3_result_f1,
                "task3_test_accuracy": task3_test_acc,
                "custom_test_accuracy": r["test_accuracy"],
                "delta_test_accuracy": float(r["test_accuracy"]) - task3_test_acc,
                "task3_result_accuracy": task3_result_acc,
                "custom_result_accuracy": r["result_accuracy"],
                "delta_result_accuracy": float(r["result_accuracy"]) - task3_result_acc,
            }
        )
    return out


def write_report_md(
    path: Path,
    task3_techniques: Dict[str, Dict[str, object]],
    custom_base_rows: List[Dict[str, object]],
    custom_improved_rows: List[Dict[str, object]],
    vs_task2_rows: List[Dict[str, object]],
    vs_task3_rows: List[Dict[str, object]],
    elapsed_minutes: float,
) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("# Task 4 Report\n\n")
        f.write(f"- Runtime (minutes): {elapsed_minutes:.1f}\n")
        f.write("- Implemented models: `CustomCNN`, `CustomTransformer`\n\n")

        f.write("## Techniques imported from Task 3c\n")
        f.write(
            f"- CNN source: `{task3_techniques['cnn']['source_experiment_id']}` "
            f"(aug={task3_techniques['cnn']['augmentation']}, "
            f"scheduler={task3_techniques['cnn']['use_scheduler']}, "
            f"weighted_loss={task3_techniques['cnn']['use_weighted_loss']}, "
            f"weighted_sampler={task3_techniques['cnn']['use_weighted_sampler']}, "
            f"tta={task3_techniques['cnn']['use_tta']})\n"
        )
        f.write(
            f"- Transformer source: `{task3_techniques['transformer']['source_experiment_id']}` "
            f"(aug={task3_techniques['transformer']['augmentation']}, "
            f"scheduler={task3_techniques['transformer']['use_scheduler']}, "
            f"weighted_loss={task3_techniques['transformer']['use_weighted_loss']}, "
            f"weighted_sampler={task3_techniques['transformer']['use_weighted_sampler']}, "
            f"tta={task3_techniques['transformer']['use_tta']})\n\n"
        )

        f.write("## Base custom models\n")
        for row in custom_base_rows:
            f.write(
                f"- {row['model']}: test_f1={float(row['test_f1_macro']):.4f}, "
                f"result_f1={float(row['result_f1_macro']):.4f}, "
                f"test_acc={float(row['test_accuracy']):.4f}, "
                f"result_acc={float(row['result_accuracy']):.4f}\n"
            )
        f.write("\n")

        f.write("## Improved custom models\n")
        for row in custom_improved_rows:
            f.write(
                f"- {row['model']}: test_f1={float(row['test_f1_macro']):.4f}, "
                f"result_f1={float(row['result_f1_macro']):.4f}, "
                f"test_acc={float(row['test_accuracy']):.4f}, "
                f"result_acc={float(row['result_accuracy']):.4f}\n"
            )
        f.write("\n")

        f.write("## Comparison vs Task 2\n")
        for row in vs_task2_rows:
            f.write(
                f"- {row['custom_model']} vs {row['task2_model']}: "
                f"delta_test_f1={float(row['delta_test_f1_macro']):+.4f}, "
                f"delta_result_f1={float(row['delta_result_f1_macro']):+.4f}\n"
            )
        f.write("\n")

        f.write("## Comparison vs Task 3\n")
        for row in vs_task3_rows:
            f.write(
                f"- {row['custom_model']} vs {row['task3_improved_model']} ({row['task3_improved_experiment_id']}): "
                f"delta_test_f1={float(row['delta_test_f1_macro']):+.4f}, "
                f"delta_result_f1={float(row['delta_result_f1_macro']):+.4f}\n"
            )


def main() -> None:
    args = parse_args()
    if args.fast:
        args.epochs_base = 3
        args.epochs_improved = 3

    set_seed(args.seed)
    device = get_device(args.device)

    task2_summary = load_task2_summary(args.task2_summary)
    task3_techniques = load_task3_best_techniques(
        baseline_vs_improved_path=args.task3_baseline_vs_improved,
        experiments_summary_path=args.task3_experiments_summary,
    )
    task3_baseline_vs_improved_rows = load_csv_rows(args.task3_baseline_vs_improved)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir / f"task4_run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Run dir: {run_dir}")
    print("Running Task 4 pipeline...")

    started = time.time()

    base_configs = make_base_configs(args.epochs_base)
    improved_configs = make_improved_configs(args.epochs_improved, task3_techniques)

    custom_base_rows = []
    for cfg in base_configs:
        model_dir = run_dir / "custom_base" / cfg.model_name
        row = run_one_training(cfg, args.data_dir, args.workers, device, model_dir)
        custom_base_rows.append(row)

    custom_improved_rows = []
    for cfg in improved_configs:
        model_dir = run_dir / "custom_improved" / cfg.model_name
        row = run_one_training(cfg, args.data_dir, args.workers, device, model_dir)
        custom_improved_rows.append(row)

    common_fields = [
        "run_stage",
        "model",
        "family",
        "augmentation",
        "scheduler",
        "weighted_loss",
        "weighted_sampler",
        "tta",
        "lr",
        "weight_decay",
        "batch_size",
        "epochs",
        "test_accuracy",
        "test_precision_macro",
        "test_recall_macro",
        "test_f1_macro",
        "test_roc_auc_binary",
        "result_accuracy",
        "result_precision_macro",
        "result_recall_macro",
        "result_f1_macro",
        "result_roc_auc_binary",
    ]
    write_csv(run_dir / "custom_base_summary.csv", custom_base_rows, common_fields)
    write_csv(run_dir / "custom_improved_summary.csv", custom_improved_rows, common_fields)
    save_json(run_dir / "custom_base_summary.json", {"rows": custom_base_rows})
    save_json(run_dir / "custom_improved_summary.json", {"rows": custom_improved_rows})

    vs_task2_rows = build_vs_task2(custom_base_rows, task2_summary)
    vs_task3_rows = build_vs_task3(custom_improved_rows, task3_baseline_vs_improved_rows)

    vs_task2_fields = [
        "custom_model",
        "family",
        "task2_model",
        "task2_test_f1_macro",
        "custom_test_f1_macro",
        "delta_test_f1_macro",
        "task2_result_f1_macro",
        "custom_result_f1_macro",
        "delta_result_f1_macro",
        "task2_test_accuracy",
        "custom_test_accuracy",
        "delta_test_accuracy",
        "task2_result_accuracy",
        "custom_result_accuracy",
        "delta_result_accuracy",
    ]
    vs_task3_fields = [
        "custom_model",
        "family",
        "task3_improved_model",
        "task3_improved_experiment_id",
        "task3_test_f1_macro",
        "custom_test_f1_macro",
        "delta_test_f1_macro",
        "task3_result_f1_macro",
        "custom_result_f1_macro",
        "delta_result_f1_macro",
        "task3_test_accuracy",
        "custom_test_accuracy",
        "delta_test_accuracy",
        "task3_result_accuracy",
        "custom_result_accuracy",
        "delta_result_accuracy",
    ]
    write_csv(run_dir / "task4_vs_task2.csv", vs_task2_rows, vs_task2_fields)
    write_csv(run_dir / "task4_vs_task3.csv", vs_task3_rows, vs_task3_fields)
    save_json(run_dir / "task4_vs_task2.json", {"rows": vs_task2_rows})
    save_json(run_dir / "task4_vs_task3.json", {"rows": vs_task3_rows})

    elapsed_minutes = (time.time() - started) / 60.0
    write_report_md(
        path=run_dir / "task4_report.md",
        task3_techniques=task3_techniques,
        custom_base_rows=custom_base_rows,
        custom_improved_rows=custom_improved_rows,
        vs_task2_rows=vs_task2_rows,
        vs_task3_rows=vs_task3_rows,
        elapsed_minutes=elapsed_minutes,
    )

    print("Done.")
    print(f"Artifacts: {run_dir}")


if __name__ == "__main__":
    main()
