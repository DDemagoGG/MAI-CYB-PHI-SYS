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
from torchvision import datasets, models, transforms as T


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CNN_MODELS = {"resnet18", "efficientnet_b0", "convnext_tiny"}
TRANSFORMER_MODELS = {"vit_b_16", "swin_t"}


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
class ExperimentConfig:
    experiment_id: str
    hypothesis_id: str
    hypothesis_title: str
    model_name: str
    augmentation: str
    use_scheduler: bool
    use_weighted_loss: bool
    use_weighted_sampler: bool
    use_tta: bool
    lr_head: float
    lr_finetune: float
    weight_decay: float
    batch_size: int
    head_epochs: int
    finetune_epochs: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 3: Improved baseline experiments")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--baseline-summary",
        type=Path,
        default=Path("outputs/baseline_run_20260421_080418/summary.csv"),
        help="Path to summary.csv from task 2 baseline",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--experiment-ids",
        type=str,
        default="all",
        help="Comma-separated experiment ids to run, or 'all'",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use lighter epoch counts for quick sanity runs",
    )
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
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(model_name: str, num_classes: int) -> Tuple[nn.Module, Optional[object]]:
    if model_name == "resnet18":
        weights_enum = models.ResNet18_Weights.DEFAULT
        try:
            model = models.resnet18(weights=weights_enum)
        except Exception as exc:
            print(f"[WARN] Failed pretrained for {model_name}: {exc}")
            model = models.resnet18(weights=None)
            weights_enum = None
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model, weights_enum

    if model_name == "vit_b_16":
        weights_enum = models.ViT_B_16_Weights.DEFAULT
        try:
            model = models.vit_b_16(weights=weights_enum)
        except Exception as exc:
            print(f"[WARN] Failed pretrained for {model_name}: {exc}")
            model = models.vit_b_16(weights=None)
            weights_enum = None
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model, weights_enum

    if model_name == "efficientnet_b0":
        weights_enum = models.EfficientNet_B0_Weights.DEFAULT
        try:
            model = models.efficientnet_b0(weights=weights_enum)
        except Exception as exc:
            print(f"[WARN] Failed pretrained for {model_name}: {exc}")
            model = models.efficientnet_b0(weights=None)
            weights_enum = None
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model, weights_enum

    if model_name == "convnext_tiny":
        weights_enum = models.ConvNeXt_Tiny_Weights.DEFAULT
        try:
            model = models.convnext_tiny(weights=weights_enum)
        except Exception as exc:
            print(f"[WARN] Failed pretrained for {model_name}: {exc}")
            model = models.convnext_tiny(weights=None)
            weights_enum = None
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model, weights_enum

    if model_name == "swin_t":
        weights_enum = models.Swin_T_Weights.DEFAULT
        try:
            model = models.swin_t(weights=weights_enum)
        except Exception as exc:
            print(f"[WARN] Failed pretrained for {model_name}: {exc}")
            model = models.swin_t(weights=None)
            weights_enum = None
        model.head = nn.Linear(model.head.in_features, num_classes)
        return model, weights_enum

    raise ValueError(f"Unsupported model: {model_name}")


def set_trainable_head_only(model: nn.Module, model_name: str) -> None:
    for p in model.parameters():
        p.requires_grad = False

    if model_name == "resnet18":
        for p in model.fc.parameters():
            p.requires_grad = True
        return

    if model_name == "vit_b_16":
        for p in model.heads.parameters():
            p.requires_grad = True
        return

    if model_name in {"efficientnet_b0", "convnext_tiny"}:
        for p in model.classifier.parameters():
            p.requires_grad = True
        return

    if model_name == "swin_t":
        for p in model.head.parameters():
            p.requires_grad = True
        return

    raise ValueError(f"Unsupported model: {model_name}")


def set_trainable_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = True


def resolve_resize_crop(weights_enum: Optional[object]) -> Tuple[int, int]:
    if weights_enum is None:
        return 256, 224
    preset = weights_enum.transforms()
    resize_size = preset.resize_size[0] if isinstance(preset.resize_size, (list, tuple)) else int(preset.resize_size)
    crop_size = preset.crop_size[0] if isinstance(preset.crop_size, (list, tuple)) else int(preset.crop_size)
    return resize_size, crop_size


def build_transforms(weights_enum: Optional[object], augmentation: str) -> Tuple[object, object]:
    if weights_enum is not None:
        eval_transform = weights_enum.transforms()
    else:
        eval_transform = models.ResNet18_Weights.DEFAULT.transforms()

    resize_size, crop_size = resolve_resize_crop(weights_enum)
    if augmentation == "none":
        train_transform = eval_transform
    elif augmentation == "light":
        train_transform = T.Compose(
            [
                T.Resize(resize_size),
                T.RandomResizedCrop(crop_size, scale=(0.85, 1.0)),
                T.RandomHorizontalFlip(p=0.5),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    elif augmentation == "strong":
        train_transform = T.Compose(
            [
                T.Resize(resize_size),
                T.RandomResizedCrop(crop_size, scale=(0.75, 1.0), ratio=(0.8, 1.25)),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomApply(
                    [T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)],
                    p=0.8,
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
    val_ds = datasets.ImageFolder(data_dir / "test", transform=eval_transform)
    final_ds = datasets.ImageFolder(data_dir / "result", transform=eval_transform)

    if train_ds.class_to_idx != val_ds.class_to_idx or train_ds.class_to_idx != final_ds.class_to_idx:
        raise RuntimeError("Class mapping mismatch between train/test/result")

    return train_ds, val_ds, final_ds


def class_weights_from_targets(targets: List[int], num_classes: int) -> np.ndarray:
    counts = np.bincount(np.array(targets), minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    total = counts.sum()
    weights = total / (num_classes * counts)
    return weights


def create_loaders(
    train_ds,
    val_ds,
    final_ds,
    batch_size: int,
    workers: int,
    use_weighted_sampler: bool,
):
    sampler = None
    shuffle = True
    if use_weighted_sampler:
        sample_weights_per_class = class_weights_from_targets(train_ds.targets, len(train_ds.classes))
        sample_weights = [sample_weights_per_class[t] for t in train_ds.targets]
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
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    final_loader = DataLoader(final_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    return train_loader, val_loader, final_loader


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

    # Simple TTA: horizontal flip for all images and average probabilities.
    x_flip = torch.flip(x, dims=[3])
    logits_flip = model(x_flip)
    probs_flip = torch.softmax(logits_flip, dim=1)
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


def family_of(model_name: str) -> str:
    if model_name in CNN_MODELS:
        return "cnn"
    if model_name in TRANSFORMER_MODELS:
        return "transformer"
    return "unknown"


def baseline_model_for_family(family: str) -> str:
    if family == "cnn":
        return "resnet18"
    if family == "transformer":
        return "vit_b_16"
    raise ValueError(f"Unknown family: {family}")


def load_baseline_summary(path: Path) -> Dict[str, Dict[str, float]]:
    if not path.exists():
        raise FileNotFoundError(f"Baseline summary not found: {path}")

    rows: Dict[str, Dict[str, float]] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            model = row["model"]
            rows[model] = {k: float(v) for k, v in row.items() if k != "model"}
    return rows


def write_summary_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def experiment_suite(fast: bool) -> List[ExperimentConfig]:
    head_epochs = 1 if fast else 2
    finetune_epochs = 3 if fast else 6

    return [
        ExperimentConfig(
            experiment_id="exp01_resnet18_control",
            hypothesis_id="H0",
            hypothesis_title="Контрольный запуск resnet18",
            model_name="resnet18",
            augmentation="none",
            use_scheduler=False,
            use_weighted_loss=False,
            use_weighted_sampler=False,
            use_tta=False,
            lr_head=1e-3,
            lr_finetune=1e-4,
            weight_decay=1e-4,
            batch_size=32,
            head_epochs=head_epochs,
            finetune_epochs=finetune_epochs,
        ),
        ExperimentConfig(
            experiment_id="exp02_resnet18_aug_strong",
            hypothesis_id="H1",
            hypothesis_title="Сильные аугментации улучшают обобщение",
            model_name="resnet18",
            augmentation="strong",
            use_scheduler=False,
            use_weighted_loss=False,
            use_weighted_sampler=False,
            use_tta=False,
            lr_head=1e-3,
            lr_finetune=1e-4,
            weight_decay=1e-4,
            batch_size=32,
            head_epochs=head_epochs,
            finetune_epochs=finetune_epochs,
        ),
        ExperimentConfig(
            experiment_id="exp03_resnet18_lr_scheduler",
            hypothesis_id="H2",
            hypothesis_title="Тюнинг LR/WD + scheduler улучшает качество",
            model_name="resnet18",
            augmentation="light",
            use_scheduler=True,
            use_weighted_loss=False,
            use_weighted_sampler=False,
            use_tta=False,
            lr_head=8e-4,
            lr_finetune=2e-4,
            weight_decay=5e-5,
            batch_size=32,
            head_epochs=head_epochs,
            finetune_epochs=finetune_epochs,
        ),
        ExperimentConfig(
            experiment_id="exp04_resnet18_weighted",
            hypothesis_id="H3",
            hypothesis_title="Балансировка классов улучшает macro-метрики",
            model_name="resnet18",
            augmentation="light",
            use_scheduler=False,
            use_weighted_loss=True,
            use_weighted_sampler=True,
            use_tta=False,
            lr_head=1e-3,
            lr_finetune=1e-4,
            weight_decay=1e-4,
            batch_size=32,
            head_epochs=head_epochs,
            finetune_epochs=finetune_epochs,
        ),
        ExperimentConfig(
            experiment_id="exp05_efficientnet_b0",
            hypothesis_id="H4",
            hypothesis_title="Более сильная CNN-архитектура улучшает baseline",
            model_name="efficientnet_b0",
            augmentation="light",
            use_scheduler=True,
            use_weighted_loss=False,
            use_weighted_sampler=False,
            use_tta=False,
            lr_head=1e-3,
            lr_finetune=2e-4,
            weight_decay=1e-4,
            batch_size=32,
            head_epochs=head_epochs,
            finetune_epochs=finetune_epochs,
        ),
        ExperimentConfig(
            experiment_id="exp06_vit_b16_control",
            hypothesis_id="H0",
            hypothesis_title="Контрольный запуск vit_b_16",
            model_name="vit_b_16",
            augmentation="none",
            use_scheduler=False,
            use_weighted_loss=False,
            use_weighted_sampler=False,
            use_tta=False,
            lr_head=1e-3,
            lr_finetune=1e-4,
            weight_decay=1e-4,
            batch_size=16,
            head_epochs=head_epochs,
            finetune_epochs=finetune_epochs,
        ),
        ExperimentConfig(
            experiment_id="exp07_vit_b16_scheduler",
            hypothesis_id="H5",
            hypothesis_title="Scheduler и мягкие аугментации помогают ViT",
            model_name="vit_b_16",
            augmentation="light",
            use_scheduler=True,
            use_weighted_loss=False,
            use_weighted_sampler=False,
            use_tta=False,
            lr_head=8e-4,
            lr_finetune=1.5e-4,
            weight_decay=5e-5,
            batch_size=16,
            head_epochs=head_epochs,
            finetune_epochs=finetune_epochs,
        ),
        ExperimentConfig(
            experiment_id="exp08_swin_t",
            hypothesis_id="H6",
            hypothesis_title="Swin как более сильный Transformer-бейзлайн",
            model_name="swin_t",
            augmentation="light",
            use_scheduler=True,
            use_weighted_loss=False,
            use_weighted_sampler=False,
            use_tta=False,
            lr_head=1e-3,
            lr_finetune=2e-4,
            weight_decay=1e-4,
            batch_size=16,
            head_epochs=head_epochs,
            finetune_epochs=finetune_epochs,
        ),
        ExperimentConfig(
            experiment_id="exp09_resnet18_tta",
            hypothesis_id="H7",
            hypothesis_title="TTA улучшает итоговые метрики без переобучения",
            model_name="resnet18",
            augmentation="light",
            use_scheduler=True,
            use_weighted_loss=False,
            use_weighted_sampler=False,
            use_tta=True,
            lr_head=8e-4,
            lr_finetune=2e-4,
            weight_decay=5e-5,
            batch_size=32,
            head_epochs=head_epochs,
            finetune_epochs=finetune_epochs,
        ),
        ExperimentConfig(
            experiment_id="exp10_swin_t_tta",
            hypothesis_id="H7",
            hypothesis_title="TTA улучшает итоговые метрики без переобучения",
            model_name="swin_t",
            augmentation="light",
            use_scheduler=True,
            use_weighted_loss=False,
            use_weighted_sampler=False,
            use_tta=True,
            lr_head=1e-3,
            lr_finetune=2e-4,
            weight_decay=1e-4,
            batch_size=16,
            head_epochs=head_epochs,
            finetune_epochs=finetune_epochs,
        ),
    ]


def run_experiment(config: ExperimentConfig, args: argparse.Namespace, device: torch.device, run_dir: Path) -> Dict:
    exp_dir = run_dir / "experiments" / config.experiment_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    model, weights_enum = build_model(config.model_name, num_classes=2)
    train_transform, eval_transform = build_transforms(weights_enum, config.augmentation)
    train_ds, val_ds, final_ds = create_datasets(args.data_dir, train_transform, eval_transform)
    class_names = train_ds.classes

    train_loader, val_loader, final_loader = create_loaders(
        train_ds=train_ds,
        val_ds=val_ds,
        final_ds=final_ds,
        batch_size=config.batch_size,
        workers=args.workers,
        use_weighted_sampler=config.use_weighted_sampler,
    )

    model = model.to(device)
    class_weights = None
    if config.use_weighted_loss:
        cw = class_weights_from_targets(train_ds.targets, len(train_ds.classes))
        class_weights = torch.as_tensor(cw, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    history = []
    best_state = deepcopy(model.state_dict())
    best_val_f1 = -math.inf

    set_trainable_head_only(model, config.model_name)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.lr_head,
        weight_decay=config.weight_decay,
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(config.head_epochs, 1))
        if config.use_scheduler
        else None
    )

    for epoch in range(1, config.head_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_result = evaluate(model, val_loader, criterion, device, class_names, use_tta=config.use_tta)

        if scheduler is not None:
            scheduler.step()

        history.append(
            {
                "phase": "head",
                "epoch": epoch,
                "train_loss": train_loss,
                "val": asdict(val_result),
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        print(
            f"[{config.experiment_id}] phase=head epoch={epoch}/{config.head_epochs} "
            f"train_loss={train_loss:.4f} val_f1={val_result.f1_macro:.4f}"
        )

        if val_result.f1_macro > best_val_f1:
            best_val_f1 = val_result.f1_macro
            best_state = deepcopy(model.state_dict())

    set_trainable_all(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr_finetune, weight_decay=config.weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(config.finetune_epochs, 1))
        if config.use_scheduler
        else None
    )

    for epoch in range(1, config.finetune_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_result = evaluate(model, val_loader, criterion, device, class_names, use_tta=config.use_tta)

        if scheduler is not None:
            scheduler.step()

        history.append(
            {
                "phase": "finetune",
                "epoch": epoch,
                "train_loss": train_loss,
                "val": asdict(val_result),
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        print(
            f"[{config.experiment_id}] phase=finetune epoch={epoch}/{config.finetune_epochs} "
            f"train_loss={train_loss:.4f} val_f1={val_result.f1_macro:.4f}"
        )

        if val_result.f1_macro > best_val_f1:
            best_val_f1 = val_result.f1_macro
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), exp_dir / "best.pt")

    metrics_test = evaluate(model, val_loader, criterion, device, class_names, use_tta=config.use_tta)
    metrics_result = evaluate(model, final_loader, criterion, device, class_names, use_tta=config.use_tta)

    save_json(exp_dir / "config.json", asdict(config))
    save_json(exp_dir / "history.json", {"history": history})
    save_json(exp_dir / "metrics_test.json", {"class_names": class_names, **asdict(metrics_test)})
    save_json(exp_dir / "metrics_result.json", {"class_names": class_names, **asdict(metrics_result)})
    save_confusion_csv(exp_dir / "cm_test.csv", class_names, metrics_test.confusion_matrix)
    save_confusion_csv(exp_dir / "cm_result.csv", class_names, metrics_result.confusion_matrix)

    result = {
        "experiment_id": config.experiment_id,
        "hypothesis_id": config.hypothesis_id,
        "hypothesis_title": config.hypothesis_title,
        "model": config.model_name,
        "family": family_of(config.model_name),
        "augmentation": config.augmentation,
        "scheduler": config.use_scheduler,
        "weighted_loss": config.use_weighted_loss,
        "weighted_sampler": config.use_weighted_sampler,
        "tta": config.use_tta,
        "batch_size": config.batch_size,
        "lr_head": config.lr_head,
        "lr_finetune": config.lr_finetune,
        "weight_decay": config.weight_decay,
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
    return result


def pick_best_by_family(results: List[Dict[str, object]], family: str) -> Dict[str, object]:
    rows = [r for r in results if r["family"] == family]
    if not rows:
        raise RuntimeError(f"No experiments for family={family}")
    rows.sort(key=lambda r: (float(r["result_f1_macro"]), float(r["test_f1_macro"])), reverse=True)
    return rows[0]


def hypothesis_assessment(
    results: List[Dict[str, object]],
    baseline_map: Dict[str, Dict[str, float]],
) -> List[Dict[str, object]]:
    rows = []
    for r in results:
        family = str(r["family"])
        base_model = baseline_model_for_family(family)
        base = baseline_map.get(base_model)
        if base is None:
            continue

        delta_test_f1 = float(r["test_f1_macro"]) - float(base["test_f1_macro"])
        delta_result_f1 = float(r["result_f1_macro"]) - float(base["result_f1_macro"])
        status = "confirmed" if (delta_test_f1 > 0 and delta_result_f1 >= 0) else "not_confirmed"

        rows.append(
            {
                "hypothesis_id": r["hypothesis_id"],
                "hypothesis_title": r["hypothesis_title"],
                "experiment_id": r["experiment_id"],
                "model": r["model"],
                "family": family,
                "baseline_model": base_model,
                "delta_test_f1": delta_test_f1,
                "delta_result_f1": delta_result_f1,
                "status": status,
            }
        )
    return rows


def write_hypothesis_markdown(path: Path, rows: List[Dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("# Проверка гипотез (Task 3)\n\n")
        f.write("| Hypothesis | Experiment | Model | Family | Delta test F1 | Delta result F1 | Status |\n")
        f.write("|---|---|---|---|---:|---:|---|\n")
        for r in rows:
            f.write(
                "| {hyp} | {exp} | {model} | {family} | {dt:.4f} | {dr:.4f} | {status} |\n".format(
                    hyp=r["hypothesis_id"],
                    exp=r["experiment_id"],
                    model=r["model"],
                    family=r["family"],
                    dt=float(r["delta_test_f1"]),
                    dr=float(r["delta_result_f1"]),
                    status=r["status"],
                )
            )


def write_comparison_markdown(
    path: Path,
    baseline_map: Dict[str, Dict[str, float]],
    best_cnn: Dict[str, object],
    best_transformer: Dict[str, object],
) -> None:
    rows = [
        ("cnn", "resnet18", best_cnn),
        ("transformer", "vit_b_16", best_transformer),
    ]

    with path.open("w", encoding="utf-8") as f:
        f.write("# Сравнение baseline (Task 2) vs improved (Task 3)\n\n")
        f.write("| Family | Baseline model | Improved model | test F1 Δ | result F1 Δ | test Acc Δ | result Acc Δ |\n")
        f.write("|---|---|---|---:|---:|---:|---:|\n")

        for family, base_model, improved in rows:
            base = baseline_map[base_model]
            dtf1 = float(improved["test_f1_macro"]) - float(base["test_f1_macro"])
            drf1 = float(improved["result_f1_macro"]) - float(base["result_f1_macro"])
            dtacc = float(improved["test_accuracy"]) - float(base["test_accuracy"])
            dracc = float(improved["result_accuracy"]) - float(base["result_accuracy"])
            f.write(
                f"| {family} | {base_model} | {improved['model']} ({improved['experiment_id']}) | "
                f"{dtf1:+.4f} | {drf1:+.4f} | {dtacc:+.4f} | {dracc:+.4f} |\n"
            )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir / f"improved_run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    baseline_map = load_baseline_summary(args.baseline_summary)
    suite = experiment_suite(fast=args.fast)

    if args.experiment_ids.strip().lower() != "all":
        selected = {x.strip() for x in args.experiment_ids.split(",") if x.strip()}
        suite = [c for c in suite if c.experiment_id in selected]
        if not suite:
            raise RuntimeError("No experiments selected. Check --experiment-ids")

    print(f"Device: {device}")
    print(f"Run dir: {run_dir}")
    print(f"Experiments: {len(suite)}")

    experiment_rows: List[Dict[str, object]] = []
    started = time.time()

    for idx, cfg in enumerate(suite, start=1):
        print(f"\n===== [{idx}/{len(suite)}] {cfg.experiment_id} ({cfg.model_name}) =====")
        row = run_experiment(cfg, args=args, device=device, run_dir=run_dir)
        experiment_rows.append(row)

    total_minutes = (time.time() - started) / 60.0

    results_csv_fields = [
        "experiment_id",
        "hypothesis_id",
        "hypothesis_title",
        "model",
        "family",
        "augmentation",
        "scheduler",
        "weighted_loss",
        "weighted_sampler",
        "tta",
        "batch_size",
        "lr_head",
        "lr_finetune",
        "weight_decay",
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
    write_summary_csv(run_dir / "experiments_summary.csv", experiment_rows, results_csv_fields)
    save_json(run_dir / "experiments_summary.json", {"rows": experiment_rows})

    best_cnn = pick_best_by_family(experiment_rows, "cnn")
    best_transformer = pick_best_by_family(experiment_rows, "transformer")

    improved_rows = [
        {
            "family": "cnn",
            "baseline_model": "resnet18",
            "improved_model": best_cnn["model"],
            "improved_experiment_id": best_cnn["experiment_id"],
            "baseline_test_f1_macro": baseline_map["resnet18"]["test_f1_macro"],
            "improved_test_f1_macro": best_cnn["test_f1_macro"],
            "delta_test_f1_macro": float(best_cnn["test_f1_macro"]) - baseline_map["resnet18"]["test_f1_macro"],
            "baseline_result_f1_macro": baseline_map["resnet18"]["result_f1_macro"],
            "improved_result_f1_macro": best_cnn["result_f1_macro"],
            "delta_result_f1_macro": float(best_cnn["result_f1_macro"]) - baseline_map["resnet18"]["result_f1_macro"],
            "baseline_test_accuracy": baseline_map["resnet18"]["test_accuracy"],
            "improved_test_accuracy": best_cnn["test_accuracy"],
            "delta_test_accuracy": float(best_cnn["test_accuracy"]) - baseline_map["resnet18"]["test_accuracy"],
            "baseline_result_accuracy": baseline_map["resnet18"]["result_accuracy"],
            "improved_result_accuracy": best_cnn["result_accuracy"],
            "delta_result_accuracy": float(best_cnn["result_accuracy"]) - baseline_map["resnet18"]["result_accuracy"],
        },
        {
            "family": "transformer",
            "baseline_model": "vit_b_16",
            "improved_model": best_transformer["model"],
            "improved_experiment_id": best_transformer["experiment_id"],
            "baseline_test_f1_macro": baseline_map["vit_b_16"]["test_f1_macro"],
            "improved_test_f1_macro": best_transformer["test_f1_macro"],
            "delta_test_f1_macro": float(best_transformer["test_f1_macro"]) - baseline_map["vit_b_16"]["test_f1_macro"],
            "baseline_result_f1_macro": baseline_map["vit_b_16"]["result_f1_macro"],
            "improved_result_f1_macro": best_transformer["result_f1_macro"],
            "delta_result_f1_macro": float(best_transformer["result_f1_macro"]) - baseline_map["vit_b_16"]["result_f1_macro"],
            "baseline_test_accuracy": baseline_map["vit_b_16"]["test_accuracy"],
            "improved_test_accuracy": best_transformer["test_accuracy"],
            "delta_test_accuracy": float(best_transformer["test_accuracy"]) - baseline_map["vit_b_16"]["test_accuracy"],
            "baseline_result_accuracy": baseline_map["vit_b_16"]["result_accuracy"],
            "improved_result_accuracy": best_transformer["result_accuracy"],
            "delta_result_accuracy": float(best_transformer["result_accuracy"]) - baseline_map["vit_b_16"]["result_accuracy"],
        },
    ]

    improved_fields = [
        "family",
        "baseline_model",
        "improved_model",
        "improved_experiment_id",
        "baseline_test_f1_macro",
        "improved_test_f1_macro",
        "delta_test_f1_macro",
        "baseline_result_f1_macro",
        "improved_result_f1_macro",
        "delta_result_f1_macro",
        "baseline_test_accuracy",
        "improved_test_accuracy",
        "delta_test_accuracy",
        "baseline_result_accuracy",
        "improved_result_accuracy",
        "delta_result_accuracy",
    ]
    write_summary_csv(run_dir / "baseline_vs_improved.csv", improved_rows, improved_fields)
    save_json(run_dir / "baseline_vs_improved.json", {"rows": improved_rows})

    hypothesis_rows = hypothesis_assessment(experiment_rows, baseline_map)
    hypothesis_fields = [
        "hypothesis_id",
        "hypothesis_title",
        "experiment_id",
        "model",
        "family",
        "baseline_model",
        "delta_test_f1",
        "delta_result_f1",
        "status",
    ]
    write_summary_csv(run_dir / "hypotheses_check.csv", hypothesis_rows, hypothesis_fields)
    save_json(run_dir / "hypotheses_check.json", {"rows": hypothesis_rows})

    write_hypothesis_markdown(run_dir / "hypotheses_check.md", hypothesis_rows)
    write_comparison_markdown(
        run_dir / "comparison_baseline_vs_improved.md",
        baseline_map=baseline_map,
        best_cnn=best_cnn,
        best_transformer=best_transformer,
    )

    report_md = run_dir / "task3_report.md"
    with report_md.open("w", encoding="utf-8") as f:
        f.write("# Task 3 Report\n\n")
        f.write(f"- Runtime (minutes): {total_minutes:.1f}\n")
        f.write(f"- Best CNN: {best_cnn['model']} ({best_cnn['experiment_id']})\n")
        f.write(f"- Best Transformer: {best_transformer['model']} ({best_transformer['experiment_id']})\n\n")
        f.write("## Files\n")
        f.write("- `experiments_summary.csv`\n")
        f.write("- `hypotheses_check.csv`\n")
        f.write("- `baseline_vs_improved.csv`\n")
        f.write("- `comparison_baseline_vs_improved.md`\n")

    print("\nDone.")
    print(f"Best CNN: {best_cnn['model']} ({best_cnn['experiment_id']})")
    print(f"Best Transformer: {best_transformer['model']} ({best_transformer['experiment_id']})")
    print(f"Artifacts: {run_dir}")


if __name__ == "__main__":
    main()
