import argparse
import csv
import json
import math
import os
import random
from copy import deepcopy
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CNN/Transformer baselines from torchvision and evaluate quality metrics"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--head-epochs", type=int, default=2)
    parser.add_argument("--finetune-epochs", type=int, default=6)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--models",
        nargs="+",
        default=["resnet18", "vit_b_16"],
        choices=["resnet18", "vit_b_16"],
        help="List of torchvision models to run",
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


def build_model(model_name: str, num_classes: int) -> Tuple[nn.Module, object]:
    if model_name == "resnet18":
        weights_enum = models.ResNet18_Weights.DEFAULT
        try:
            model = models.resnet18(weights=weights_enum)
        except Exception as exc:
            print(f"[WARN] Failed to load pretrained weights for {model_name}: {exc}")
            model = models.resnet18(weights=None)
            weights_enum = None
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model, weights_enum

    if model_name == "vit_b_16":
        weights_enum = models.ViT_B_16_Weights.DEFAULT
        try:
            model = models.vit_b_16(weights=weights_enum)
        except Exception as exc:
            print(f"[WARN] Failed to load pretrained weights for {model_name}: {exc}")
            model = models.vit_b_16(weights=None)
            weights_enum = None
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)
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

    raise ValueError(f"Unsupported model: {model_name}")


def set_trainable_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = True


def create_datasets(data_dir: Path, weights_enum: object):
    train_dir = data_dir / "train"
    val_dir = data_dir / "test"
    final_dir = data_dir / "result"

    if weights_enum is not None:
        transform = weights_enum.transforms()
    else:
        transform = models.ResNet18_Weights.DEFAULT.transforms()

    train_ds = datasets.ImageFolder(train_dir, transform=transform)
    val_ds = datasets.ImageFolder(val_dir, transform=transform)
    final_ds = datasets.ImageFolder(final_dir, transform=transform)

    if train_ds.class_to_idx != val_ds.class_to_idx or train_ds.class_to_idx != final_ds.class_to_idx:
        raise RuntimeError("Class mapping mismatch between train/test/result")

    return train_ds, val_ds, final_ds


def create_loaders(train_ds, val_ds, final_ds, batch_size: int, workers: int):
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    final_loader = DataLoader(
        final_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    return train_loader, val_loader, final_loader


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


def binary_roc_auc(y_true: np.ndarray, y_score_pos: np.ndarray) -> float:
    # AUC via rank method (Mann-Whitney U). Expects labels 0/1.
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
    auc = u / (n_pos * n_neg)
    return float(auc)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: List[str],
) -> EvalResult:
    model.eval()
    total_loss = 0.0
    total_count = 0

    true_list = []
    pred_list = []
    score_pos_list = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x)
            loss = criterion(logits, y)

            probs = torch.softmax(logits, dim=1)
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

    f1_macro = float(np.mean(list(f1_per_class.values())))
    avg_loss = total_loss / max(total_count, 1)

    return EvalResult(
        loss=float(avg_loss),
        accuracy=accuracy,
        precision_macro=precision_macro,
        recall_macro=recall_macro,
        f1_macro=f1_macro,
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


def run_model(
    model_name: str,
    args: argparse.Namespace,
    device: torch.device,
    run_dir: Path,
) -> Dict:
    model, weights_enum = build_model(model_name, num_classes=2)
    train_ds, val_ds, final_ds = create_datasets(args.data_dir, weights_enum)
    class_names = train_ds.classes

    train_loader, val_loader, final_loader = create_loaders(
        train_ds, val_ds, final_ds, args.batch_size, args.workers
    )

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    model_dir = run_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_state = deepcopy(model.state_dict())
    best_val_f1 = -math.inf

    # Phase 1: train only classification head
    set_trainable_head_only(model, model_name)
    head_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        head_params,
        lr=args.lr_head,
        weight_decay=args.weight_decay,
    )

    for epoch in range(1, args.head_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_result = evaluate(model, val_loader, criterion, device, class_names)

        history.append(
            {
                "phase": "head",
                "epoch": epoch,
                "train_loss": train_loss,
                "val": asdict(val_result),
            }
        )
        print(
            f"[{model_name}] phase=head epoch={epoch}/{args.head_epochs} "
            f"train_loss={train_loss:.4f} val_f1_macro={val_result.f1_macro:.4f}"
        )

        if val_result.f1_macro > best_val_f1:
            best_val_f1 = val_result.f1_macro
            best_state = deepcopy(model.state_dict())

    # Phase 2: fine-tune all layers
    set_trainable_all(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr_finetune,
        weight_decay=args.weight_decay,
    )

    for epoch in range(1, args.finetune_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_result = evaluate(model, val_loader, criterion, device, class_names)

        history.append(
            {
                "phase": "finetune",
                "epoch": epoch,
                "train_loss": train_loss,
                "val": asdict(val_result),
            }
        )
        print(
            f"[{model_name}] phase=finetune epoch={epoch}/{args.finetune_epochs} "
            f"train_loss={train_loss:.4f} val_f1_macro={val_result.f1_macro:.4f}"
        )

        if val_result.f1_macro > best_val_f1:
            best_val_f1 = val_result.f1_macro
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), model_dir / "best.pt")

    best_val_result = evaluate(model, val_loader, criterion, device, class_names)
    final_result = evaluate(model, final_loader, criterion, device, class_names)

    save_json(model_dir / "history.json", {"history": history})
    save_json(
        model_dir / "metrics_test.json",
        {
            "dataset": "test",
            "model": model_name,
            "class_names": class_names,
            **asdict(best_val_result),
        },
    )
    save_json(
        model_dir / "metrics_result.json",
        {
            "dataset": "result",
            "model": model_name,
            "class_names": class_names,
            **asdict(final_result),
        },
    )
    save_confusion_csv(model_dir / "cm_test.csv", class_names, best_val_result.confusion_matrix)
    save_confusion_csv(model_dir / "cm_result.csv", class_names, final_result.confusion_matrix)

    return {
        "model": model_name,
        "best_val_f1_macro": best_val_f1,
        "test": asdict(best_val_result),
        "result": asdict(final_result),
    }


def save_summary(run_dir: Path, summary_rows: List[Dict]) -> None:
    csv_path = run_dir / "summary.csv"
    fields = [
        "model",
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

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir / f"baseline_run_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Run dir: {run_dir}")

    all_results = []
    for model_name in args.models:
        print(f"\n===== Running model: {model_name} =====")
        result = run_model(model_name, args, device, run_dir)
        all_results.append(result)

    summary_rows = []
    for r in all_results:
        summary_rows.append(
            {
                "model": r["model"],
                "test_accuracy": r["test"]["accuracy"],
                "test_precision_macro": r["test"]["precision_macro"],
                "test_recall_macro": r["test"]["recall_macro"],
                "test_f1_macro": r["test"]["f1_macro"],
                "test_roc_auc_binary": r["test"]["roc_auc_binary"],
                "result_accuracy": r["result"]["accuracy"],
                "result_precision_macro": r["result"]["precision_macro"],
                "result_recall_macro": r["result"]["recall_macro"],
                "result_f1_macro": r["result"]["f1_macro"],
                "result_roc_auc_binary": r["result"]["roc_auc_binary"],
            }
        )

    save_summary(run_dir, summary_rows)
    save_json(run_dir / "summary.json", {"results": all_results})

    print("\nDone. Summary:")
    for row in summary_rows:
        print(
            f"{row['model']}: "
            f"test_f1={row['test_f1_macro']:.4f}, result_f1={row['result_f1_macro']:.4f}, "
            f"test_acc={row['test_accuracy']:.4f}, result_acc={row['result_accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
