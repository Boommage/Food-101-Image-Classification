"""Food-101: combined, reproducible scratch CNN / pretrained ResNet-18 training.

Sources: Cong Le's training loop and compact CNN; DJ Brown's split and
preprocessing notebook. The official Food-101 test split is never loaded here.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import random
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

NUM_CLASSES = 101
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class SmallCNN(nn.Module):
    """Cong's compact CNN. Three Conv-BN-ReLU-Pool blocks, global pooling."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        blocks = []
        in_channels = 3
        for out_channels in (32, 64, 128):
            blocks.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
            in_channels = out_channels
        self.net = nn.Sequential(
            *blocks,
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class DJDraftCNN(nn.Module):
    """DJ's initial one-block forward-pass prototype; NOT primary baseline."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(8 * 112 * 112, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    if name == "cnn":
        return SmallCNN()
    if name == "dj_draft_cnn":
        return DJDraftCNN()
    if name == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, NUM_CLASSES)
    elif name == "mobilenet_v3_small":
        net = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        )
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, NUM_CLASSES)
    elif name == "efficientnet_b0":
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, NUM_CLASSES)
    else:
        raise ValueError(f"Unsupported model: {name}")
    return net


def make_transforms():
    """Match DJ's saved transforms: random crop only for training."""
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, val_tf


def get_split(labels: np.ndarray, seed: int, split_file: str | None = None):
    """Reuse DJ's split file, if provided; otherwise recreate it deterministically."""
    labels = np.asarray(labels, dtype=np.int64)
    if split_file:
        saved = np.load(split_file)
        tr = saved["train_indices"]
        va = saved["val_indices"]
    else:
        tr, va = train_test_split(
            np.arange(len(labels)), test_size=0.2, random_state=seed, stratify=labels
        )
    tr = np.asarray(tr, dtype=np.int64)
    va = np.asarray(va, dtype=np.int64)
    assert len(labels) == 75750, "Expected the OFFICIAL Food-101 training partition."
    assert len(tr) == 60600 and len(va) == 15150, "Unexpected full split sizes."
    assert len(set(tr)) == len(tr) and len(set(va)) == len(va)
    assert not set(tr).intersection(set(va)), "Training-validation leakage!"
    assert len(set(tr).union(set(va))) == len(labels), "Some rows absent from split."
    counts_tr = np.bincount(labels[tr], minlength=NUM_CLASSES)
    counts_va = np.bincount(labels[va], minlength=NUM_CLASSES)
    assert np.all(counts_tr == 600) and np.all(counts_va == 150), "Split is not class-balanced."
    return tr, va


def balanced_pilot_indices(indices: np.ndarray, labels: np.ndarray, n_each: int, seed: int):
    if n_each <= 0:
        return np.asarray(indices)
    rng = np.random.default_rng(seed)
    chosen = []
    for class_id in range(NUM_CLASSES):
        pool = np.asarray(indices)[labels[np.asarray(indices)] == class_id]
        if len(pool) < n_each:
            raise ValueError(f"Class {class_id} has only {len(pool)} examples (< {n_each}).")
        chosen.extend(rng.choice(pool, size=n_each, replace=False).tolist())
    return np.asarray(chosen, dtype=np.int64)


def evaluate(model, loader, device, criterion):
    model.eval()
    truths, predictions = [], []
    total_loss = 0.0
    seen = 0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            scores = model(images)
            loss = criterion(scores, labels)
            total_loss += loss.item() * len(labels)
            seen += len(labels)
            truths.extend(labels.cpu().tolist())
            predictions.extend(scores.argmax(1).cpu().tolist())
    if not seen:
        raise RuntimeError("Empty validation loader")
    return {
        "loss": total_loss / seen,
        "top1_accuracy": float(accuracy_score(truths, predictions)),
        "macro_f1": float(f1_score(
            truths, predictions, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0
        )),
        "num_examples": seen,
    }


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("./data"), help="Food101 root containing food-101/")
    parser.add_argument("--output", type=Path, default=Path("./runs"))
    parser.add_argument("--split-file", type=Path, default=None, help="Use DJ's food101_split.npz for exact split")
    parser.add_argument("--model", default="cnn", choices=[
        "cnn", "resnet18", "mobilenet_v3_small", "efficientnet_b0", "dj_draft_cnn"
    ])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-download", action="store_true", help="Require dataset to already exist")
    parser.add_argument("--max-train-per-class", type=int, default=0, help="101-balanced training pilot")
    parser.add_argument("--max-val-per-class", type=int, default=0, help="101-balanced validation pilot")
    parser.add_argument("--profile-only", action="store_true", help="No Food101 needed; output-size and parameter checks only")
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if not 0 <= args.label_smoothing < 1:
        parser.error("--label-smoothing must be in [0, 1)")
    if args.max_train_per_class < 0 or args.max_val_per_class < 0:
        parser.error("pilot subset sizes must not be negative")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pretrained = args.model in {"resnet18", "mobilenet_v3_small", "efficientnet_b0"} and not args.no_pretrained
    if args.profile_only and pretrained:
        pretrained = False  # Network/weights not needed for a structural check.
    model = build_model(args.model, pretrained=pretrained).to(device)
    params = sum(p.numel() for p in model.parameters())
    if args.profile_only:
        model.eval()
        with torch.inference_mode():
            output_shape = list(model(torch.zeros(1, 3, 224, 224, device=device)).shape)
        result = {"check": "synthetic-input forward pass, NOT Food-101 accuracy",
                  "model": args.model, "device": str(device), "num_parameters": params,
                  "input_shape": [1, 3, 224, 224], "output_shape": output_shape}
        print("PROFILE_RESULT " + json.dumps(result), flush=True)
        return result

    train_tf, val_tf = make_transforms()
    print("Loading official Food-101 train partition ...", flush=True)
    train_source = datasets.Food101(str(args.data), split="train", download=not args.no_download, transform=train_tf)
    val_source = datasets.Food101(str(args.data), split="train", download=False, transform=val_tf)
    labels = np.asarray(train_source._labels, dtype=np.int64)
    full_train, full_val = get_split(labels, seed=args.seed,
                                     split_file=str(args.split_file) if args.split_file else None)
    tr = balanced_pilot_indices(full_train, labels, args.max_train_per_class, args.seed)
    va = balanced_pilot_indices(full_val, labels, args.max_val_per_class, args.seed + 1)
    pilot = bool(args.max_train_per_class or args.max_val_per_class)
    print(f"Verified official TRAIN split: 60,600 train / 15,150 val; overlap 0. ",
          f"This run: {len(tr)} train / {len(va)} val; pilot={pilot}", flush=True)
    train_loader = DataLoader(Subset(train_source, tr.tolist()), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(Subset(val_source, va.tolist()), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
    lr = args.lr if args.lr is not None else (1e-3 if args.model in ("cnn", "dj_draft_cnn") else 1e-4)
    optimizer = (torch.optim.AdamW(model.parameters(), lr=lr) if args.optimizer == "adamw" else
                 torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9))
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_name = (args.run_name or args.model).replace("/", "_").replace("\\", "_")
    run = args.output / f"{safe_name}_{stamp}_{uuid.uuid4().hex[:6]}"
    run.mkdir(parents=True, exist_ok=False)
    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "resolved_lr": lr, "device": str(device), "pretrained_weights_loaded": pretrained,
        "train_samples": len(tr), "validation_samples": len(va), "pilot_subset": pilot,
        "num_parameters": params, "source_split": "official Food101 train (stratified 80/20)",
        "test_partition_used": False, "train_augmentation": "RandomResizedCrop(224)",
        "val_preprocessing": "Resize(256),CenterCrop(224)",
        "normalization": {"mean": MEAN, "std": STD},
        "python_torch": torch.__version__,
    }
    (run / "config.json").write_text(json.dumps(config, indent=2))
    np.savez(run / "split_indices.npz", train_indices=full_train, val_indices=full_val,
             used_train_indices=tr, used_val_indices=va)
    best_f1 = -1.0
    best_result = None
    print(f"Device={device}, params={params:,}, out={run}", flush=True)
    with (run / "metrics.csv").open("w", newline="") as f:
        names = ["epoch", "train_loss", "val_loss", "val_top1_accuracy", "val_macro_f1", "seconds"]
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            model.train()
            total_loss, seen = 0.0, 0
            for images, target in train_loader:
                images, target = images.to(device), target.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(images), target)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(target)
                seen += len(target)
            val = evaluate(model, val_loader, device, criterion)
            row = {"epoch": epoch, "train_loss": total_loss / seen,
                   "val_loss": val["loss"], "val_top1_accuracy": val["top1_accuracy"],
                   "val_macro_f1": val["macro_f1"],
                   "seconds": round(time.perf_counter() - start, 2)}
            writer.writerow(row)
            f.flush()
            print("EPOCH_RESULT " + json.dumps(row), flush=True)
            if val["macro_f1"] > best_f1:
                best_f1 = val["macro_f1"]
                best_result = {**row, "model": args.model, "seed": args.seed,
                               "train_samples": len(tr), "validation_samples": len(va),
                               "split": "stratified validation from official train", "pilot_subset": pilot,
                               "pretrained_weights_loaded": pretrained}
                torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                            "metrics": row, "config": config}, run / "best.pt")
                (run / "best_result.json").write_text(json.dumps(best_result, indent=2))
    print("REPORT_RESULT " + json.dumps(best_result), flush=True)
    print("OUTPUT_DIRECTORY " + str(run), flush=True)
    return best_result


if __name__ == "__main__":
    main()
