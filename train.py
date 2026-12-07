"""Train the Compact CNN, ResNet-18, or EfficientNet-B0 on Food-101.

All models use the shared data split and preprocessing. The official test
partition is reserved for final evaluation.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import csv
from datetime import datetime, timezone
import json
import math
import random
import time
import uuid
from pathlib import Path
from pickle import UnpicklingError

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

NUM_CLASSES = 101
PRETRAINED_MODELS = ("resnet18", "efficientnet_b0")
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class SmallCNN(nn.Module):
    """Compact CNN with three Conv-BN-ReLU-Pool blocks and global pooling."""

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


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    if name == "cnn":
        return SmallCNN()
    if name == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, NUM_CLASSES)
        return net
    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.efficientnet_b0(weights=weights)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, NUM_CLASSES)
        return net
    raise ValueError(f"Unsupported model: {name}")


def make_transforms():
    """Use random crops for training and fixed center crops for validation."""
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


def get_split(labels: np.ndarray, seed: int, split_file: str | None = None, *, indices=None):
    """Load a saved split or recreate the stratified split from the seed."""
    labels = np.asarray(labels, dtype=np.int64)
    if indices is not None:
        tr, va = indices
    elif split_file:
        with np.load(split_file) as saved:
            tr, va = saved["train_indices"], saved["val_indices"]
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


def progress_batches(loader, update, phase, offset=0):
    update(offset, phase)
    for batch_number, batch in enumerate(loader, start=1):
        yield batch
        update(offset + batch_number, phase)


@contextmanager
def epoch_progress(args, epoch, total):
    label = f"{args.model} | epoch {epoch}/{args.epochs}"
    if args.batch_progress_events:
        last_update = 0.0
        last_phase = None

        def update(completed, phase):
            nonlocal last_update, last_phase
            now = time.perf_counter()
            if phase != last_phase or completed in (1, total) or now - last_update >= 0.25:
                event = {"label": label, "phase": phase, "completed": completed, "total": total}
                print("BATCH_PROGRESS " + json.dumps(event), flush=True)
                last_update, last_phase = now, phase

        yield update
    elif args.print_batches:
        from tqdm import tqdm

        with tqdm(total=total, desc=label, unit="batch") as bar:
            def update(completed, phase):
                bar.set_postfix_str(phase, refresh=False)
                bar.update(completed - bar.n)

            yield update
    else:
        yield None


def evaluate(model, batches, device, criterion, *, include_predictions=False):
    model.eval()
    truths, predictions = [], []
    top5_predictions = []
    top5_correct = 0
    total_loss = 0.0
    seen = 0
    with torch.inference_mode():
        for images, labels in batches:
            images, labels = images.to(device), labels.to(device)
            scores = model(images)
            loss = criterion(scores, labels)
            total_loss += loss.item() * len(labels)
            seen += len(labels)
            truths.extend(labels.cpu().tolist())
            # Stable sorting retains argmax's first-class tie break.
            ranked = scores.argsort(dim=1, descending=True, stable=True)[:, :5]
            predictions.extend(ranked[:, 0].cpu().tolist())
            top5_correct += ranked.eq(labels[:, None]).any(dim=1).sum().item()
            if include_predictions:
                top5_predictions.extend(ranked.cpu().tolist())
    if not seen:
        raise RuntimeError("Empty evaluation loader")
    result = {
        "loss": total_loss / seen,
        "top1_accuracy": float(accuracy_score(truths, predictions)),
        "top5_accuracy": top5_correct / seen,
        "macro_f1": float(f1_score(
            truths, predictions, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0
        )),
        "num_examples": seen,
    }
    if include_predictions:
        result.update(targets=truths, predictions=predictions, top5_predictions=top5_predictions)
    return result


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def capture_rng(device):
    algorithm, keys, position, has_gauss, cached_gauss = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached_gauss),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached_gauss = state["numpy"]
    np.random.set_state((algorithm, np.array(keys, dtype=np.uint32), position, has_gauss, cached_gauss))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("./data"), help="Food101 root containing food-101/")
    parser.add_argument("--output", type=Path, default=Path("./runs"))
    parser.add_argument("--no-save", action="store_true", help="Print results without writing run files")
    parser.add_argument("--split-file", type=Path, default=None, help="Reuse a saved training/validation split")
    parser.add_argument("--resume", type=Path, help="Resume from a last.pt checkpoint using its training settings")
    parser.add_argument("--model", default="cnn", choices=("cnn", *PRETRAINED_MODELS))
    parser.add_argument("--epochs", type=int, default=1, help="Total epoch target, including completed epochs")
    parser.add_argument("--batch-size", type=int, default=32)
    progress = parser.add_mutually_exclusive_group()
    progress.add_argument("--print-batches", action="store_true", help="Show a batch progress bar for each epoch")
    progress.add_argument("--batch-progress-events", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--lr", type=float, default=None, help="Learning rate override for fresh or resumed training")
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
    checkpoint = None
    if args.resume:
        if args.split_file or args.profile_only:
            parser.error("--resume restores the saved split and cannot be combined with --split-file or --profile-only")
        try:
            checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, UnpicklingError, EOFError) as error:
            parser.error(f"Could not load a resumable last.pt checkpoint from {args.resume}: {error}")
        if not isinstance(checkpoint, dict) or checkpoint.get("resume_version") != 1:
            parser.error("--resume requires last.pt with optimizer state. Older best.pt files contain model weights only.")
        if args.epochs <= checkpoint["epoch"]:
            parser.error(f"--epochs must exceed the {checkpoint['epoch']} epochs already completed")
        saved_config = checkpoint["config"]
        fixed_settings = {name: saved_config[name] for name in (
            "model", "seed", "workers", "batch_size", "max_train_per_class",
            "max_val_per_class", "optimizer", "label_smoothing", "no_pretrained",
        )}
        parser.set_defaults(lr=saved_config["resolved_lr"], **fixed_settings)
        args = parser.parse_args(argv)
        for name, value in fixed_settings.items():
            if getattr(args, name) != value:
                parser.error(f"--resume requires the saved {name.replace('_', '-')} setting ({value})")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr < 0):
        parser.error("--lr must be finite and nonnegative")
    if not 0 <= args.label_smoothing < 1:
        parser.error("--label-smoothing must be in [0, 1)")
    if args.max_train_per_class < 0 or args.max_val_per_class < 0:
        parser.error("pilot subset sizes must not be negative")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pretrained = args.model in PRETRAINED_MODELS and not args.no_pretrained
    if args.profile_only and pretrained:
        pretrained = False  # Network/weights not needed for a structural check.
    if not args.profile_only:
        weights = "pretrained weights" if pretrained else "random weights"
        if checkpoint is not None:
            weights = f"epoch {checkpoint['epoch']} checkpoint"
        print(f"Preparing {args.model} on {device} with {weights} ...", flush=True)
    model = build_model(args.model, pretrained=pretrained and checkpoint is None).to(device)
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
    if checkpoint is None:
        full_train, full_val = get_split(labels, seed=args.seed,
                                         split_file=str(args.split_file) if args.split_file else None)
        tr = balanced_pilot_indices(full_train, labels, args.max_train_per_class, args.seed)
        va = balanced_pilot_indices(full_val, labels, args.max_val_per_class, args.seed + 1)
    else:
        full_train, full_val = get_split(labels, seed=args.seed, indices=checkpoint["full_split"])
        tr, va = (indices.numpy() for indices in checkpoint["used_split"])
    pilot = bool(args.max_train_per_class or args.max_val_per_class)
    print(f"Verified official TRAIN split: 60,600 train / 15,150 val; overlap 0. ",
          f"This run: {len(tr)} train / {len(va)} val; pilot={pilot}", flush=True)
    train_loader = DataLoader(Subset(train_source, tr.tolist()), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(Subset(val_source, va.tolist()), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
    lr = args.lr if args.lr is not None else (1e-3 if args.model == "cnn" else 1e-4)
    optimizer = (torch.optim.AdamW(model.parameters(), lr=lr) if args.optimizer == "adamw" else
                 torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9))
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "resolved_lr": lr, "device": str(device), "pretrained_weights_loaded": pretrained,
        "train_samples": len(tr), "validation_samples": len(va), "pilot_subset": pilot,
        "num_parameters": params, "source_split": "official Food101 train (stratified 80/20)",
        "test_partition_used": False, "train_augmentation": "RandomResizedCrop(224)",
        "val_preprocessing": "Resize(256),CenterCrop(224)",
        "normalization": {"mean": MEAN, "std": STD},
        "python_torch": str(torch.__version__),
    }
    first_epoch = 1
    history = []
    best_result = best_weights = best_config = None
    training_seconds = validation_seconds = 0.0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if lr != checkpoint["config"]["resolved_lr"]:
            for group in optimizer.param_groups:
                group["lr"] = lr
        restore_rng(checkpoint["rng"], device)
        first_epoch = checkpoint["epoch"] + 1
        history = checkpoint["history"]
        best_result = checkpoint["best_result"]
        best_config = checkpoint.get("best_config", checkpoint["config"])
        best_weights = checkpoint["best_weights"]
        if best_weights is None:
            best_weights = checkpoint["state_dict"]
        training_seconds, validation_seconds = checkpoint["elapsed"]
        del checkpoint

    print("RUN_CONFIG " + json.dumps(config), flush=True)
    if history:
        print("RUN_HISTORY " + json.dumps(history), flush=True)
    run = None
    if not args.no_save:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_name = (args.run_name or args.model).replace("/", "_").replace("\\", "_")
        run = args.output / f"{safe_name}_{stamp}_{uuid.uuid4().hex[:6]}"
        run.mkdir(parents=True, exist_ok=False)
        (run / "config.json").write_text(json.dumps(config, indent=2))
        np.savez(run / "split_indices.npz", train_indices=full_train, val_indices=full_val,
                 used_train_indices=tr, used_val_indices=va)
        print(f"Device={device}, params={params:,}, out={run}", flush=True)
        print("RUN_DIRECTORY " + str(run), flush=True)
    best_f1 = best_result["val_macro_f1"] if best_result else -1.0
    with ExitStack() as files:
        if run is not None:
            metrics_file = files.enter_context((run / "metrics.csv").open("w", newline=""))
            names = ["epoch", "train_loss", "val_loss", "train_top1_accuracy", "val_top1_accuracy",
                     "val_top5_accuracy", "val_macro_f1", "seconds"]
            writer = csv.DictWriter(metrics_file, fieldnames=names)
            writer.writeheader()
            writer.writerows(history)
            metrics_file.flush()
        for epoch in range(first_epoch, args.epochs + 1):
            start = time.perf_counter()
            train_total = len(train_loader)
            with epoch_progress(args, epoch, train_total + len(val_loader)) as update:
                train_batches, val_batches = train_loader, val_loader
                if update is not None:
                    train_batches = progress_batches(train_loader, update, "training")
                    val_batches = progress_batches(val_loader, update, "validation", offset=train_total)
                model.train()
                total_loss, seen = 0.0, 0
                correct = torch.zeros((), dtype=torch.long, device=device)
                for images, target in train_batches:
                    images, target = images.to(device), target.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    scores = model(images)
                    loss = criterion(scores, target)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item() * len(target)
                    correct += scores.detach().argmax(dim=1).eq(target).sum()
                    seen += len(target)
                train_top1 = correct.item() / seen
                validation_start = time.perf_counter()
                val = evaluate(model, val_batches, device, criterion)
                end = time.perf_counter()
            training_seconds += validation_start - start
            validation_seconds += end - validation_start
            row = {"epoch": epoch, "train_loss": total_loss / seen,
                   "train_top1_accuracy": train_top1,
                   "val_loss": val["loss"], "val_top1_accuracy": val["top1_accuracy"],
                   "val_top5_accuracy": val["top5_accuracy"],
                   "val_macro_f1": val["macro_f1"],
                   "seconds": round(end - start, 2)}
            history.append(row)
            improved = val["macro_f1"] > best_f1
            if improved:
                best_f1 = val["macro_f1"]
                best_result = {**row, "model": args.model, "seed": args.seed,
                               "train_samples": len(tr), "validation_samples": len(va),
                               "split": "stratified validation from official train", "pilot_subset": pilot,
                               "pretrained_weights_loaded": pretrained}
                if run is not None:
                    best_config = config
                    best_weights = {name: tensor.detach().to("cpu", copy=True)
                                    for name, tensor in model.state_dict().items()}
            if run is not None:
                save_checkpoint(run / "last.pt", {
                    "resume_version": 1, "epoch": epoch, "config": config,
                    "state_dict": best_weights if improved else model.state_dict(),
                    "optimizer": optimizer.state_dict(), "rng": capture_rng(device),
                    "full_split": (torch.from_numpy(full_train), torch.from_numpy(full_val)),
                    "used_split": (torch.from_numpy(tr), torch.from_numpy(va)),
                    "history": history, "elapsed": (training_seconds, validation_seconds),
                    "best_result": best_result, "best_weights": None if improved else best_weights,
                    "best_config": best_config,
                })
                if improved or epoch == first_epoch:
                    best_epoch = best_result["epoch"]
                    save_checkpoint(run / "best.pt", {
                        "state_dict": best_weights, "epoch": best_epoch,
                        "metrics": history[best_epoch - 1], "config": best_config,
                    })
                    (run / "best_result.json").write_text(json.dumps(best_result, indent=2))
                writer.writerow(row)
                metrics_file.flush()
            print("EPOCH_RESULT " + json.dumps(row), flush=True)
    print("REPORT_RESULT " + json.dumps(best_result), flush=True)
    timing = {"model": args.model, "training_seconds": round(training_seconds, 2),
              "validation_seconds": round(validation_seconds, 2)}
    print("RUN_TIMING " + json.dumps(timing), flush=True)
    if run is not None:
        print("OUTPUT_DIRECTORY " + str(run), flush=True)
    return best_result


if __name__ == "__main__":
    main()
