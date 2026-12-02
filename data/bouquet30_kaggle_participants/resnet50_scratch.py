"""Train a randomly initialized ResNet-50 on the Bouquet Classifier dataset."""

import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import resnet50


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


class Flowers(Dataset):
    def __init__(self, folder, rows, size, training=False):
        self.path = folder
        self.rows = rows
        self.size = size
        self.augment = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(12, translate=(0.07, 0.07), scale=(0.87, 1.12),
                                    interpolation=transforms.InterpolationMode.BILINEAR,
                                    fill=(124, 116, 104)),
            transforms.ColorJitter(brightness=0.19, contrast=0.17, saturation=0.21, hue=0.015),
        ]) if training else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.path / (row["Id"] + ".jpg")) as raw:
            image = ImageOps.pad(ImageOps.exif_transpose(raw).convert("RGB"),
                                 (self.size, self.size), method=Image.Resampling.BILINEAR,
                                 color=(124, 116, 104))
        if self.augment is not None:
            image = self.augment(image)
        return torch.from_numpy(np.array(image)).permute(2, 0, 1), int(row.get("Target", 0))


def build_model(classes, device, layout, zero_init_residual=False):
    return resnet50(weights=None, num_classes=classes, zero_init_residual=zero_init_residual).to(
        device=device, memory_format=layout
    )


def prepare_image(data, device, layout):
    return data.to(device=device, dtype=torch.float32, memory_format=layout, non_blocking=True).div_(127.5).sub_(1)


@torch.inference_mode()
def predictions(model, loader, device, layout):
    model.eval()
    return np.concatenate([
        model(prepare_image(images, device, layout)).argmax(dim=1).cpu().numpy()
        for images, _ in loader
    ])


def score(truth, guess):
    correct = truth == guess
    counts = np.bincount(truth)
    present = counts > 0
    right = np.bincount(truth, weights=correct)
    return {
        "balanced_accuracy": float(np.mean(right[present] / counts[present])),
        "accuracy": float(correct.mean()),
        "images": len(truth),
        "classes": int(present.sum()),
        "classes_without_recall": int((right[present] == 0).sum()),
    }


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_checkpoint(path, content):
    temporary = path.with_suffix(".tmp")
    torch.save(content, temporary)
    temporary.replace(path)


def data_fingerprint(*paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(p.read_bytes())
    return h.hexdigest()


def source_weights(rows, attributes_path, auxiliary_weight):
    result = np.ones(len(rows), dtype=np.float64)
    if auxiliary_weight != 1:
        attributes = {row["Id"]: row["dataset_tag"] for row in read_csv(attributes_path)}
        auxiliary = np.array([attributes[row["Id"]] == "aux_reference" for row in rows])
        result[auxiliary] = auxiliary_weight
    return result


def train(args, model, device, layout, classes):
    benchmark = args.validation_data or args.data
    val_rows = [row for row in read_csv(benchmark / "train.csv") if int(row["fold"]) == args.fold]
    val_ids = {row["Id"] for row in val_rows}
    fit_rows = [row for row in read_csv(args.data / "train.csv")
                if int(row["fold"]) != args.fold and row["Id"] not in val_ids]
    if set(int(row["Target"]) for row in fit_rows) != set(range(classes)) or not val_rows:
        raise ValueError("All classes need training support and validation needs examples")
    fit = Flowers(args.data / "train", fit_rows, args.size, training=True)
    validation = Flowers(benchmark / "train", val_rows, args.size)
    val_loader = DataLoader(validation, batch_size=args.batch_size * 2, num_workers=args.workers)
    fit_truth = np.array([int(row["Target"]) for row in fit_rows], dtype=np.int64)
    val_truth = np.array([int(row["Target"]) for row in val_rows], dtype=np.int64)
    attributes_path = args.data / "train_attributes.csv"
    row_weights = source_weights(fit_rows, attributes_path, args.auxiliary_weight)
    class_weight = np.bincount(fit_truth, weights=row_weights) ** -args.sampling_power
    weights = torch.as_tensor(row_weights * class_weight[fit_truth])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.015, foreach=True)
    loss = nn.CrossEntropyLoss(label_smoothing=0.05)
    steps = args.steps_per_epoch
    warmup = min(steps * 3, steps * args.epochs // 5)
    maximum = args.epochs * steps
    config = {
        "epochs": args.epochs, "steps_per_epoch": steps, "batch_size": args.batch_size,
        "fold": args.fold, "seed": args.seed, "size": args.size, "lr": args.lr,
        "layout": args.layout, "weights": None,
        "fingerprint": data_fingerprint(args.data / "train.csv", benchmark / "train.csv"),
    }
    if args.sampling_power != 0.5:
        config["sampling_power"] = args.sampling_power
    if args.auxiliary_weight != 1:
        config["auxiliary_weight"] = args.auxiliary_weight
        config["auxiliary_fingerprint"] = data_fingerprint(attributes_path)
    if args.zero_init_residual:
        config["zero_init_residual"] = True
    checkpoint = args.out / "last.pt"
    history, start_epoch, best = [], 1, -1.0
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state["config"] != config:
            raise ValueError("Existing checkpoint uses a different data snapshot or training recipe")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best = state["best"]
        start_epoch = state["epoch"] + 1
    print(f"{device}, fold {args.fold}, training rows {len(fit)}, validation rows {len(validation)}, "
          f"{args.size}px, {args.epochs} epochs, start {start_epoch}", flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.perf_counter()
        seed_everything(args.seed + epoch)
        sampler = WeightedRandomSampler(weights, steps * args.batch_size, replacement=True,
                                        generator=torch.Generator().manual_seed(args.seed + epoch))
        loader = DataLoader(fit, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers)
        model.train()
        total_loss = 0.0
        for index, (images, labels) in enumerate(loader):
            step = (epoch - 1) * steps + index
            if step < warmup:
                fraction = (step + 1) / warmup
            else:
                fraction = 0.04 + 0.96 * (1 + math.cos(math.pi * (step - warmup) / (maximum - warmup))) / 2
            optimizer.param_groups[0]["lr"] = args.lr * fraction
            optimizer.zero_grad(set_to_none=True)
            labels = labels.to(device)
            logits = model(prepare_image(images, device, layout))
            value = loss(logits, labels)
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, foreach=True)
            optimizer.step()
            total_loss += float(value.detach())
            if epoch == start_epoch and (index + 1) % 16 == 0:
                print(f"epoch {epoch}, update {index + 1}/{steps}, "
                      f"loss {total_loss / (index + 1):.3f}", flush=True)

        guess = predictions(model, val_loader, device, layout)
        metrics = score(val_truth, guess)
        metrics.update(epoch=epoch, train_loss=total_loss / steps,
                       seconds=round(time.perf_counter() - started, 2))
        history.append(metrics)
        if metrics["balanced_accuracy"] > best:
            best = metrics["balanced_accuracy"]
            save_checkpoint(args.out / "best.pt", {"model": model.state_dict(), "config": config, "epoch": epoch})
            write_csv(args.out / "validation_predictions.csv", ("Id", "Target", "Prediction"),
                      ((row["Id"], target, predicted)
                       for row, target, predicted in zip(val_rows, val_truth, guess)))
        save_checkpoint(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                     "config": config, "epoch": epoch, "history": history, "best": best})
        if epoch in args.save_epochs:
            snapshot = args.out / f"epoch_{epoch:02}.pt"
            if snapshot.exists() and not snapshot.samefile(checkpoint):
                raise FileExistsError(f"Checkpoint snapshot already exists: {snapshot}")
            if not snapshot.exists():
                snapshot.hardlink_to(checkpoint)
        (args.out / "metrics.json").write_text(json.dumps({
            "config": config, "fit_images": len(fit), "validation_images": len(validation),
            "best_balanced_accuracy": best, "epochs": history,
        }, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(metrics), flush=True)


def test_submission(args, model, device, layout):
    config = torch.load(args.submission_checkpoint, map_location=device, weights_only=True)
    if config["config"]["size"] != args.size:
        raise ValueError("Test inference size must match checkpoint configuration")
    model.load_state_dict(config["model"])
    rows = read_csv(args.data / "test.csv")
    expected = [row["Id"] for row in read_csv(args.data / "sample_submission.csv")]
    actual = [row["Id"] for row in rows]
    if len(actual) != len(expected) or len(set(actual)) != len(actual) or set(expected) != set(actual):
        raise ValueError("Test and submission manifests must agree on unique IDs")
    loader = DataLoader(Flowers(args.data / "test", rows, args.size),
                        batch_size=args.batch_size * 2, num_workers=args.workers)
    guess = predictions(model, loader, device, layout)
    by_id = dict(zip(actual, guess))
    submission = args.out / "submission.csv"
    write_csv(submission, ("Id", "Target"), ((key, by_id[key]) for key in expected))
    with args.submission_checkpoint.open("rb") as checkpoint_file:
        model_sha = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
    (args.out / "submission_provenance.json").write_text(json.dumps({
        "checkpoint_sha256": model_sha, "checkpoint_epoch": config["epoch"],
        "fingerprint": config["config"]["fingerprint"], "readout": "as_trained",
        "submission_sha256": data_fingerprint(submission),
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--validation-data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(3), default=0)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--save-epochs", type=int, nargs="*", default=(),
                        help="keep full checkpoints at these epochs")
    parser.add_argument("--steps-per-epoch", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1043)
    parser.add_argument("--lr", type=float, default=0.0012)
    parser.add_argument("--sampling-power", type=float, default=0.5,
                        help="inverse class frequency exponent, 1.0 for a uniform class prior")
    parser.add_argument("--auxiliary-weight", type=float, default=1,
                        help="relative weight of reference photographs within each class")
    parser.add_argument("--zero-init-residual", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--layout", choices=("channels-last", "contiguous"), default="channels-last")
    parser.add_argument("--submission-checkpoint", type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.steps_per_epoch, args.batch_size, args.threads) < 1 or args.size < 32:
        parser.error("positive training counts and image size of at least 32 are required")
    if args.workers < 0 or args.lr <= 0 or args.batch_size < 2 or not 0 <= args.sampling_power <= 1:
        parser.error("expected nonnegative workers, positive learning rate, batch size ≥2 and sampling power in [0, 1]")
    if not 0 < args.auxiliary_weight <= 1:
        parser.error("auxiliary weight must be in (0, 1]")
    if any(not 1 <= epoch <= args.epochs for epoch in args.save_epochs):
        parser.error("snapshot epochs must be within the training schedule")
    torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    classes = sorted(int(row["Target"]) for row in read_csv(args.data / "classes.csv"))
    if classes != list(range(len(classes))):
        raise ValueError("Competition Targets must be a contiguous range")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    layout = torch.channels_last if args.layout == "channels-last" else torch.contiguous_format
    model = build_model(len(classes), device, layout, args.zero_init_residual)
    if args.submission_checkpoint:
        test_submission(args, model, device, layout)
    else:
        train(args, model, device, layout, len(classes))


if __name__ == "__main__":
    main()
