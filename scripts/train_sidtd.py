"""Fine-tune ResNet18 on SIDTD templates to label ID images as genuine or forged."""

import argparse
import hashlib
import io
import json
import random
import time
import zipfile
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models
from torchvision.transforms import v2

from infer_kit.config import ModelConfig
from infer_kit.model import NORMALIZE, resize_transform

LABELS = ("genuine", "forged")
IMAGE_DIRS = {"templates/Images/reals/": 0, "templates/Images/fakes/": 1}


def source_id(name: str) -> str:
    """Return the genuine document that an image comes from, so splits do not leak."""
    stem = Path(name).stem
    return stem.split("_fake_")[0]


def list_samples(zf: zipfile.ZipFile) -> list[tuple[str, int]]:
    """Return (zip member, label) pairs for all template images."""
    samples = []
    for info in zf.infolist():
        for prefix, label in IMAGE_DIRS.items():
            if info.filename.startswith(prefix) and info.filename.lower().endswith(".jpg"):
                samples.append((info.filename, label))
    return sorted(samples)


def split_by_source(samples, seed: int, ratios=(0.8, 0.1, 0.1)):
    """Split samples into train, val and test so that each source document is in one split."""
    sources = sorted({source_id(name) for name, _ in samples})
    random.Random(seed).shuffle(sources)
    n_train = int(len(sources) * ratios[0])
    n_val = int(len(sources) * ratios[1])
    groups = {
        "train": set(sources[:n_train]),
        "val": set(sources[n_train : n_train + n_val]),
        "test": set(sources[n_train + n_val :]),
    }
    splits = {
        split: [s for s in samples if source_id(s[0]) in members]
        for split, members in groups.items()
    }
    for split, items in splits.items():
        if len({label for _, label in items}) < 2:
            raise ValueError(f"{split} split needs both genuine and forged images")
    return splits


def load_tensors(zf, samples, resize) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode and resize images once into a uint8 tensor stack."""
    images = []
    for name, _ in samples:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(zf.read(name)))).convert("RGB")
        images.append(resize(image))
    return torch.stack(images), torch.tensor([label for _, label in samples])


def roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Return ROC AUC over all forged/genuine pairs; ties count as half."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("ROC AUC needs both classes")
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).double().mean() + 0.5 * (diff == 0).double().mean())


@torch.inference_mode()
def evaluate(model, images, labels, normalize, device, batch_size) -> dict:
    """Return accuracy, ROC AUC and the confusion counts for one split."""
    model.eval()
    scores = []
    for i in range(0, len(images), batch_size):
        batch = normalize(images[i : i + batch_size]).to(device)
        scores.append(torch.softmax(model(batch), dim=1)[:, 1].cpu())
    scores = torch.cat(scores)
    preds = (scores >= 0.5).long()
    return {
        "accuracy": float((preds == labels).float().mean()),
        "roc_auc": roc_auc(scores, labels),
        "true_forged": int(((preds == 1) & (labels == 1)).sum()),
        "false_forged": int(((preds == 1) & (labels == 0)).sum()),
        "true_genuine": int(((preds == 0) & (labels == 0)).sum()),
        "false_genuine": int(((preds == 0) & (labels == 1)).sum()),
    }


def main() -> None:
    """Train, pick the best epoch on validation ROC AUC, and report test metrics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", default="data/sidtd/templates.zip")
    parser.add_argument("--out", default="build/sidtd_resnet18")
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.image_size < 1:
        parser.error("--image-size must be a positive integer")

    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    resize = resize_transform(ModelConfig(name="resnet18", image_size=args.image_size))
    normalize = NORMALIZE
    augment = v2.Compose([v2.ColorJitter(0.2, 0.2, 0.2), v2.RandomAffine(degrees=3)])

    with zipfile.ZipFile(args.zip) as zf:
        splits = split_by_source(list_samples(zf), args.seed)
        data = {name: load_tensors(zf, samples, resize) for name, samples in splits.items()}
    for name, (_, labels) in data.items():
        print(f"{name}: {len(labels)} images, {int(labels.sum())} forged")

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(LABELS))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(f"{out}.pt.partial")
    train_images, train_labels = data["train"]
    best_auc, best_epoch = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.perf_counter(), 0.0
        perm = torch.randperm(len(train_images))
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i : i + args.batch_size]
            # One random draw per image; v2 draws once per call
            batch = torch.stack([augment(image) for image in train_images[idx]])
            batch = normalize(batch).to(device)
            loss = loss_fn(model(batch), train_labels[idx].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        scheduler.step()
        val = evaluate(model, *data["val"], normalize, device, args.batch_size)
        print(
            f"epoch {epoch}: loss {total / len(perm):.4f} val_acc {val['accuracy']:.4f} "
            f"val_auc {val['roc_auc']:.4f} ({time.perf_counter() - start:.0f}s)"
        )
        if val["roc_auc"] > best_auc:
            best_auc, best_epoch = val["roc_auc"], epoch
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, partial)

    if best_epoch == 0:
        raise RuntimeError("no epoch produced a valid checkpoint")
    # Move into place only after a full run, so an interrupted run leaves no half-trained file
    partial.replace(f"{out}.pt")
    model.load_state_dict(torch.load(f"{out}.pt", weights_only=True))
    test = evaluate(model, *data["test"], normalize, device, args.batch_size)
    report = {
        "model": "resnet18",
        "labels": list(LABELS),
        "image_size": args.image_size,
        "seed": args.seed,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "val_roc_auc": best_auc,
        "test": test,
        "split_sizes": {name: len(labels) for name, (_, labels) in data.items()},
        "sha256": hashlib.sha256(Path(f"{out}.pt").read_bytes()).hexdigest(),
    }
    Path(f"{out}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    main()
