"""
Fine-tune ResNet50 for binary classification: real vs AI-generated images.

Usage:
    python model_train.py --data_dir dataset --epochs 5 --batch_size 32

Expected dataset layout:
    dataset/
      real/   (photos, real images)
      fake/   (AI-generated images)

The script will:
  - Split the dataset 80/20 into train/val
  - Fine-tune ResNet50 (ImageNet pre-trained)
  - Save the best model (by val accuracy) to fake_detector.pt
"""

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms


# ── Config ────────────────────────────────────────────────────────────────────
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Class order is alphabetical when using ImageFolder:
#   fake -> 0, real -> 1
CLASS_NAMES = ["fake", "real"]


def build_transforms():
    """Training augmentation + validation transforms."""
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, val_tf


def build_model(num_classes: int = 2) -> nn.Module:
    """ResNet50 pre-trained on ImageNet with a fresh 2-class head."""
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    # Freeze early layers for faster fine-tuning (optional — comment out to
    # train the whole network).
    for param in model.parameters():
        param.requires_grad = False
    # Unfreeze layer4 + fc so they can adapt.
    for param in model.layer4.parameters():
        param.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, running_correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        running_correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    return running_loss / total, running_correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, running_correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        running_correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    return running_loss / total, running_correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="dataset",
                        help="Folder containing real/ and fake/ subfolders")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output", type=str, default="fake_detector.pt")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_split", type=float, default=0.2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] Using device: {device}")
    if device.type == "cuda":
        print(f"[info] GPU: {torch.cuda.get_device_name(0)}")

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise SystemExit(f"Dataset folder not found: {data_dir}")

    train_tf, val_tf = build_transforms()

    # Load full dataset with train transforms, then swap val transforms on the
    # validation subset via a thin wrapper.
    full_dataset = datasets.ImageFolder(data_dir, transform=train_tf)
    print(f"[info] Class mapping: {full_dataset.class_to_idx}")
    print(f"[info] Total images: {len(full_dataset)}")

    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    # Override transforms for val subset
    val_ds.dataset = datasets.ImageFolder(data_dir, transform=val_tf)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )

    model = build_model(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr,
    )

    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        dt = time.time() - t0
        print(
            f"[epoch {epoch}/{args.epochs}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}  ({dt:.1f}s)"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "val_acc": val_acc,
            }, args.output)
            print(f"[info] Saved new best model → {args.output} "
                  f"(val_acc={val_acc:.4f})")

    print(f"[done] Best validation accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
