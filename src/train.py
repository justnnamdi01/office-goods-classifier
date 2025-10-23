import argparse
import csv
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image

from config import TrainConfig, ensure_dirs


class CsvImageDataset(Dataset):
    def __init__(self, csv_path: Path, class_to_idx: Dict[str, int], transform=None):
        self.items: List[Tuple[str, int]] = []
        with csv_path.open() as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.items.append((row["filepath"], class_to_idx[row["label"]]))
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(num_classes: int, model_name: str = "resnet50", pretrained: bool = True) -> nn.Module:
    if model_name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(in_features, num_classes)
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return model


def get_transforms(image_size: int, color_jitter: float):
    train_tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.1)),
        transforms.CenterCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=color_jitter, contrast=color_jitter, saturation=color_jitter, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.1)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


def read_classes_from_csv(csv_path: Path) -> List[str]:
    labels: List[str] = []
    with csv_path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels.append(row["label"])
    return sorted(list(set(labels)))


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    losses = []
    all_preds: List[int] = []
    all_targets: List[int] = []
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        all_preds.extend(outputs.argmax(1).detach().cpu().numpy().tolist())
        all_targets.extend(targets.detach().cpu().numpy().tolist())
    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average="macro")
    return float(np.mean(losses)), float(acc), float(f1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    losses = []
    all_preds: List[int] = []
    all_targets: List[int] = []
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        outputs = model(images)
        loss = criterion(outputs, targets)
        losses.append(loss.item())
        all_preds.extend(outputs.argmax(1).detach().cpu().numpy().tolist())
        all_targets.extend(targets.detach().cpu().numpy().tolist())
    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average="macro")
    return float(np.mean(losses)), float(acc), float(f1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", type=str, default=str(Path(__file__).resolve().parents[1] / "data" / "splits" / "train.csv"))
    parser.add_argument("--val_csv", type=str, default=str(Path(__file__).resolve().parents[1] / "data" / "splits" / "val.csv"))
    parser.add_argument("--out", type=str, default=str(Path(__file__).resolve().parents[1] / "models" / "resnet50_office_goods.pth"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--unfreeze_at", type=int, default=None, help="Epoch index (1-based) to unfreeze backbone; default from config")
    args = parser.parse_args()

    cfg = TrainConfig()
    ensure_dirs(cfg)
    seed_everything(cfg.seed)

    train_csv = Path(args.train_csv)
    val_csv = Path(args.val_csv)
    classes = read_classes_from_csv(train_csv)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    train_tf, val_tf = get_transforms(cfg.image_size, cfg.color_jitter)
    train_ds = CsvImageDataset(train_csv, class_to_idx, transform=train_tf)
    val_ds = CsvImageDataset(val_csv, class_to_idx, transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_classes=len(classes), model_name=cfg.model_name, pretrained=cfg.pretrained)
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    # Freeze backbone for warmup if configured
    unfreeze_at = args.unfreeze_at if args.unfreeze_at is not None else cfg.freeze_backbone_until_epoch
    if unfreeze_at and unfreeze_at > 0:
        for name, p in model.named_parameters():
            if not name.startswith("fc"):
                p.requires_grad = False
    # Optimizer for current requires_grad set
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.base_lr, weight_decay=cfg.weight_decay)

    best_val_f1 = -1.0
    out_path = Path(args.out)
    total_epochs = args.epochs if args.epochs is not None else cfg.epochs
    for epoch in range(total_epochs):
        # Unfreeze backbone at the start of the specified epoch
        if unfreeze_at and (epoch + 1) == unfreeze_at:
            for p in model.parameters():
                p.requires_grad = True
            # Recreate optimizer with smaller LR for backbone if desired; here keep same for simplicity
            optimizer = optim.AdamW(model.parameters(), lr=cfg.base_lr, weight_decay=cfg.weight_decay)
        train_loss, train_acc, train_f1 = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch+1}/{total_epochs} | train_loss={train_loss:.4f} acc={train_acc:.4f} f1={train_f1:.4f} | val_loss={val_loss:.4f} acc={val_acc:.4f} f1={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state": model.state_dict(),
                "classes": classes,
                "cfg": cfg.__dict__,
            }, out_path)
            print(f"Saved best model to {out_path} (val_macroF1={val_f1:.4f})")


if __name__ == "__main__":
    main()


