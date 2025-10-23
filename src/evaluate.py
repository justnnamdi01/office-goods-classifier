import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image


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


def build_model(num_classes: int) -> torch.nn.Module:
    model = models.resnet50()
    in_features = model.fc.in_features
    # Match training head structure (Sequential with single Linear)
    model.fc = nn.Sequential(nn.Linear(in_features, num_classes))
    return model


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=str(Path(__file__).resolve().parents[1] / "data" / "splits" / "test.csv"))
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "assets"))
    args = parser.parse_args()

    weights = torch.load(args.weights, map_location="cpu", weights_only=False)
    classes: List[str] = weights["classes"]
    class_to_idx = {c: i for i, c in enumerate(classes)}

    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = CsvImageDataset(Path(args.csv), class_to_idx, transform=tf)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_classes=len(classes))
    model.load_state_dict(weights["model_state"])
    model.to(device)
    model.eval()

    all_preds: List[int] = []
    all_targets: List[int] = []
    for images, targets in loader:
        images = images.to(device)
        outputs = model(images)
        all_preds.extend(outputs.argmax(1).cpu().numpy().tolist())
        all_targets.extend(targets.numpy().tolist())

    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro")
    cm = confusion_matrix(all_targets, all_preds)
    report = classification_report(all_targets, all_preds, target_names=classes, digits=4)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "classification_report.txt").write_text(report)
    np.savetxt(out_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    print(f"Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f}")
    print(f"Saved report and confusion matrix to {out_dir}")


if __name__ == "__main__":
    main()


