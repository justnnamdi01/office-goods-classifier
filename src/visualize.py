import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def plot_class_counts(csv_paths: List[Path], out_path: Path):
    counts: Dict[str, int] = {}
    for csv_path in csv_paths:
        with csv_path.open() as f:
            reader = csv.DictReader(f)
            for row in reader:
                counts[row["label"]] = counts.get(row["label"], 0) + 1
    labels = sorted(counts.keys())
    values = [counts[l] for l in labels]
    plt.figure(figsize=(10, 4))
    plt.bar(labels, values)
    plt.xticks(rotation=45, ha='right')
    plt.title("Class counts across splits")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    print(f"Saved plot to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, default=str(Path(__file__).resolve().parents[1] / "data" / "splits" / "train.csv"))
    parser.add_argument("--val", type=str, default=str(Path(__file__).resolve().parents[1] / "data" / "splits" / "val.csv"))
    parser.add_argument("--test", type=str, default=str(Path(__file__).resolve().parents[1] / "data" / "splits" / "test.csv"))
    parser.add_argument("--out", type=str, default=str(Path(__file__).resolve().parents[1] / "assets" / "class_counts.png"))
    args = parser.parse_args()

    plot_class_counts([Path(args.train), Path(args.val), Path(args.test)], Path(args.out))


if __name__ == "__main__":
    main()



