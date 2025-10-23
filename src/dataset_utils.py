import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from sklearn.model_selection import StratifiedGroupKFold, train_test_split
import argparse
import io
import requests
from PIL import Image, ImageDraw, ImageFont


@dataclass
class SplitPaths:
    train_csv: Path
    val_csv: Path
    test_csv: Path


def list_images_by_class(root: Path) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for img in class_dir.rglob("*"):
            if img.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                items.append((str(img), class_dir.name))
    return items


def write_split_csv(rows: List[Tuple[str, str]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "label"])  # header
        for path, label in rows:
            writer.writerow([path, label])


def stratified_split(
    data_dir: Path,
    splits_dir: Path,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> SplitPaths:
    rng = random.Random(seed)
    pairs = list_images_by_class(data_dir)
    if not pairs:
        raise FileNotFoundError(f"No images found under {data_dir}. Expected class subfolders with images.")

    # Group by class to handle tiny classes robustly
    by_class: Dict[str, List[str]] = {}
    for path, label in pairs:
        by_class.setdefault(label, []).append(path)

    train_rows: List[Tuple[str, str]] = []
    val_rows: List[Tuple[str, str]] = []
    test_rows: List[Tuple[str, str]] = []

    for label, paths in by_class.items():
        rng.shuffle(paths)
        n = len(paths)
        if n == 1:
            # Only 1 sample available → put in train
            train_rows.append((paths[0], label))
        elif n == 2:
            # 1 train, 1 val
            train_rows.append((paths[0], label))
            val_rows.append((paths[1], label))
        elif n == 3:
            # 1 train, 1 val, 1 test
            train_rows.append((paths[0], label))
            val_rows.append((paths[1], label))
            test_rows.append((paths[2], label))
        else:
            n_test = max(1, int(round(n * test_size)))
            n_val = max(1, int(round(n * val_size)))
            # Ensure at least 1 train remains
            if n_test + n_val >= n:
                n_val = max(1, min(n - 2, n_val))
                n_test = max(1, min(n - 1 - n_val, n_test))
            test_idx_end = n_test
            val_idx_end = n_test + n_val
            test_paths = paths[:test_idx_end]
            val_paths = paths[test_idx_end:val_idx_end]
            train_paths = paths[val_idx_end:]
            train_rows.extend((p, label) for p in train_paths)
            val_rows.extend((p, label) for p in val_paths)
            test_rows.extend((p, label) for p in test_paths)

    split_paths = SplitPaths(
        train_csv=splits_dir / "train.csv",
        val_csv=splits_dir / "val.csv",
        test_csv=splits_dir / "test.csv",
    )
    write_split_csv(train_rows, split_paths.train_csv)
    write_split_csv(val_rows, split_paths.val_csv)
    write_split_csv(test_rows, split_paths.test_csv)
    return split_paths

def main():
    parser = argparse.ArgumentParser(description="Dataset utilities")
    sub = parser.add_subparsers(dest="cmd")
    sp = sub.add_parser("split", help="Create stratified train/val/test CSVs from data/raw/<class> folders")
    sp.add_argument("--data_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "data" / "raw"))
    sp.add_argument("--splits_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "data" / "splits"))
    sp.add_argument("--val_size", type=float, default=0.15)
    sp.add_argument("--test_size", type=float, default=0.15)
    sp.add_argument("--seed", type=int, default=42)

    sg = sub.add_parser("generate_synthetic", help="Generate a tiny synthetic dataset for quick testing")
    sg.add_argument("--classes", nargs="*", default=["stapler","scissors","notebook","pen","pencil","tape_dispenser","calculator","mouse"]) 
    sg.add_argument("--num_per_class", type=int, default=20)
    sg.add_argument("--out_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "data" / "raw"))

    dl = sub.add_parser("download_from_csv", help="Download images from a CSV with columns url,label")
    dl.add_argument("--csv", type=str, required=True)
    dl.add_argument("--out_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "data" / "raw"))
    dl.add_argument("--timeout", type=int, default=15)
    args = parser.parse_args()

    if args.cmd == "split":
        split_paths = stratified_split(
            data_dir=Path(args.data_dir),
            splits_dir=Path(args.splits_dir),
            val_size=args.val_size,
            test_size=args.test_size,
            seed=args.seed,
        )
        print(f"Wrote: {split_paths.train_csv}, {split_paths.val_csv}, {split_paths.test_csv}")
    elif args.cmd == "generate_synthetic":
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for cls in args.classes:
            (out_dir / cls).mkdir(parents=True, exist_ok=True)
        rng = random.Random(42)
        for cls in args.classes:
            for i in range(args.num_per_class):
                img = Image.new("RGB", (512, 384), color=(rng.randint(100,255), rng.randint(100,255), rng.randint(100,255)))
                draw = ImageDraw.Draw(img)
                # draw a simple geometric shape and the class name
                x0, y0 = rng.randint(20, 150), rng.randint(20, 120)
                x1, y1 = x0 + rng.randint(100, 300), y0 + rng.randint(80, 220)
                color = (rng.randint(0,255), rng.randint(0,255), rng.randint(0,255))
                if i % 3 == 0:
                    draw.rectangle([x0,y0,x1,y1], outline=color, width=8)
                elif i % 3 == 1:
                    draw.ellipse([x0,y0,x1,y1], outline=color, width=8)
                else:
                    draw.line([x0,y0,x1,y1], fill=color, width=10)
                draw.text((25, 25), cls, fill=(0,0,0))
                out_path = out_dir / cls / f"synthetic_{i:04d}.jpg"
                img.save(out_path, quality=95)
        print(f"Synthetic dataset written under {out_dir}")
    elif args.cmd == "download_from_csv":
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ok, fail = 0, 0
        with open(args.csv) as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                url = row.get("url")
                label = row.get("label")
                if not url or not label:
                    continue
                label_dir = out_dir / label
                label_dir.mkdir(parents=True, exist_ok=True)
                try:
                    r = requests.get(url, timeout=args.timeout)
                    r.raise_for_status()
                    img = Image.open(io.BytesIO(r.content)).convert("RGB")
                    p = label_dir / f"dl_{idx:06d}.jpg"
                    img.save(p, quality=92)
                    ok += 1
                except Exception:
                    fail += 1
        print(f"Downloaded {ok} images, {fail} failures to {out_dir}")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()


