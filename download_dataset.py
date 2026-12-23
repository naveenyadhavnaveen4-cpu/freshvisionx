"""
FreshVision AI - Dataset Download & Preparation Utility

Helps you obtain a publicly available fresh/rotten fruits & vegetables dataset
and organize images cleanly into:
    dataset/train/<class_name>/
    dataset/validation/<class_name>/
    dataset/test/<class_name>/

Supported modes:
    1. Organize a local downloaded folder (e.g., extracted Kaggle ZIP):
         python download_dataset.py --source-dir /path/to/extracted_dataset
    2. Download from Kaggle via kagglehub (requires Kaggle API credentials):
         python download_dataset.py --kaggle
    3. Download a public Hugging Face dataset (if `datasets` package is installed):
         python download_dataset.py --huggingface Densu341/Fresh-rotten-fruit
    4. Inspect current dataset status:
         python download_dataset.py --status
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _is_image(path: Path) -> bool:
    if any(part == "__MACOSX" or part.startswith(".") for part in path.parts):
        return False
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def count_split_images(split_dir: Path) -> dict[str, int]:
    """Return {class_name: image_count} for a dataset split directory."""
    if not split_dir.exists():
        return {}
    counts: dict[str, int] = {}
    for entry in sorted(split_dir.iterdir()):
        if entry.is_dir():
            n = sum(1 for p in entry.rglob("*") if _is_image(p))
            if n > 0:
                counts[entry.name] = n
    return counts


def print_dataset_status() -> bool:
    """Print dataset availability and class counts. Returns True if ready to train."""
    print("\n" + "=" * 64)
    print("FreshVision AI — Dataset Status")
    print("=" * 64)
    ready = True
    for name, path in (
        ("train", config.TRAIN_DIR),
        ("validation", config.VALIDATION_DIR),
        ("test", config.TEST_DIR),
    ):
        counts = count_split_images(path)
        total = sum(counts.values())
        print(f"  {name:11s}: {total:6d} images across {len(counts):2d} classes  ({path})")
        if name in {"train", "validation"} and (len(counts) < 2 or total < 20):
            ready = False

    if ready:
        train_counts = count_split_images(config.TRAIN_DIR)
        print("\nDetected training classes:")
        for cls, n in sorted(train_counts.items()):
            print(f"  - {cls:28s}: {n}")
    else:
        print("\n[!] Dataset is not yet ready for training.")
        print_manual_instructions()

    print("=" * 64 + "\n")
    return ready


def print_manual_instructions() -> None:
    print(
        """
How to obtain the 20-class Fruits & Vegetables Freshness Dataset:
----------------------------------------------------------------
Option A — Kaggle (Recommended 20-class dataset):
  Dataset: "Fruits and Vegetables dataset" by Mukhriddin Mukhiddinov
  Classes (20): Fresh & Rotten Apple, Banana, Bell Pepper, Carrot,
                Cucumber, Mango, Orange, Potato, Strawberry, Tomato
  1. Download and extract the ZIP from Kaggle:
     https://www.kaggle.com/datasets/mukhriddinv/fruits-and-vegetables-dataset
  2. Run this organizer command on the extracted folder:
     python download_dataset.py --source-dir "C:\\path\\to\\extracted_folder"

Option B — Kaggle (Automatic via kagglehub):
  1. pip install kagglehub
  2. Configure Kaggle credentials (kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY)
  3. Run:
     python download_dataset.py --kaggle

Option C — Hugging Face Hub:
  1. pip install datasets pillow
  2. Run:
     python download_dataset.py --huggingface Densu341/Fresh-rotten-fruit

Option D — Manual placement:
  Place class subfolders directly under:
     FreshVision_AI/dataset/train/<class_name>/*.jpg
     FreshVision_AI/dataset/validation/<class_name>/*.jpg
     FreshVision_AI/dataset/test/<class_name>/*.jpg
"""
    )


def _normalize_class_folder(rel_parts: tuple[str, ...]) -> str:
    """
    Build a clean flat class name from nested folder paths like:
      ("Fruits", "Fresh", "Apple")  -> "fresh_apple"
      ("Vegetables", "Rotten Tomato") -> "rotten_tomato"
      ("freshapples",) -> "freshapples"
    """
    meaningful = [
        p.strip().lower().replace(" ", "_").replace("-", "_")
        for p in rel_parts
        if p.strip().lower() not in {"fruits", "vegetables", "fruit", "vegetable", "dataset", "data"}
    ]
    joined = "_".join(meaningful) if meaningful else rel_parts[-1].strip().lower()
    # Collapse duplicate underscores
    while "__" in joined:
        joined = joined.replace("__", "_")
    return joined


def organize_from_source(
    source_dir: Path,
    ratios: tuple[float, float, float] = config.SPLIT_RATIOS,
    seed: int = config.RANDOM_SEED,
    clear_existing: bool = False,
) -> None:
    """
    Scan a source folder containing class subdirectories (even nested like
    Fruits/Fresh/Apple or already-split train/val/test folders) and populate
    FreshVision_AI/dataset/{train,validation,test}/.
    """
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    if clear_existing:
        for split in (config.TRAIN_DIR, config.VALIDATION_DIR, config.TEST_DIR):
            if split.exists():
                shutil.rmtree(split)
            split.mkdir(parents=True, exist_ok=True)

    # Check if already split into train/val(idation)/test
    child_names = {p.name.lower(): p for p in source_dir.iterdir() if p.is_dir()}
    if "train" in child_names and ("val" in child_names or "validation" in child_names):
        print("Detected pre-split dataset structure. Copying into dataset/...")
        mapping = [
            (child_names["train"], config.TRAIN_DIR),
            (child_names.get("validation") or child_names["val"], config.VALIDATION_DIR),
        ]
        if "test" in child_names:
            mapping.append((child_names["test"], config.TEST_DIR))

        total_copied = 0
        for src_split, dst_split in mapping:
            for idx, img_path in enumerate(src_split.rglob("*")):
                if not _is_image(img_path):
                    continue
                rel_dir = img_path.parent.relative_to(src_split)
                if not rel_dir.parts:
                    continue
                cls_name = _normalize_class_folder(rel_dir.parts)
                target_dir = dst_split / cls_name
                target_dir.mkdir(parents=True, exist_ok=True)
                dst = target_dir / img_path.name
                if dst.exists():
                    dst = target_dir / f"{img_path.stem}_{idx}{img_path.suffix}"
                shutil.copy2(img_path, dst)
                total_copied += 1
        print(f"Copied {total_copied} images successfully.")
        print_dataset_status()
        return

    # Otherwise gather images grouped by normalized class folder
    class_files: dict[str, list[Path]] = {}
    for img_path in source_dir.rglob("*"):
        if not _is_image(img_path):
            continue
        rel_dir = img_path.parent.relative_to(source_dir)
        if not rel_dir.parts:
            continue
        cls_name = _normalize_class_folder(rel_dir.parts)
        class_files.setdefault(cls_name, []).append(img_path)

    if len(class_files) < 2:
        raise ValueError(
            f"Found only {len(class_files)} class folder(s) in {source_dir}. "
            "Ensure images are grouped inside per-class subfolders."
        )

    rng = random.Random(seed)
    train_r, val_r, _test_r = ratios
    summary = Counter()

    for cls_name, files in sorted(class_files.items()):
        rng.shuffle(files)
        n = len(files)
        n_train = max(1, int(round(n * train_r)))
        n_val = max(1, int(round(n * val_r))) if n >= 3 else 0
        if n_train + n_val >= n and n >= 3:
            n_train = n - 2
            n_val = 1

        splits = {
            "train": files[:n_train],
            "validation": files[n_train : n_train + n_val],
            "test": files[n_train + n_val :],
        }
        split_dirs = {
            "train": config.TRAIN_DIR / cls_name,
            "validation": config.VALIDATION_DIR / cls_name,
            "test": config.TEST_DIR / cls_name,
        }
        for split_name, split_files in splits.items():
            dst_dir = split_dirs[split_name]
            dst_dir.mkdir(parents=True, exist_ok=True)
            for idx, src in enumerate(split_files):
                dst_name = src.name
                dst = dst_dir / dst_name
                if dst.exists():
                    dst = dst_dir / f"{src.stem}_{idx}{src.suffix}"
                shutil.copy2(src, dst)
                summary[split_name] += 1

    print(
        f"Organized {sum(summary.values())} images across {len(class_files)} classes: "
        f"train={summary['train']}, validation={summary['validation']}, test={summary['test']}"
    )
    print_dataset_status()


def download_from_kaggle(dataset_slug: str) -> None:
    try:
        import kagglehub
    except ImportError:
        print("kagglehub is not installed. Run: pip install kagglehub")
        sys.exit(1)

    print(f"Downloading Kaggle dataset: {dataset_slug}")
    path = Path(kagglehub.dataset_download(dataset_slug))
    print(f"Downloaded to: {path}")
    organize_from_source(path, clear_existing=False)


def download_from_huggingface(repo_id: str, max_per_class: int | None = None) -> None:
    try:
        from datasets import load_dataset
    except ImportError:
        print("Hugging Face `datasets` library is not installed. Run: pip install datasets")
        sys.exit(1)

    print(f"Downloading Hugging Face dataset: {repo_id}")
    ds = load_dataset(repo_id)

    # Export each split into a staging directory then organize cleanly
    staging = config.DATASET_DIR / "_hf_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    for split_name, split_ds in ds.items():
        features = split_ds.features
        label_feat = features.get("label") or features.get("labels")
        label_names = getattr(label_feat, "names", None)

        for idx, item in enumerate(split_ds):
            img = item.get("image")
            label_val = item["label"] if "label" in item else item.get("labels")
            if img is None or label_val is None:
                continue
            cls_name = label_names[label_val] if label_names else str(label_val)
            cls_name = _normalize_class_folder((cls_name,))
            if max_per_class and counts[cls_name] >= max_per_class:
                continue
            out_dir = staging / cls_name
            out_dir.mkdir(parents=True, exist_ok=True)
            img.convert("RGB").save(out_dir / f"{split_name}_{idx:06d}.jpg", "JPEG", quality=92)
            counts[cls_name] += 1

    organize_from_source(staging, clear_existing=False)
    shutil.rmtree(staging, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="FreshVision AI Dataset Utility")
    parser.add_argument("--status", action="store_true", help="Inspect current dataset status")
    parser.add_argument(
        "--source-dir",
        type=str,
        default=None,
        help="Path to an extracted local dataset folder to organize into train/validation/test",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing dataset/train|validation|test folders before organizing",
    )
    parser.add_argument(
        "--kaggle",
        nargs="?",
        const="mukhriddinv/fruits-and-vegetables-dataset",
        default=None,
        help="Download from Kaggle via kagglehub (optional custom slug)",
    )
    parser.add_argument(
        "--huggingface",
        nargs="?",
        const="Densu341/Fresh-rotten-fruit",
        default=None,
        help="Download from Hugging Face Hub (optional custom repo id)",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional cap per class when downloading from Hugging Face",
    )
    args = parser.parse_args()

    if args.source_dir:
        organize_from_source(Path(args.source_dir), clear_existing=args.clear)
    elif args.kaggle:
        download_from_kaggle(args.kaggle)
    elif args.huggingface:
        download_from_huggingface(args.huggingface, max_per_class=args.max_per_class)
    else:
        print_dataset_status()


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()
