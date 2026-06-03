#!/usr/bin/env python3
"""Split Carvana train set into train/val folders.

Expected dataset layout:
  <dataset_dir>/
    train/
      xxx.jpg
    train_masks/
      xxx_mask.gif

Creates:
  <dataset_dir>/val/
  <dataset_dir>/val_masks/

By default this script MOVES files (fast, no duplicates).
Use --copy if you prefer to keep originals in place.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split train into train/val")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Path to dataset root with train/ and train_masks/",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation split ratio in [0, 1], default: 0.2",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic split, default: 42",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy files instead of moving them",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print what would happen, do not modify files",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not (0.0 <= args.val_ratio <= 1.0):
        raise ValueError("--val-ratio must be between 0 and 1")

    dataset_dir = args.dataset_dir.resolve()
    train_dir = dataset_dir / "train"
    train_masks_dir = dataset_dir / "train_masks"
    val_dir = dataset_dir / "val"
    val_masks_dir = dataset_dir / "val_masks"

    if not train_dir.exists():
        raise FileNotFoundError(f"Missing directory: {train_dir}")
    if not train_masks_dir.exists():
        raise FileNotFoundError(f"Missing directory: {train_masks_dir}")

    image_paths = sorted(train_dir.glob("*.jpg"))
    if not image_paths:
        raise RuntimeError(f"No .jpg images found in: {train_dir}")

    pairs: list[tuple[Path, Path]] = []
    missing_masks: list[Path] = []
    for image_path in image_paths:
        mask_path = train_masks_dir / f"{image_path.stem}_mask.gif"
        if not mask_path.exists():
            missing_masks.append(mask_path)
            continue
        pairs.append((image_path, mask_path))

    if missing_masks:
        first_missing = missing_masks[0]
        raise RuntimeError(
            f"Found {len(missing_masks)} images without masks, "
            f"first missing: {first_missing}"
        )

    n_total = len(pairs)
    n_val = int(round(n_total * args.val_ratio))

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    val_pairs = pairs[:n_val]

    print(f"Dataset: {dataset_dir}")
    print(f"Total pairs: {n_total}")
    print(f"Validation pairs: {n_val}")
    print(f"Mode: {'copy' if args.copy else 'move'}")
    if args.dry_run:
        print("Dry-run enabled: no file operations will be performed.")
        return

    val_dir.mkdir(parents=True, exist_ok=True)
    val_masks_dir.mkdir(parents=True, exist_ok=True)

    op = shutil.copy2 if args.copy else shutil.move
    for image_path, mask_path in val_pairs:
        op(str(image_path), str(val_dir / image_path.name))
        op(str(mask_path), str(val_masks_dir / mask_path.name))

    print("Done.")
    print(f"val images: {val_dir}")
    print(f"val masks: {val_masks_dir}")
    if not args.copy:
        print("Files were moved from train/train_masks to val/val_masks.")


if __name__ == "__main__":
    main()
