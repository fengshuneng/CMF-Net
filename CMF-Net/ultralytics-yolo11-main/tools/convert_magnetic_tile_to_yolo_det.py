from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


CLASS_DIRS = ["MT_Blowhole", "MT_Break", "MT_Crack", "MT_Fray", "MT_Uneven"]
NEGATIVE_DIR = "MT_Free"
IMAGE_EXT = ".jpg"
MASK_EXT = ".png"


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()

    if mode == "symlink":
        dst.symlink_to(src.resolve())
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def collect_samples(src_root: Path) -> list[tuple[Path, Path, str]]:
    samples: list[tuple[Path, Path, str]] = []
    for cls_name in [*CLASS_DIRS, NEGATIVE_DIR]:
        img_dir = src_root / cls_name / "Imgs"
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Missing image directory: {img_dir}")
        for img_path in sorted(img_dir.glob(f"*{IMAGE_EXT}")):
            mask_path = img_path.with_suffix(MASK_EXT)
            if not mask_path.exists():
                raise FileNotFoundError(f"Missing mask for image: {img_path}")
            samples.append((img_path, mask_path, cls_name))
    if not samples:
        raise RuntimeError(f"No samples found under {src_root}")
    return samples


def split_samples(
    samples: list[tuple[Path, Path, str]], train_ratio: float, seed: int, free_defect_ratio: float
) -> dict[str, list[tuple[Path, Path, str]]]:
    if free_defect_ratio < 0:
        raise ValueError("free_defect_ratio must be >= 0")

    rng = random.Random(seed)
    grouped: dict[str, list[tuple[Path, Path, str]]] = {}
    for sample in samples:
        grouped.setdefault(sample[2], []).append(sample)

    splits = {"train": [], "val": []}
    defect_counts = {"train": 0, "val": 0}
    for cls_name in CLASS_DIRS:
        cls_samples = grouped.get(cls_name, [])
        cls_samples = cls_samples[:]
        rng.shuffle(cls_samples)
        n_train = int(round(len(cls_samples) * train_ratio))
        n_train = min(max(n_train, 1), len(cls_samples)) if cls_samples else 0
        if len(cls_samples) > 1:
            n_train = min(n_train, len(cls_samples) - 1)
        train_part = cls_samples[:n_train]
        val_part = cls_samples[n_train:]
        splits["train"].extend(train_part)
        splits["val"].extend(val_part)
        defect_counts["train"] += len(train_part)
        defect_counts["val"] += len(val_part)

    free_samples = grouped.get(NEGATIVE_DIR, [])[:]
    rng.shuffle(free_samples)
    target_free = {
        "train": int(round(defect_counts["train"] * free_defect_ratio)),
        "val": int(round(defect_counts["val"] * free_defect_ratio)),
    }
    required_free = target_free["train"] + target_free["val"]
    if required_free > len(free_samples):
        raise ValueError(
            f"Not enough {NEGATIVE_DIR} samples for ratio {free_defect_ratio}: "
            f"need {required_free}, have {len(free_samples)}"
        )

    train_free_end = target_free["train"]
    val_free_end = train_free_end + target_free["val"]
    splits["train"].extend(free_samples[:train_free_end])
    splits["val"].extend(free_samples[train_free_end:val_free_end])

    for split in splits.values():
        rng.shuffle(split)
    return splits


def mask_to_yolo_boxes(
    mask_path: Path,
    image_shape: tuple[int, int],
    class_id: int,
    threshold: int,
    min_area: int,
    merge_mask: bool,
) -> list[str]:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Cannot read mask: {mask_path}")

    img_h, img_w = image_shape
    if mask.shape[:2] != (img_h, img_w):
        raise ValueError(f"Image/mask shape mismatch: {mask_path} mask={mask.shape[:2]} image={(img_h, img_w)}")

    binary = (mask > threshold).astype(np.uint8)
    if binary.sum() == 0:
        return []

    boxes: list[tuple[int, int, int, int]] = []
    if merge_mask:
        ys, xs = np.where(binary > 0)
        boxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    else:
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for label_idx in range(1, n_labels):
            x, y, w, h, area = stats[label_idx]
            if int(area) < min_area:
                continue
            boxes.append((int(x), int(y), int(x + w), int(y + h)))

    lines = []
    for x1, y1, x2, y2 in boxes:
        x1 = max(0, min(x1, img_w))
        x2 = max(0, min(x2, img_w))
        y1 = max(0, min(y1, img_h))
        y2 = max(0, min(y2, img_h))
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        xc = (x1 + x2) / 2.0 / img_w
        yc = (y1 + y2) / 2.0 / img_h
        nw = bw / img_w
        nh = bh / img_h
        lines.append(f"{class_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
    return lines


def write_dataset_yaml(dst_root: Path) -> None:
    names = "\n".join(f"  {idx}: {name.replace('MT_', '').lower()}" for idx, name in enumerate(CLASS_DIRS))
    content = (
        f"path: {dst_root.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "\n"
        "names:\n"
        f"{names}\n"
    )
    (dst_root / "data.yaml").write_text(content, encoding="utf-8")


def convert(args: argparse.Namespace) -> dict:
    src_root = Path(args.src_root)
    dst_root = Path(args.dst_root)
    if args.clean and dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    class_to_id = {name: idx for idx, name in enumerate(CLASS_DIRS)}
    samples = collect_samples(src_root)
    splits = split_samples(
        samples,
        train_ratio=args.train_ratio,
        seed=args.seed,
        free_defect_ratio=args.free_defect_ratio,
    )

    summary = {
        "src_root": str(src_root),
        "dst_root": str(dst_root),
        "threshold": args.threshold,
        "min_area": args.min_area,
        "merge_mask": args.merge_mask,
        "free_defect_ratio": args.free_defect_ratio,
        "classes": {idx: name for name, idx in class_to_id.items()},
        "splits": {},
    }

    used_names: dict[str, int] = {}
    for split, split_samples_ in splits.items():
        split_stats = {"images": 0, "labels": 0, "defect_images": 0, "free_images": 0, "boxes": 0, "empty_labels": 0}
        for img_path, mask_path, cls_name in split_samples_:
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Cannot read image: {img_path}")
            img_h, img_w = img.shape[:2]

            stem = img_path.stem
            out_stem = stem
            if out_stem in used_names:
                used_names[out_stem] += 1
                out_stem = f"{cls_name}_{stem}_{used_names[stem]}"
            else:
                used_names[out_stem] = 0

            dst_img = dst_root / "images" / split / f"{out_stem}{IMAGE_EXT}"
            dst_label = dst_root / "labels" / split / f"{out_stem}.txt"
            link_or_copy(img_path, dst_img, args.file_mode)

            if cls_name == NEGATIVE_DIR:
                lines: list[str] = []
            else:
                lines = mask_to_yolo_boxes(
                    mask_path=mask_path,
                    image_shape=(img_h, img_w),
                    class_id=class_to_id[cls_name],
                    threshold=args.threshold,
                    min_area=args.min_area,
                    merge_mask=args.merge_mask,
                )

            dst_label.parent.mkdir(parents=True, exist_ok=True)
            dst_label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

            split_stats["images"] += 1
            split_stats["labels"] += 1
            if cls_name == NEGATIVE_DIR:
                split_stats["free_images"] += 1
            else:
                split_stats["defect_images"] += 1
            split_stats["boxes"] += len(lines)
            if not lines:
                split_stats["empty_labels"] += 1

        summary["splits"][split] = split_stats

    write_dataset_yaml(dst_root)
    (dst_root / "conversion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Magnetic-tile GT masks to YOLO detection bounding boxes.")
    parser.add_argument("--src-root", default="Magnetic-tile-defect-datasets", help="Original magnetic tile dataset root.")
    parser.add_argument("--dst-root", default="Magnetic-tile-defect-yolo", help="Output YOLO detection dataset root.")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Stratified train split ratio.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for train/val split.")
    parser.add_argument("--threshold", type=int, default=127, help="Mask threshold for white defect pixels.")
    parser.add_argument("--min-area", type=int, default=1, help="Minimum connected-component area in pixels.")
    parser.add_argument(
        "--free-defect-ratio",
        type=float,
        default=0.5,
        help="Target MT_Free:Defect image ratio for each split.",
    )
    parser.add_argument("--merge-mask", action="store_true", help="Use one bbox around all white pixels per mask.")
    parser.add_argument("--file-mode", choices=["hardlink", "symlink", "copy"], default="hardlink")
    parser.add_argument("--clean", action="store_true", help="Remove dst-root before conversion.")
    return parser.parse_args()


if __name__ == "__main__":
    result = convert(parse_args())
    print(json.dumps(result, indent=2))
