"""Train YOLOv8s-seg at 960 px on dataset_006 synthetic-bubble data.

This is a strict data-only comparison with train_006. Model initialization and
all training hyperparameters remain unchanged; only the training dataset adds
80 QA-approved bubble composites. Validation and test are unchanged.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from PIL import Image
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "database/dataset_006_bubble_synthetic_960"
DATA = DATASET / "data.yaml"
BUILD_SUMMARY = DATASET / "build_summary.json"
PRETRAINED = ROOT / "yolov8s-seg.pt"
RUN_NAME = "train_007_bubble_synthetic_960_yolov8s_seg"
RUN_DIR = ROOT / "experiments" / RUN_NAME


def class_counts(label_dir: Path) -> Counter[int]:
    counts: Counter[int] = Counter()
    for label in sorted(label_dir.glob("*.txt")):
        for line_number, line in enumerate(label.read_text().splitlines(), start=1):
            fields = line.split()
            if len(fields) < 7 or (len(fields) - 1) % 2:
                raise RuntimeError(f"{label}:{line_number}: invalid segmentation row")
            class_id = int(fields[0])
            coordinates = [float(value) for value in fields[1:]]
            if class_id not in range(5) or any(
                value < 0.0 or value > 1.0 for value in coordinates
            ):
                raise RuntimeError(
                    f"{label}:{line_number}: class or coordinate out of range"
                )
            counts[class_id] += 1
    return counts


def validate_dataset() -> None:
    if not DATA.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA}")
    if not PRETRAINED.is_file():
        raise FileNotFoundError(f"Pretrained weights not found: {PRETRAINED}")
    if not BUILD_SUMMARY.is_file():
        raise FileNotFoundError(f"Synthetic build summary not found: {BUILD_SUMMARY}")
    if RUN_DIR.exists():
        raise FileExistsError(f"Run directory already exists: {RUN_DIR}")

    summary = json.loads(BUILD_SUMMARY.read_text())
    expected_summary = {
        "selected_synthetic_count": 80,
        "selected_categories": {"small": 40, "white": 20, "medium": 20},
        "valid_test_unchanged": True,
        "additional_augmentation_required": False,
    }
    for key, expected_value in expected_summary.items():
        if summary.get(key) != expected_value:
            raise RuntimeError(
                f"Synthetic build summary mismatch for {key}: "
                f"expected {expected_value!r}, got {summary.get(key)!r}"
            )

    expected = {"train": 660, "valid": 13, "test": 18}
    split_counts: dict[str, Counter[int]] = {}
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for split, expected_count in expected.items():
        image_dir = DATASET / split / "images"
        label_dir = DATASET / split / "labels"
        images = [
            path for path in image_dir.iterdir() if path.suffix.lower() in image_suffixes
        ]
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in label_dir.glob("*.txt")}

        if len(image_stems) != expected_count or len(label_stems) != expected_count:
            raise RuntimeError(
                f"{split}: expected {expected_count} pairs, got "
                f"{len(image_stems)} images and {len(label_stems)} labels"
            )
        if image_stems != label_stems:
            raise RuntimeError(f"{split}: image and label filenames do not match")

        for image_path in images:
            with Image.open(image_path) as image:
                if image.size != (960, 960):
                    raise RuntimeError(
                        f"{image_path}: expected 960x960, got {image.size}"
                    )
                image.verify()
        split_counts[split] = class_counts(label_dir)

    corrected_test_counts = Counter({0: 29, 1: 5, 2: 48, 3: 8, 4: 2})
    if split_counts["test"] != corrected_test_counts:
        raise RuntimeError(
            "dataset_006 test labels do not match the audited corrected test set: "
            f"got {dict(split_counts['test'])}"
        )

    expected_train_counts = Counter({0: 1070, 1: 127, 2: 1632, 3: 277, 4: 234})
    if split_counts["train"] != expected_train_counts:
        raise RuntimeError(
            "dataset_006 train labels do not match the audited synthetic build: "
            f"got {dict(split_counts['train'])}"
        )


def main() -> None:
    validate_dataset()

    model = YOLO(PRETRAINED)
    model.train(
        data=DATA,
        epochs=150,
        patience=40,
        imgsz=960,
        batch=6,
        device=0,
        workers=8,
        cache="ram",
        amp=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        cos_lr=True,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.05,
        degrees=0.0,
        translate=0.02,
        scale=0.05,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=0,
        overlap_mask=True,
        mask_ratio=4,
        seed=42,
        deterministic=True,
        plots=True,
        save=True,
        save_period=10,
        project=ROOT / "experiments",
        name=RUN_NAME,
        exist_ok=False,
    )

    best_weights = RUN_DIR / "weights/best.pt"
    YOLO(best_weights).val(
        data=DATA,
        split="test",
        imgsz=960,
        batch=6,
        device=0,
        workers=8,
        plots=True,
        project=RUN_DIR,
        name="test_evaluation",
        exist_ok=False,
    )


if __name__ == "__main__":
    main()
