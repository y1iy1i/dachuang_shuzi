"""Train YOLOv8-seg on the corrected-label augmented dataset.

This is a controlled comparison with train_004: model, seed and hyperparameters
stay fixed so that changes can be attributed to the corrected annotations.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "database/dataset_004_cleaned-dataset_augmented"
DATA = DATASET / "data.yaml"
PRETRAINED = ROOT / "yolov8s-seg.pt"
RUN_NAME = "train_005_cleaned_data_yolov8s_seg"


def class_counts(label_dir: Path) -> Counter[int]:
    """Count instances by class while validating YOLO segmentation rows."""
    counts: Counter[int] = Counter()
    for label in sorted(label_dir.glob("*.txt")):
        for line_number, line in enumerate(label.read_text().splitlines(), start=1):
            fields = line.split()
            if len(fields) < 7 or (len(fields) - 1) % 2:
                raise RuntimeError(
                    f"{label}:{line_number}: invalid segmentation row"
                )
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
    expected = {"train": 580, "valid": 13, "test": 18}
    split_counts: dict[str, Counter[int]] = {}
    for split, expected_count in expected.items():
        image_dir = DATASET / split / "images"
        label_dir = DATASET / split / "labels"
        image_stems = {
            path.stem
            for path in image_dir.iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        }
        label_stems = {path.stem for path in label_dir.glob("*.txt")}
        if len(image_stems) != expected_count or len(label_stems) != expected_count:
            raise RuntimeError(
                f"{split}: expected {expected_count} image/label pairs, got "
                f"{len(image_stems)} images and {len(label_stems)} labels"
            )
        if image_stems != label_stems:
            raise RuntimeError(f"{split}: image and label filenames do not match")
        split_counts[split] = class_counts(label_dir)

    # The corrected fixed test set contains 29 bubble, 5 default, 48 needle,
    # 8 snake and 2 weldline instances. The old test set had 31/2/35/8/2.
    # Checking semantic counts is robust to Roboflow changing the .rf hash in
    # exported filenames, unlike a byte/tree digest comparison.
    corrected_test_counts = Counter({0: 29, 1: 5, 2: 48, 3: 8, 4: 2})
    if split_counts["test"] != corrected_test_counts:
        raise RuntimeError(
            "dataset_004 test labels do not match the audited corrected test set: "
            f"got {dict(split_counts['test'])}"
        )


def main() -> None:
    validate_dataset()

    # Always start from the same official COCO weights as train_004. Starting from
    # train_004/best.pt would confound the effect of the corrected annotations.
    model = YOLO(PRETRAINED)
    model.train(
        data=DATA,
        epochs=150,
        patience=40,
        imgsz=640,
        batch=16,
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
        # Roboflow already created ten augmented variants per training source.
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

    # Keep the fixed test set out of training and early stopping. Evaluate once,
    # after training, using only the selected best checkpoint.
    best_weights = ROOT / "experiments" / RUN_NAME / "weights/best.pt"
    YOLO(best_weights).val(
        data=DATA,
        split="test",
        imgsz=640,
        batch=16,
        device=0,
        workers=8,
        plots=True,
        project=ROOT / "experiments" / RUN_NAME,
        name="test_evaluation",
        exist_ok=False,
    )


if __name__ == "__main__":
    main()
