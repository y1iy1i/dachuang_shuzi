"""Train YOLOv8s-seg on the re-cleaned dataset_007 at 960 px.

This experiment starts from the official COCO pretrained weights. It keeps the
established 960 px training settings so that the main change is the real-data
expansion and the newly cleaned bubble annotations.
"""

from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "database/dataset_007_morebubble_960_augmented"
DATA = DATASET / "data.yaml"
PRETRAINED = ROOT / "yolov8s-seg.pt"
RUN_NAME = "train_009_morebubble_cleaned_960_yolov8s_seg"
RUN_DIR = ROOT / "experiments" / RUN_NAME


def validate_paths() -> None:
    """Fail early on path mistakes without changing the dataset."""
    if not DATA.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA}")
    if not PRETRAINED.is_file():
        raise FileNotFoundError(f"Pretrained weights not found: {PRETRAINED}")
    if RUN_DIR.exists():
        raise FileExistsError(f"Run directory already exists: {RUN_DIR}")

    for split in ("train", "valid", "test"):
        for kind in ("images", "labels"):
            directory = DATASET / split / kind
            if not directory.is_dir():
                raise FileNotFoundError(f"Dataset directory not found: {directory}")


def main() -> None:
    validate_paths()

    model = YOLO(PRETRAINED)
    model.train(
        data=str(DATA),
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
        project=str(ROOT / "experiments"),
        name=RUN_NAME,
        exist_ok=False,
    )

    best_weights = RUN_DIR / "weights/best.pt"
    YOLO(best_weights).val(
        data=str(DATA),
        split="test",
        imgsz=960,
        batch=6,
        device=0,
        workers=8,
        plots=True,
        project=str(RUN_DIR),
        name="test_evaluation",
        exist_ok=False,
    )


if __name__ == "__main__":
    main()
