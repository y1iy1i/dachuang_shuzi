"""第一次优化训练：先训练并验证，结束后才在固定测试集上评估一次。"""

from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "database/dataset_003_optimization_augmented/data.yaml"
PRETRAINED = ROOT / "yolov8s-seg.pt"
RUN_NAME = "train_004_optimization_01_yolov8s_seg"


def main() -> None:
    # 从官方 COCO 预训练权重开始，不能从旧 best.pt 续训，避免验证数据泄漏。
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
        # Roboflow 已做 10 倍增强；在线阶段只保留很轻的扰动。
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

    # 测试集不参与训练、早停或调参；训练结束后只评估最佳权重一次。
    best_weights = ROOT / "experiments" / RUN_NAME / "weights/best.pt"
    best_model = YOLO(best_weights)
    best_model.val(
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
