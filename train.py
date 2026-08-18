from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


def main() -> None:
    model = YOLO(ROOT / "yolov8s-seg.pt")
    model.train(
        data=ROOT / "data.yaml",
        epochs=100,
        imgsz=640,
        batch=8,
        device=0,
        workers=4,
        amp=True,
        project=ROOT / "runs",
        name="zy_yolov8s_seg",
        exist_ok=True,
        patience=30,
        seed=42,
        plots=True,
    )


if __name__ == "__main__":
    main()
