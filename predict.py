import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLOv8-seg defect inference and save annotated images."
    )
    parser.add_argument("source", help="Image, directory, video, or camera index")
    parser.add_argument(
        "--model",
        default=str(ROOT / "runs/zy_yolov8s_seg/weights/best.pt"),
        help="Model weights path",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    model.predict(
        source=args.source,
        imgsz=640,
        conf=args.conf,
        device=0,
        save=True,
        save_txt=True,
        save_conf=True,
        project=ROOT / "outputs",
        name="predict",
        exist_ok=True,
        boxes=True,
    )


if __name__ == "__main__":
    main()
