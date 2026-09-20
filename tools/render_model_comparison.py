"""Render a single side-by-side qualitative comparison for train_006/007/008."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "database/dataset_006_bubble_synthetic_960"
TEST_IMAGES = DATASET / "test/images"
TEST_LABELS = DATASET / "test/labels"
OUTPUT = ROOT / "experiments/model_visual_comparison_006_007_008"

MODELS = {
    "train_006": ROOT / "experiments/train_006_resolution_960_yolov8s_seg/weights/best.pt",
    "train_007": ROOT / "experiments/train_007_bubble_synthetic_960_yolov8s_seg/weights/best.pt",
    "train_008": ROOT / "experiments/train_008_mask_ratio_2_960_yolov8s_seg/weights/best.pt",
}

SAMPLES = [
    "-2026-07-30-13-40-44_png_jpg.rf.d18aaa0154a1c55702f0b6ca9a43fd9a.jpg",
    "-2026-07-30-14-16-07_png_jpg.rf.006f1d626e103ea36a94810af2a24c0a.jpg",
    "-2026-07-30-14-17-15_png_jpg.rf.501caf4ca0c5e4dec4cd41ef2ef39f1f.jpg",
    "-2026-07-30-14-33-35_png_jpg.rf.6044363b5b20fa268849149a3e6bd095.jpg",
]

NAMES = {0: "bubble", 1: "default", 2: "needle", 3: "snake", 4: "weldline"}
COLORS = {
    0: (255, 0, 255),
    1: (0, 140, 255),
    2: (255, 255, 0),
    3: (0, 220, 70),
    4: (0, 220, 255),
}
CONF = 0.10
IOU = 0.70
CELL = 360
HEADER = 76
ROW_LABEL = 176
FOOTER = 112


def polygon_mask(values: list[float], width: int, height: int) -> np.ndarray:
    points = np.asarray(values, dtype=np.float32).reshape(-1, 2)
    points *= np.asarray([width, height], dtype=np.float32)
    points[:, 0] = np.clip(np.rint(points[:, 0]), 0, width - 1)
    points[:, 1] = np.clip(np.rint(points[:, 1]), 0, height - 1)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points.astype(np.int32)], 255)
    return mask


def draw_instance(image: np.ndarray, mask: np.ndarray, class_id: int, text: str) -> None:
    color = np.asarray(COLORS[class_id], dtype=np.float32)
    selected = mask > 0
    image[selected] = np.clip(
        image[selected].astype(np.float32) * 0.72 + color * 0.28, 0, 255
    ).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, COLORS[class_id], 2, cv2.LINE_AA)
    if contours:
        x, y, _, _ = cv2.boundingRect(max(contours, key=cv2.contourArea))
        cv2.putText(
            image, text, (x, max(20, y - 5)), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, COLORS[class_id], 2, cv2.LINE_AA,
        )


def ground_truth(image_path: Path) -> tuple[np.ndarray, int]:
    image = cv2.imread(str(image_path))
    height, width = image.shape[:2]
    bubble_count = 0
    label_path = TEST_LABELS / f"{image_path.stem}.txt"
    for line in label_path.read_text().splitlines():
        fields = line.split()
        class_id = int(fields[0])
        mask = polygon_mask([float(value) for value in fields[1:]], width, height)
        draw_instance(image, mask, class_id, NAMES[class_id])
        bubble_count += class_id == 0
    return image, bubble_count


def prediction_image(image_path: Path, result) -> tuple[np.ndarray, int]:
    image = cv2.imread(str(image_path))
    bubble_count = 0
    if result.masks is None or result.boxes is None:
        return image, bubble_count
    masks = result.masks.data.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    confidences = result.boxes.conf.cpu().numpy()
    for mask, class_id, confidence in zip(masks, classes, confidences, strict=True):
        binary = np.where(mask > 0.5, 255, 0).astype(np.uint8)
        if binary.shape != image.shape[:2]:
            binary = cv2.resize(
                binary, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
            )
        draw_instance(image, binary, int(class_id), f"{NAMES[int(class_id)]} {confidence:.2f}")
        bubble_count += int(class_id) == 0
    return image, bubble_count


def short_name(filename: str) -> str:
    source = filename.split(".rf.")[0]
    return source.removeprefix("-2026-07-30-").replace("_png_jpg", "").replace("_jpg", "")


def place_cell(canvas: np.ndarray, image: np.ndarray, row: int, col: int, count: int) -> None:
    resized = cv2.resize(image, (CELL, CELL), interpolation=cv2.INTER_AREA)
    x = ROW_LABEL + col * CELL
    y = HEADER + row * CELL
    canvas[y : y + CELL, x : x + CELL] = resized
    cv2.rectangle(canvas, (x, y), (x + CELL - 1, y + CELL - 1), (105, 105, 105), 1)
    cv2.putText(
        canvas, f"bubble predictions: {count}" if col else f"GT bubbles: {count}",
        (x + 8, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2,
        cv2.LINE_AA,
    )


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Output already exists: {OUTPUT}")
    paths = [TEST_IMAGES / name for name in SAMPLES]
    missing = [str(path) for path in [*paths, *MODELS.values()] if not path.exists()]
    if missing:
        raise FileNotFoundError(missing)

    predictions = {}
    for model_name, weights in MODELS.items():
        predictions[model_name] = YOLO(weights).predict(
            source=[str(path) for path in paths], imgsz=960, conf=CONF, iou=IOU,
            max_det=300, device=0, retina_masks=True, verbose=False,
        )

    width = ROW_LABEL + 4 * CELL
    height = HEADER + len(paths) * CELL + FOOTER
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    headers = ["Ground truth", "train_006 | real | mask=4", "train_007 | synthetic", "train_008 | mask=2"]
    for col, header in enumerate(headers):
        x = ROW_LABEL + col * CELL
        cv2.putText(
            canvas, header, (x + 12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.68,
            (240, 240, 240), 2, cv2.LINE_AA,
        )

    for row, image_path in enumerate(paths):
        y = HEADER + row * CELL
        cv2.putText(
            canvas, f"Sample {row + 1}", (12, y + 44), cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (245, 245, 245), 2, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, short_name(image_path.name), (12, y + 74), cv2.FONT_HERSHEY_SIMPLEX,
            0.48, (180, 180, 180), 1, cv2.LINE_AA,
        )
        gt, count = ground_truth(image_path)
        place_cell(canvas, gt, row, 0, count)
        for col, model_name in enumerate(MODELS, start=1):
            rendered, count = prediction_image(
                image_path, predictions[model_name][row]
            )
            place_cell(canvas, rendered, row, col, count)

    footer_y = HEADER + len(paths) * CELL
    footer_lines = [
        "Bubble test metrics (full PR curve):",
        "train_006  P 0.591  R 0.310  mAP50 0.277   | conf=0.10: small 4/10, medium 5/10, large 3/9, FP 8",
        "train_007  P 0.517  R 0.379  mAP50 0.309   | conf=0.10: small 3/10, medium 5/10, large 4/9, FP 11",
        "train_008  P 0.616  R 0.310  mAP50 0.342   | conf=0.10: small 3/10, medium 5/10, large 4/9, FP 8",
    ]
    for index, line in enumerate(footer_lines):
        cv2.putText(
            canvas, line, (18, footer_y + 25 + index * 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.52 if index else 0.58, (225, 225, 225), 1 if index else 2,
            cv2.LINE_AA,
        )

    OUTPUT.mkdir(parents=True)
    destination = OUTPUT / "model_comparison_006_007_008.jpg"
    cv2.imwrite(str(destination), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    (OUTPUT / "comparison_config.json").write_text(
        json.dumps(
            {"samples": SAMPLES, "models": {k: str(v) for k, v in MODELS.items()},
             "conf": CONF, "iou": IOU, "imgsz": 960}, indent=2
        ), encoding="utf-8",
    )
    print(destination)


if __name__ == "__main__":
    main()
