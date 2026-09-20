"""Render target-bubble crops for train_006/007/008 qualitative comparison."""

from __future__ import annotations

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
TARGETS = [
    ("-2026-07-30-13-40-44_png_jpg.rf.d18aaa0154a1c55702f0b6ca9a43fd9a.jpg", 3, "medium", 164),
    ("-2026-07-30-14-16-07_png_jpg.rf.006f1d626e103ea36a94810af2a24c0a.jpg", 2, "medium", 266),
    ("-2026-07-30-14-17-15_png_jpg.rf.501caf4ca0c5e4dec4cd41ef2ef39f1f.jpg", 1, "small", 77),
    ("-2026-07-30-14-33-35_png_jpg.rf.6044363b5b20fa268849149a3e6bd095.jpg", 0, "large", 519),
]
CONF = 0.10
IOU = 0.70
CELL = 360
HEADER = 88
ROW_LABEL = 196
FOOTER = 102
GT_COLOR = (70, 220, 70)
PRED_COLOR = (255, 0, 255)


def polygon_mask(values: list[float], width: int, height: int) -> np.ndarray:
    points = np.asarray(values, dtype=np.float32).reshape(-1, 2)
    points *= np.asarray([width, height], dtype=np.float32)
    points[:, 0] = np.clip(np.rint(points[:, 0]), 0, width - 1)
    points[:, 1] = np.clip(np.rint(points[:, 1]), 0, height - 1)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points.astype(np.int32)], 255)
    return mask


def load_gt_bubbles(label_path: Path, width: int, height: int) -> list[np.ndarray]:
    masks = []
    for line in label_path.read_text().splitlines():
        fields = line.split()
        if int(fields[0]) == 0:
            masks.append(polygon_mask([float(v) for v in fields[1:]], width, height))
    return masks


def square_crop(mask: np.ndarray, minimum_side: int = 210) -> tuple[int, int, int, int]:
    points = cv2.findNonZero(mask)
    x, y, w, h = cv2.boundingRect(points)
    side = max(minimum_side, w + 170, h + 170)
    center_x, center_y = x + w // 2, y + h // 2
    x1 = max(0, min(mask.shape[1] - side, center_x - side // 2))
    y1 = max(0, min(mask.shape[0] - side, center_y - side // 2))
    return x1, y1, x1 + side, y1 + side


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a > 0, b > 0).sum()
    return float(np.logical_and(a > 0, b > 0).sum() / union) if union else 0.0


def tint(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
    chosen = mask > 0
    image[chosen] = np.clip(
        image[chosen].astype(np.float32) * (1 - alpha)
        + np.asarray(color, dtype=np.float32) * alpha,
        0, 255,
    ).astype(np.uint8)


def contour(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], width: int) -> None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, color, width, cv2.LINE_AA)


def result_bubbles(result, shape: tuple[int, int]) -> list[tuple[np.ndarray, float]]:
    bubbles = []
    if result.masks is None or result.boxes is None:
        return bubbles
    masks = result.masks.data.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    confidences = result.boxes.conf.cpu().numpy()
    for mask, class_id, confidence in zip(masks, classes, confidences, strict=True):
        if int(class_id) != 0:
            continue
        binary = np.where(mask > 0.5, 255, 0).astype(np.uint8)
        if binary.shape != shape:
            binary = cv2.resize(binary, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        bubbles.append((binary, float(confidence)))
    return bubbles


def cell_base(image: np.ndarray, crop: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = crop
    return cv2.resize(image[y1:y2, x1:x2], (CELL, CELL), interpolation=cv2.INTER_CUBIC)


def crop_mask(mask: np.ndarray, crop: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = crop
    return cv2.resize(mask[y1:y2, x1:x2], (CELL, CELL), interpolation=cv2.INTER_NEAREST)


def put_status(image: np.ndarray, text: str, good: bool) -> None:
    color = (80, 230, 80) if good else (80, 80, 255)
    cv2.rectangle(image, (0, 0), (CELL, 34), (20, 20, 20), -1)
    cv2.putText(image, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)


def main() -> None:
    image_paths = [TEST_IMAGES / item[0] for item in TARGETS]
    predictions = {
        name: YOLO(weights).predict(
            source=[str(path) for path in image_paths], imgsz=960, conf=CONF, iou=IOU,
            max_det=300, device=0, retina_masks=True, verbose=False,
        )
        for name, weights in MODELS.items()
    }
    width = ROW_LABEL + 4 * CELL
    height = HEADER + len(TARGETS) * CELL + FOOTER
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    headers = ["Target ground truth", "train_006 | mask=4", "train_007 | synthetic", "train_008 | mask=2"]
    for col, title in enumerate(headers):
        cv2.putText(
            canvas, title, (ROW_LABEL + col * CELL + 12, 45),
            cv2.FONT_HERSHEY_SIMPLEX, 0.67, (240, 240, 240), 2, cv2.LINE_AA,
        )
    cv2.putText(
        canvas, "green = GT target", (ROW_LABEL + 10, 73), cv2.FONT_HERSHEY_SIMPLEX,
        0.48, GT_COLOR, 1, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, "magenta = prediction", (ROW_LABEL + 190, 73), cv2.FONT_HERSHEY_SIMPLEX,
        0.48, PRED_COLOR, 1, cv2.LINE_AA,
    )

    for row, ((filename, bubble_index, size, area), image_path) in enumerate(zip(TARGETS, image_paths, strict=True)):
        image = cv2.imread(str(image_path))
        gt = load_gt_bubbles(TEST_LABELS / f"{image_path.stem}.txt", image.shape[1], image.shape[0])[bubble_index]
        crop = square_crop(gt)
        y = HEADER + row * CELL
        cv2.putText(canvas, f"Target {row + 1}", (12, y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"{size} | area {area}px", (12, y + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (190, 190, 190), 1, cv2.LINE_AA)
        short = filename.split(".rf.")[0].removeprefix("-2026-07-30-").replace("_png_jpg", "")
        cv2.putText(canvas, short, (12, y + 105), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 160, 160), 1, cv2.LINE_AA)

        gt_cell = cell_base(image, crop)
        gt_crop = crop_mask(gt, crop)
        tint(gt_cell, gt_crop, GT_COLOR, 0.32)
        contour(gt_cell, gt_crop, GT_COLOR, 3)
        put_status(gt_cell, "annotated target", True)
        canvas[y:y + CELL, ROW_LABEL:ROW_LABEL + CELL] = gt_cell

        for col, model_name in enumerate(MODELS, start=1):
            rendered = cell_base(image, crop)
            contour(rendered, gt_crop, GT_COLOR, 2)
            bubbles = result_bubbles(predictions[model_name][row], image.shape[:2])
            scores = [(mask_iou(gt, mask), confidence, mask) for mask, confidence in bubbles]
            best_iou, best_conf = (0.0, 0.0)
            if scores:
                best_iou, best_conf, _ = max(scores, key=lambda item: item[0])
            for _, confidence, mask in scores:
                pred_crop = crop_mask(mask, crop)
                if np.any(pred_crop):
                    tint(rendered, pred_crop, PRED_COLOR, 0.30)
                    contour(rendered, pred_crop, PRED_COLOR, 3)
            matched = best_iou >= 0.50
            status = f"MATCH IoU {best_iou:.2f} conf {best_conf:.2f}" if matched else f"MISS best IoU {best_iou:.2f}"
            put_status(rendered, status, matched)
            x = ROW_LABEL + col * CELL
            canvas[y:y + CELL, x:x + CELL] = rendered
            cv2.rectangle(canvas, (x, y), (x + CELL - 1, y + CELL - 1), (100, 100, 100), 1)

    footer_y = HEADER + len(TARGETS) * CELL
    footer = [
        "Four instances where model behavior changed at conf=0.10 and Mask IoU=0.50.",
        "train_006 -> train_007/008: medium target 1 gained, medium target 2 lost, small target 3 lost, large target 4 gained.",
        "Fixed-threshold total remains 12/29 bubbles; FP: train_006 8, train_007 11, train_008 8.",
    ]
    for i, line in enumerate(footer):
        cv2.putText(canvas, line, (18, footer_y + 27 + i * 27), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (225, 225, 225), 1, cv2.LINE_AA)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    destination = OUTPUT / "bubble_instance_comparison_006_007_008.jpg"
    cv2.imwrite(str(destination), canvas, [cv2.IMWRITE_JPEG_QUALITY, 91])
    print(destination)


if __name__ == "__main__":
    main()
