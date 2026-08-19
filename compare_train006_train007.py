"""Compare train_006 and train_007 on the same corrected 960 test split.

The script performs evaluation only. It never trains or modifies model weights.
It produces:
1. Standard Ultralytics box/mask metrics over the full PR curve.
2. Bubble recall by fixed ground-truth mask-area bins at conf=0.10.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "database/dataset_006_bubble_synthetic_960"
DATA_YAML = DATASET / "data.yaml"
TEST_IMAGES = DATASET / "test/images"
TEST_LABELS = DATASET / "test/labels"

MODELS = {
    "train_006": ROOT
    / "experiments/train_006_resolution_960_yolov8s_seg/weights/best.pt",
    "train_007": ROOT
    / "experiments/train_007_bubble_synthetic_960_yolov8s_seg/weights/best.pt",
}

OUTPUT_ROOT = ROOT / "experiments/compare_train006_train007_synthetic_test"

# Shared evaluation settings. Standard mAP needs a very low collection threshold
# so that Ultralytics can build the complete PR curve. The deployment-oriented
# size analysis uses the previously selected high-recall threshold of 0.10.
IMGSZ = 960
BATCH = 6
DEVICE = 0
WORKERS = 8
NMS_IOU = 0.70
STANDARD_CONF = 0.001
FIXED_CONF = 0.10
MASK_MATCH_IOU = 0.50
MAX_DET = 300

# Fixed from ordered 960-pixel areas of the 29 corrected test bubble masks:
# 10 small / 10 medium / 9 large.
SMALL_MAX_AREA = 146
MEDIUM_MAX_AREA = 434

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def metric_rows(model_key: str, metric, names: dict[int, str], kind: str) -> list[dict]:
    rows = []
    class_positions = {
        int(class_id): position
        for position, class_id in enumerate(metric.ap_class_index)
    }
    for class_id, class_name in names.items():
        position = class_positions.get(int(class_id))
        if position is None:
            precision = recall = map50 = map50_95 = 0.0
        else:
            precision, recall, map50, map50_95 = metric.class_result(position)
        rows.append(
            {
                "model": model_key,
                "metric_type": kind,
                "class_id": class_id,
                "class_name": class_name,
                "precision": float(precision),
                "recall": float(recall),
                "mAP50": float(map50),
                "mAP50-95": float(map50_95),
            }
        )

    precision, recall, map50, map50_95 = metric.mean_results()
    rows.append(
        {
            "model": model_key,
            "metric_type": kind,
            "class_id": "all",
            "class_name": "all",
            "precision": float(precision),
            "recall": float(recall),
            "mAP50": float(map50),
            "mAP50-95": float(map50_95),
        }
    )
    return rows


def polygon_mask(values: list[float], width: int, height: int) -> np.ndarray:
    points = []
    for index in range(0, len(values), 2):
        x = min(width - 1, max(0, round(values[index] * width)))
        y = min(height - 1, max(0, round(values[index + 1] * height)))
        points.append((x, y))
    image = Image.new("1", (width, height))
    ImageDraw.Draw(image).polygon(points, fill=1)
    return np.asarray(image, dtype=bool)


def load_bubble_masks(label_path: Path, width: int, height: int) -> list[np.ndarray]:
    masks = []
    for line_number, line in enumerate(label_path.read_text().splitlines(), start=1):
        fields = line.split()
        if len(fields) < 7 or (len(fields) - 1) % 2:
            raise RuntimeError(f"Invalid segment row: {label_path}:{line_number}")
        if int(fields[0]) != 0:
            continue
        masks.append(polygon_mask([float(value) for value in fields[1:]], width, height))
    return masks


def resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask.shape == (height, width):
        return mask.astype(bool)
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    image = image.resize((width, height), resample=Image.Resampling.NEAREST)
    return np.asarray(image, dtype=np.uint8) > 0


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    intersection = np.logical_and(first, second).sum()
    union = np.logical_or(first, second).sum()
    return float(intersection / union) if union else 0.0


def area_bin(area: int) -> str:
    if area <= SMALL_MAX_AREA:
        return "small"
    if area <= MEDIUM_MAX_AREA:
        return "medium"
    return "large"


def greedy_matches(iou_matrix: np.ndarray) -> dict[int, int]:
    candidates = [
        (float(iou_matrix[gt_index, pred_index]), gt_index, pred_index)
        for gt_index in range(iou_matrix.shape[0])
        for pred_index in range(iou_matrix.shape[1])
        if iou_matrix[gt_index, pred_index] >= MASK_MATCH_IOU
    ]
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    matches: dict[int, int] = {}
    for _, gt_index, pred_index in sorted(candidates, reverse=True):
        if gt_index in matched_gt or pred_index in matched_pred:
            continue
        matched_gt.add(gt_index)
        matched_pred.add(pred_index)
        matches[gt_index] = pred_index
    return matches


def bubble_size_evaluation(model_key: str, model: YOLO) -> tuple[list[dict], list[dict]]:
    image_paths = sorted(
        path for path in TEST_IMAGES.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    results = model.predict(
        source=[str(path) for path in image_paths],
        imgsz=IMGSZ,
        conf=FIXED_CONF,
        iou=NMS_IOU,
        max_det=MAX_DET,
        device=DEVICE,
        retina_masks=True,
        verbose=False,
    )

    instance_rows = []
    total_predictions = 0
    total_matches = 0

    for image_path, result in zip(image_paths, results, strict=True):
        height, width = result.orig_shape
        gt_masks = load_bubble_masks(TEST_LABELS / f"{image_path.stem}.txt", width, height)

        pred_masks = []
        pred_confidences = []
        if result.masks is not None and result.boxes is not None:
            raw_masks = result.masks.data.cpu().numpy() > 0.5
            classes = result.boxes.cls.cpu().numpy().astype(int)
            confidences = result.boxes.conf.cpu().numpy()
            for index, class_id in enumerate(classes):
                if class_id == 0:
                    pred_masks.append(resize_mask(raw_masks[index], width, height))
                    pred_confidences.append(float(confidences[index]))

        total_predictions += len(pred_masks)
        ious = np.zeros((len(gt_masks), len(pred_masks)), dtype=np.float32)
        for gt_index, gt_mask in enumerate(gt_masks):
            for pred_index, pred_mask in enumerate(pred_masks):
                ious[gt_index, pred_index] = mask_iou(gt_mask, pred_mask)

        matches = greedy_matches(ious)
        total_matches += len(matches)

        for gt_index, gt_mask in enumerate(gt_masks):
            area = int(gt_mask.sum())
            pred_index = matches.get(gt_index)
            best_iou = float(ious[gt_index].max()) if len(pred_masks) else 0.0
            instance_rows.append(
                {
                    "model": model_key,
                    "image": image_path.name,
                    "gt_bubble_index": gt_index,
                    "area_px": area,
                    "equivalent_diameter_px": math.sqrt(4.0 * area / math.pi),
                    "size_bin": area_bin(area),
                    "matched": pred_index is not None,
                    "matched_iou": (
                        float(ious[gt_index, pred_index]) if pred_index is not None else 0.0
                    ),
                    "best_prediction_iou": best_iou,
                    "matched_confidence": (
                        pred_confidences[pred_index] if pred_index is not None else ""
                    ),
                }
            )

    summary_rows = []
    for size in ("small", "medium", "large", "all"):
        selected = (
            instance_rows
            if size == "all"
            else [row for row in instance_rows if row["size_bin"] == size]
        )
        true_positives = sum(bool(row["matched"]) for row in selected)
        gt_count = len(selected)
        false_negatives = gt_count - true_positives
        row = {
            "model": model_key,
            "size_bin": size,
            "gt_count": gt_count,
            "true_positives": true_positives,
            "false_negatives": false_negatives,
            "recall": true_positives / gt_count if gt_count else 0.0,
            "conf": FIXED_CONF,
            "mask_match_iou": MASK_MATCH_IOU,
        }
        if size == "all":
            false_positives = total_predictions - total_matches
            row.update(
                {
                    "predictions": total_predictions,
                    "false_positives": false_positives,
                    "precision": (
                        total_matches / total_predictions if total_predictions else 0.0
                    ),
                }
            )
        else:
            row.update({"predictions": "", "false_positives": "", "precision": ""})
        summary_rows.append(row)

    return instance_rows, summary_rows


def main() -> None:
    required = [DATA_YAML, TEST_IMAGES, TEST_LABELS, *MODELS.values()]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required paths: {missing}")
    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_ROOT}. Archive or rename it first."
        )
    OUTPUT_ROOT.mkdir(parents=True)

    config = {
        "dataset": str(DATA_YAML),
        "models": {key: str(path) for key, path in MODELS.items()},
        "imgsz": IMGSZ,
        "batch": BATCH,
        "device": DEVICE,
        "workers": WORKERS,
        "nms_iou": NMS_IOU,
        "standard_conf": STANDARD_CONF,
        "fixed_conf": FIXED_CONF,
        "mask_match_iou": MASK_MATCH_IOU,
        "max_det": MAX_DET,
        "bubble_area_bins_px": {
            "small": f"<= {SMALL_MAX_AREA}",
            "medium": f"{SMALL_MAX_AREA + 1}..{MEDIUM_MAX_AREA}",
            "large": f">= {MEDIUM_MAX_AREA + 1}",
        },
    }
    (OUTPUT_ROOT / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    standard_rows = []
    bubble_instance_rows = []
    bubble_summary_rows = []

    for model_key, weights in MODELS.items():
        print(f"\n=== Evaluating {model_key}: {weights} ===")
        model = YOLO(weights)
        metrics = model.val(
            data=DATA_YAML,
            split="test",
            imgsz=IMGSZ,
            batch=BATCH,
            device=DEVICE,
            workers=WORKERS,
            conf=STANDARD_CONF,
            iou=NMS_IOU,
            max_det=MAX_DET,
            plots=True,
            project=OUTPUT_ROOT,
            name=f"{model_key}_standard",
            exist_ok=False,
            verbose=True,
        )
        standard_rows.extend(metric_rows(model_key, metrics.box, model.names, "box"))
        standard_rows.extend(metric_rows(model_key, metrics.seg, model.names, "mask"))

        instances, summary = bubble_size_evaluation(model_key, model)
        bubble_instance_rows.extend(instances)
        bubble_summary_rows.extend(summary)

    write_csv(OUTPUT_ROOT / "standard_metrics_by_class.csv", standard_rows)
    write_csv(OUTPUT_ROOT / "bubble_instances.csv", bubble_instance_rows)
    write_csv(OUTPUT_ROOT / "bubble_size_summary.csv", bubble_summary_rows)

    comparison = {
        "config": config,
        "standard_metrics": standard_rows,
        "bubble_size_summary": bubble_summary_rows,
    }
    (OUTPUT_ROOT / "comparison_summary.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved comparison to: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
