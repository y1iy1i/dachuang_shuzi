"""Evaluate train_005 best.pt once on the fixed corrected test split.

This script performs validation only. It does not train or modify weights.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "database/dataset_004_cleaned-dataset_augmented/data.yaml"
WEIGHTS = (
    ROOT
    / "experiments/train_005_cleaned_data_yolov8s_seg/weights/best.pt"
)
RUN_ROOT = ROOT / "experiments/train_005_cleaned_data_yolov8s_seg"
RUN_NAME = "test_evaluation_recheck"


def metric_rows(metric, names: dict[int, str], metric_type: str) -> list[dict]:
    rows = []
    for class_id, class_name in names.items():
        precision, recall, map50, map50_95 = metric.class_result(class_id)
        rows.append(
            {
                "metric_type": metric_type,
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
            "metric_type": metric_type,
            "class_id": "all",
            "class_name": "all",
            "precision": float(precision),
            "recall": float(recall),
            "mAP50": float(map50),
            "mAP50-95": float(map50_95),
        }
    )
    return rows


def main() -> None:
    if not DATA.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA}")
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Weights not found: {WEIGHTS}")

    output_dir = RUN_ROOT / RUN_NAME
    if output_dir.exists():
        raise FileExistsError(
            f"Output already exists: {output_dir}. Rename or archive it first."
        )

    model = YOLO(WEIGHTS)
    metrics = model.val(
        data=DATA,
        split="test",
        imgsz=640,
        batch=16,
        device=0,
        workers=8,
        iou=0.7,
        max_det=300,
        plots=True,
        project=RUN_ROOT,
        name=RUN_NAME,
        exist_ok=False,
        verbose=True,
    )

    rows = metric_rows(metrics.box, model.names, "box")
    rows.extend(metric_rows(metrics.seg, model.names, "mask"))

    csv_path = output_dir / "metrics_by_class.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_dir / "metrics_by_class.json"
    json_path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Saved exact metrics to: {csv_path}")
    print(f"Saved exact metrics to: {json_path}")


if __name__ == "__main__":
    main()
