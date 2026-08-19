"""Build a new YOLO-seg dataset from QA-approved bubble composites.

The base dataset is never modified. Validation and test are copied unchanged.
Only synthetic samples that pass label, local-contrast and image-change checks
are appended to the training split.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def polygon_mask(label_line: str, width: int, height: int) -> np.ndarray:
    row = label_line.split()
    if int(row[0]) != 0:
        raise ValueError("The appended label is not class 0 (bubble)")
    values = np.asarray([float(value) for value in row[1:]], dtype=np.float32)
    if len(values) < 6 or len(values) % 2:
        raise ValueError("Invalid segmentation polygon")
    if np.any(values < 0) or np.any(values > 1):
        raise ValueError("Segmentation coordinate outside [0, 1]")
    points = values.reshape(-1, 2)
    points *= np.asarray([width, height], dtype=np.float32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 255)
    return mask


def assess(batch: Path, base: Path, batch_index: int) -> list[dict]:
    results = []
    with (batch / "manifest.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for item_index, row in enumerate(rows):
        image_path = batch / "images" / row["output_image"]
        label_path = batch / "labels" / f"{image_path.stem}.txt"
        background_path = base / "train/images" / row["background_image"]
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        background = cv2.imread(str(background_path), cv2.IMREAD_GRAYSCALE)
        if image is None or background is None or image.shape != background.shape:
            raise RuntimeError(f"Invalid image pair: {image_path}")
        lines = [line for line in label_path.read_text().splitlines() if line.strip()]
        if len(lines) != int(row["original_label_count"]) + 1:
            raise RuntimeError(f"Unexpected label count: {label_path}")
        mask = polygon_mask(lines[-1], image.shape[1], image.shape[0])
        ring = cv2.subtract(
            cv2.dilate(mask, np.ones((7, 7), dtype=np.uint8)), mask
        )
        local_contrast = float(
            abs(np.mean(image[mask > 0]) - np.mean(image[ring > 0]))
        )
        mean_change = float(np.mean(cv2.absdiff(image, background)[mask > 0]))
        accepted = local_contrast >= 20.0 and mean_change >= 15.0
        results.append(
            {
                **row,
                "batch": batch.name,
                "batch_index": batch_index,
                "item_index": item_index,
                "image_path": str(image_path),
                "label_path": str(label_path),
                "local_contrast": round(local_contrast, 4),
                "mean_change": round(mean_change, 4),
                "qa_status": "accept" if accepted else "reject",
                "qa_reason": "" if accepted else "low_local_contrast",
            }
        )
    return results


def count_split(path: Path) -> tuple[int, int]:
    images = [p for p in (path / "images").iterdir() if p.is_file()]
    labels = list((path / "labels").glob("*.txt"))
    return len(images), len(labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base", type=Path,
        default=ROOT / "database/dataset_005_960_augmented",
    )
    parser.add_argument("--batches", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "database/dataset_006_bubble_synthetic_960",
    )
    parser.add_argument("--target", type=int, default=80)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    assessed = []
    for batch_index, batch in enumerate(args.batches):
        assessed.extend(assess(batch, args.base, batch_index))
    accepted = [row for row in assessed if row["qa_status"] == "accept"]
    if len(accepted) < args.target:
        raise RuntimeError(
            f"Only {len(accepted)} samples passed QA; need {args.target}. "
            "Generate another batch before building."
        )

    # Round-robin by category keeps the selected set from being dominated by
    # small bubbles merely because they are more frequent in each pilot batch.
    selected = []
    queues = {
        category: [row for row in accepted if row["category"] == category]
        for category in ("small", "white", "medium")
    }
    targets = {"small": args.target // 2, "white": args.target // 4}
    targets["medium"] = args.target - targets["small"] - targets["white"]
    for category, count in targets.items():
        if len(queues[category]) < count:
            raise RuntimeError(
                f"Only {len(queues[category])} accepted {category} samples; need {count}"
            )
        selected.extend(queues[category][:count])

    shutil.copytree(args.base, args.output)
    for cache in args.output.rglob("labels.cache"):
        cache.unlink()

    output_images = args.output / "train/images"
    output_labels = args.output / "train/labels"
    for sequence, row in enumerate(selected):
        source_image = Path(row["image_path"])
        source_label = Path(row["label_path"])
        stem = (
            f"synthetic_bubble_{sequence:03d}_"
            f"b{int(row['batch_index']):02d}_{int(row['item_index']):03d}"
        )
        destination_image = output_images / f"{stem}{source_image.suffix.lower()}"
        destination_label = output_labels / f"{stem}.txt"
        shutil.copy2(source_image, destination_image)
        shutil.copy2(source_label, destination_label)
        row["dataset_image"] = destination_image.name
        row["dataset_label"] = destination_label.name

    fields = list(selected[0].keys())
    with (args.output / "synthetic_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)

    split_counts = {
        split: dict(zip(("images", "labels"), count_split(args.output / split)))
        for split in ("train", "valid", "test")
    }
    summary = {
        "base_dataset": str(args.base),
        "output_dataset": str(args.output),
        "candidate_batches": [str(path) for path in args.batches],
        "candidate_count": len(assessed),
        "qa_accepted_count": len(accepted),
        "qa_rejected_count": len(assessed) - len(accepted),
        "selected_synthetic_count": len(selected),
        "selected_categories": dict(Counter(row["category"] for row in selected)),
        "unique_background_sources": len(
            {row["background_source"] for row in selected}
        ),
        "unique_donor_sources": len({row["donor_source"] for row in selected}),
        "qa_thresholds": {"local_contrast_min": 20.0, "mean_change_min": 15.0},
        "split_counts": split_counts,
        "valid_test_unchanged": True,
        "additional_augmentation_required": False,
    }
    (args.output / "build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output / "SYNTHETIC_DATASET.md").write_text(
        "# dataset_006_bubble_synthetic_960\n\n"
        "Derived from dataset_005_960_augmented. The base dataset was copied, "
        "and QA-approved real-bubble composites were appended only to train.\n\n"
        "- valid and test are byte-for-byte copies of dataset_005\n"
        "- synthetic images must not be augmented again in Roboflow\n"
        "- stale Ultralytics labels.cache files were removed\n"
        "- see synthetic_manifest.csv and build_summary.json for provenance\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
