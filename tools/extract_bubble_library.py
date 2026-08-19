"""Extract one representative set of real bubble cutouts per source image.

The dataset contains ten augmented variants per training source. This script
selects one representative variant for every source that contains class 0 and
extracts its bubble image patches and exact masks into a reusable library.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "database/dataset_005_960_augmented"
DEFAULT_OUTPUT = ROOT / "synthetic_data/bubble_library_001"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def source_id(stem: str) -> str:
    return stem.split(".rf.")[0]


def read_rows(path: Path) -> list[list[str]]:
    return [line.split() for line in path.read_text().splitlines() if line.strip()]


def bubble_count(label_path: Path) -> int:
    return sum(int(row[0]) == 0 for row in read_rows(label_path))


def image_stats(path: Path) -> tuple[float, float]:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return float(image.mean()), float(cv2.Laplacian(image, cv2.CV_64F).var())


def polygon_mask(row: list[str], width: int, height: int) -> np.ndarray:
    values = np.asarray([float(value) for value in row[1:]], dtype=np.float32)
    points = values.reshape(-1, 2)
    points[:, 0] = np.clip(np.rint(points[:, 0] * width), 0, width - 1)
    points[:, 1] = np.clip(np.rint(points[:, 1] * height), 0, height - 1)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points.astype(np.int32)], 255)
    return mask


def choose_representative(candidates: list[tuple[Path, Path]]) -> tuple[Path, Path]:
    records = []
    for image_path, label_path in candidates:
        mean, sharpness = image_stats(image_path)
        records.append(
            {
                "image": image_path,
                "label": label_path,
                "bubble_count": bubble_count(label_path),
                "mean": mean,
                "sharpness": sharpness,
            }
        )
    max_count = max(record["bubble_count"] for record in records)
    records = [record for record in records if record["bubble_count"] == max_count]
    median_mean = float(np.median([record["mean"] for record in records]))
    records.sort(
        key=lambda record: (
            abs(record["mean"] - median_mean),
            -record["sharpness"],
            record["image"].name,
        )
    )
    return records[0]["image"], records[0]["label"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")

    image_dir = args.dataset / "train/images"
    label_dir = args.dataset / "train/labels"
    groups: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(label_path)
        groups[source_id(image_path.stem)].append((image_path, label_path))

    image_output = args.output / "images"
    mask_output = args.output / "masks"
    preview_output = args.output / "previews"
    for path in (image_output, mask_output, preview_output):
        path.mkdir(parents=True)

    metadata = []
    selected_sources = 0
    bubble_index = 0
    for source, candidates in sorted(groups.items()):
        if not any(bubble_count(label_path) for _, label_path in candidates):
            continue
        image_path, label_path = choose_representative(candidates)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Cannot read image: {image_path}")
        height, width = image.shape[:2]
        selected_sources += 1

        for source_instance, row in enumerate(read_rows(label_path)):
            if int(row[0]) != 0:
                continue
            full_mask = polygon_mask(row, width, height)
            ys, xs = np.where(full_mask > 0)
            if not len(xs):
                continue
            object_width = int(xs.max() - xs.min() + 1)
            object_height = int(ys.max() - ys.min() + 1)
            padding = max(8, round(max(object_width, object_height) * 0.35))
            x1 = max(0, int(xs.min()) - padding)
            y1 = max(0, int(ys.min()) - padding)
            x2 = min(width, int(xs.max()) + padding + 1)
            y2 = min(height, int(ys.max()) + padding + 1)
            patch = image[y1:y2, x1:x2].copy()
            patch_mask = full_mask[y1:y2, x1:x2].copy()
            area = int(np.count_nonzero(patch_mask))
            if area < 8:
                continue

            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            inside = gray[patch_mask > 0]
            ring_mask = cv2.dilate(patch_mask, np.ones((7, 7), np.uint8), iterations=1)
            ring_mask = cv2.subtract(ring_mask, patch_mask)
            ring = gray[ring_mask > 0]
            inside_mean = float(inside.mean())
            ring_mean = float(ring.mean()) if len(ring) else float(gray.mean())
            white_fraction = float(np.mean(inside >= 240))

            bubble_id = f"bubble_{bubble_index:04d}"
            cv2.imwrite(str(image_output / f"{bubble_id}.png"), patch)
            cv2.imwrite(str(mask_output / f"{bubble_id}.png"), patch_mask)

            preview = patch.copy()
            contours, _ = cv2.findContours(
                patch_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(preview, contours, -1, (255, 0, 255), 1)
            cv2.imwrite(str(preview_output / f"{bubble_id}.jpg"), preview)

            metadata.append(
                {
                    "bubble_id": bubble_id,
                    "source_id": source,
                    "source_image": image_path.name,
                    "source_instance": source_instance,
                    "area_px": area,
                    "equivalent_diameter_px": math.sqrt(4.0 * area / math.pi),
                    "width_px": object_width,
                    "height_px": object_height,
                    "inside_mean": inside_mean,
                    "ring_mean": ring_mean,
                    "contrast": inside_mean - ring_mean,
                    "white_fraction": white_fraction,
                }
            )
            bubble_index += 1

    if not metadata:
        raise RuntimeError("No bubbles were extracted")
    with (args.output / "metadata.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=metadata[0].keys())
        writer.writeheader()
        writer.writerows(metadata)
    summary = {
        "dataset": str(args.dataset),
        "training_sources": len(groups),
        "selected_bubble_sources": selected_sources,
        "extracted_bubbles": len(metadata),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
