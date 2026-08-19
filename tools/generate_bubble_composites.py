"""Generate deterministic pilot bubble composites with exact YOLO masks.

Only train images are used. Each pilot image uses a unique source that has no
bubble annotations in any of its ten augmented variants. Existing labels are
preserved and one real bubble cutout is blended into the plastic-part region.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "database/dataset_005_960_augmented"
DEFAULT_LIBRARY = ROOT / "synthetic_data/bubble_library_001"
DEFAULT_OUTPUT = ROOT / "synthetic_data/bubble_pilot_001"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def source_id(stem: str) -> str:
    return stem.split(".rf.")[0]


def read_rows(path: Path) -> list[list[str]]:
    return [line.split() for line in path.read_text().splitlines() if line.strip()]


def has_bubble(label_path: Path) -> bool:
    return any(int(row[0]) == 0 for row in read_rows(label_path))


def image_stats(path: Path) -> tuple[float, float]:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return float(gray.mean()), float(cv2.Laplacian(gray, cv2.CV_64F).var())


def choose_representative(candidates: list[tuple[Path, Path]]) -> tuple[Path, Path]:
    stats = []
    for image_path, label_path in candidates:
        mean, sharpness = image_stats(image_path)
        stats.append((image_path, label_path, mean, sharpness))
    median_mean = float(np.median([item[2] for item in stats]))
    stats.sort(key=lambda item: (abs(item[2] - median_mean), -item[3], item[0].name))
    return stats[0][0], stats[0][1]


def polygon_mask(row: list[str], width: int, height: int) -> np.ndarray:
    values = np.asarray([float(value) for value in row[1:]], dtype=np.float32)
    points = values.reshape(-1, 2)
    points[:, 0] = np.clip(np.rint(points[:, 0] * width), 0, width - 1)
    points[:, 1] = np.clip(np.rint(points[:, 1] * height), 0, height - 1)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points.astype(np.int32)], 255)
    return mask


def existing_label_mask(rows: list[list[str]], width: int, height: int) -> np.ndarray:
    result = np.zeros((height, width), dtype=np.uint8)
    for row in rows:
        result = cv2.bitwise_or(result, polygon_mask(row, width, height))
    return result


def plastic_region(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, bright = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(
        bright, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8), iterations=2
    )
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(bright)
    if count <= 1:
        raise RuntimeError("Could not find plastic-part region")
    height, width = gray.shape
    candidates = []
    for component_id in range(1, count):
        component = labels == component_id
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if area < 0.03 * width * height:
            continue
        touches_border = bool(
            component[0].any()
            or component[-1].any()
            or component[:, 0].any()
            or component[:, -1].any()
        )
        center_x, center_y = centroids[component_id]
        center_distance = math.hypot(center_x - width / 2, center_y - height / 2)
        candidates.append((touches_border, center_distance, -area, component_id))
    if not candidates:
        raise RuntimeError("Could not find a sufficiently large plastic-part region")
    # Exterior illumination commonly forms a larger bright component touching an
    # image border. Prefer an interior component nearest the image center.
    candidates.sort()
    selected = candidates[0][3]
    component = np.where(labels == selected, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    region = np.zeros_like(component)
    cv2.fillConvexPoly(region, hull, 255)
    region[gray < 12] = 0
    # Acquisition is fixed and the molded part is centered. A conservative
    # central prior rejects bright table/background regions at the image sides.
    central_prior = np.zeros_like(region)
    cv2.rectangle(
        central_prior,
        (round(width * 0.18), round(height * 0.14)),
        (round(width * 0.82), round(height * 0.86)),
        255,
        thickness=-1,
    )
    region = cv2.bitwise_and(region, central_prior)
    region = cv2.erode(region, np.ones((15, 15), np.uint8), iterations=1)
    return region


def rotate_scale(
    patch: np.ndarray, mask: np.ndarray, angle: float, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    height, width = mask.shape
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    cosine = abs(matrix[0, 0])
    sine = abs(matrix[0, 1])
    new_width = max(1, int(height * sine + width * cosine))
    new_height = max(1, int(height * cosine + width * sine))
    matrix[0, 2] += new_width / 2.0 - center[0]
    matrix[1, 2] += new_height / 2.0 - center[1]
    transformed_patch = cv2.warpAffine(
        patch, matrix, (new_width, new_height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    transformed_mask = cv2.warpAffine(
        mask, matrix, (new_width, new_height), flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    transformed_mask = np.where(transformed_mask >= 128, 255, 0).astype(np.uint8)
    return transformed_patch, transformed_mask


def mask_to_yolo(mask: np.ndarray) -> str:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("Generated mask has no contour")
    contour = max(contours, key=cv2.contourArea)
    epsilon = max(0.5, 0.003 * cv2.arcLength(contour, True))
    contour = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(contour) < 3:
        raise RuntimeError("Generated contour has fewer than three points")
    height, width = mask.shape
    coordinates = []
    for x, y in contour:
        coordinates.extend((x / width, y / height))
    return "0 " + " ".join(f"{value:.6f}" for value in coordinates)


def read_library(path: Path) -> list[dict]:
    with (path / "metadata.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in (
            "area_px", "equivalent_diameter_px", "inside_mean", "white_fraction"
        ):
            row[key] = float(row[key])
    return rows


def donor_groups(rows: list[dict]) -> dict[str, list[dict]]:
    by_area = sorted(rows, key=lambda row: row["area_px"])
    third = max(1, len(by_area) // 3)
    small = by_area[:third]
    medium = by_area[third : 2 * third]
    white = sorted(rows, key=lambda row: (row["white_fraction"], row["inside_mean"]), reverse=True)[:max(8, third)]
    return {"small": small, "medium": medium, "white": white}


def category_schedule(count: int) -> list[str]:
    if count == 20:
        return ["small"] * 10 + ["white"] * 5 + ["medium"] * 5
    small = round(count * 0.5)
    white = round(count * 0.25)
    return ["small"] * small + ["white"] * white + ["medium"] * (count - small - white)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    rng = random.Random(args.seed)

    image_dir = args.dataset / "train/images"
    label_dir = args.dataset / "train/labels"
    groups: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        groups[source_id(image_path.stem)].append((image_path, label_path))

    background_sources = []
    for source, candidates in sorted(groups.items()):
        if any(has_bubble(label_path) for _, label_path in candidates):
            continue
        background_sources.append((source, *choose_representative(candidates)))
    if len(background_sources) < args.count:
        raise RuntimeError(
            f"Need {args.count} unique no-bubble sources, found {len(background_sources)}"
        )
    rng.shuffle(background_sources)
    background_sources = background_sources[: args.count]

    donors = donor_groups(read_library(args.library))
    for group in donors.values():
        rng.shuffle(group)
    schedules = category_schedule(args.count)
    rng.shuffle(schedules)
    donor_offsets = defaultdict(int)

    output_images = args.output / "images"
    output_labels = args.output / "labels"
    output_previews = args.output / "previews"
    for path in (output_images, output_labels, output_previews):
        path.mkdir(parents=True)

    manifest = []
    for output_index, ((background_source, image_path, label_path), category) in enumerate(
        zip(background_sources, schedules, strict=True)
    ):
        group = donors[category]
        donor = group[donor_offsets[category] % len(group)]
        donor_offsets[category] += 1
        donor_id = donor["bubble_id"]
        donor_patch = cv2.imread(str(args.library / "images" / f"{donor_id}.png"))
        donor_mask = cv2.imread(
            str(args.library / "masks" / f"{donor_id}.png"), cv2.IMREAD_GRAYSCALE
        )
        background = cv2.imread(str(image_path))
        if donor_patch is None or donor_mask is None or background is None:
            raise RuntimeError("Failed to read donor or background")

        if category == "small":
            scale = rng.uniform(0.75, 1.00)
        elif category == "white":
            scale = rng.uniform(0.90, 1.15)
        else:
            scale = rng.uniform(0.90, 1.20)
        angle = rng.uniform(-15.0, 15.0)
        # Keep the donor visible without creating a hard, sticker-like edge.
        opacity = rng.uniform(0.70, 0.86)
        patch, mask = rotate_scale(donor_patch, donor_mask, angle, scale)

        height, width = background.shape[:2]
        rows = read_rows(label_path)
        occupied = existing_label_mask(rows, width, height)
        occupied = cv2.dilate(occupied, np.ones((19, 19), np.uint8), iterations=1)
        allowed = plastic_region(background)
        patch_height, patch_width = mask.shape
        margin = int(math.ceil(math.hypot(patch_width, patch_height) / 2.0)) + 4
        distance = cv2.distanceTransform(allowed, cv2.DIST_L2, 5)
        candidates_yx = np.argwhere(distance >= margin)
        if not len(candidates_yx):
            raise RuntimeError(f"No legal placement region in {image_path}")

        expanded = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
        ring = cv2.subtract(expanded, mask)
        donor_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        donor_ring_mean = (
            float(np.median(donor_gray[ring > 0]))
            if np.any(ring > 0)
            else float(donor["ring_mean"])
        )

        # Prefer locations whose local brightness already resembles the donor's
        # original surroundings. This avoids extreme corrections that turn a
        # bright bubble into a black spot (or vice versa).
        legal_placements = []
        for _ in range(500):
            center_y, center_x = candidates_yx[rng.randrange(len(candidates_yx))]
            x1 = int(center_x - patch_width // 2)
            y1 = int(center_y - patch_height // 2)
            x2, y2 = x1 + patch_width, y1 + patch_height
            if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                continue
            if np.any((occupied[y1:y2, x1:x2] > 0) & (mask > 0)):
                continue
            candidate_gray = cv2.cvtColor(
                background[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY
            )
            target_ring_mean = (
                float(np.median(candidate_gray[ring > 0]))
                if np.any(ring > 0)
                else float(np.median(candidate_gray))
            )
            raw_shift = target_ring_mean - donor_ring_mean
            legal_placements.append(
                (abs(raw_shift), rng.random(), int(center_y), int(center_x), raw_shift)
            )
        if not legal_placements:
            raise RuntimeError(f"Could not place bubble in {image_path}")
        legal_placements.sort()
        # Randomly choose among the eight best matches so placement remains
        # varied while still being photometrically compatible.
        best = legal_placements[: min(8, len(legal_placements))]
        _, _, center_y, center_x, raw_brightness_shift = best[rng.randrange(len(best))]
        x1 = int(center_x - patch_width // 2)
        y1 = int(center_y - patch_height // 2)
        x2, y2 = x1 + patch_width, y1 + patch_height

        target = background[y1:y2, x1:x2].copy()
        brightness_shift = float(np.clip(raw_brightness_shift, -48.0, 48.0))
        matched_patch = np.clip(patch.astype(np.float32) + brightness_shift, 0, 255)
        alpha = cv2.GaussianBlur(mask, (0, 0), sigmaX=1.8).astype(np.float32) / 255.0
        alpha = np.clip(alpha * opacity, 0.0, 1.0)[..., None]
        blended = matched_patch * alpha + target.astype(np.float32) * (1.0 - alpha)
        synthetic = background.copy()
        synthetic[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

        full_new_mask = np.zeros((height, width), dtype=np.uint8)
        full_new_mask[y1:y2, x1:x2] = mask
        new_label = mask_to_yolo(full_new_mask)

        output_stem = f"synthetic_bubble_{output_index:03d}_{background_source}"
        output_image = output_images / f"{output_stem}.jpg"
        output_label = output_labels / f"{output_stem}.txt"
        cv2.imwrite(str(output_image), synthetic, [cv2.IMWRITE_JPEG_QUALITY, 95])
        original_lines = [" ".join(row) for row in rows]
        output_label.write_text("\n".join([*original_lines, new_label]) + "\n")

        preview = synthetic.copy()
        color_layer = preview.copy()
        color_layer[full_new_mask > 0] = (255, 0, 255)
        preview = cv2.addWeighted(preview, 0.72, color_layer, 0.28, 0)
        contours, _ = cv2.findContours(
            full_new_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(preview, contours, -1, (255, 0, 255), 2)
        cv2.putText(
            preview, f"synthetic bubble {category}", (max(5, x1), max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2, cv2.LINE_AA,
        )
        cv2.imwrite(str(output_previews / f"{output_stem}.jpg"), preview)

        new_area = int(np.count_nonzero(full_new_mask))
        manifest.append(
            {
                "output_image": output_image.name,
                "background_source": background_source,
                "background_image": image_path.name,
                "donor_id": donor_id,
                "donor_source": donor["source_id"],
                "category": category,
                "center_x": int(center_x),
                "center_y": int(center_y),
                "scale": scale,
                "angle": angle,
                "opacity": opacity,
                "raw_brightness_shift": raw_brightness_shift,
                "brightness_shift": brightness_shift,
                "new_mask_area_px": new_area,
                "new_equivalent_diameter_px": math.sqrt(4.0 * new_area / math.pi),
                "original_label_count": len(rows),
                "final_label_count": len(rows) + 1,
            }
        )

    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)
    summary = {
        "dataset": str(args.dataset),
        "library": str(args.library),
        "seed": args.seed,
        "generated": len(manifest),
        "unique_background_sources": len({row['background_source'] for row in manifest}),
        "categories": {
            category: sum(row["category"] == category for row in manifest)
            for category in ("small", "white", "medium")
        },
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
