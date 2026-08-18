#!/usr/bin/env python3
"""Prepare the clean, leakage-safe dataset for the first optimization run."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path


CLASS_NAMES = {
    0: "bubble",
    1: "default",
    2: "needle",
    3: "snake",
    4: "weldline",
}


def read_classes(label: Path) -> tuple[set[int], Counter[int]]:
    present: set[int] = set()
    instances: Counter[int] = Counter()
    for number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        class_id = int(fields[0])
        coords = [float(value) for value in fields[1:]]
        if class_id not in CLASS_NAMES:
            raise ValueError(f"Unknown class {class_id} in {label}:{number}")
        if len(fields) < 7 or len(fields) % 2 == 0:
            raise ValueError(f"Invalid polygon in {label}:{number}")
        if any(value < 0 or value > 1 for value in coords):
            raise ValueError(f"Coordinate outside [0, 1] in {label}:{number}")
        present.add(class_id)
        instances[class_id] += 1
    return present, instances


def collect(root: Path, splits: tuple[str, ...]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for split in splits:
        for image in sorted((root / split / "images").glob("*.jpg")):
            label = root / split / "labels" / f"{image.stem}.txt"
            if not label.exists():
                raise FileNotFoundError(f"Missing label for {image}")
            present, instances = read_classes(label)
            rows.append(
                {
                    "source_id": image.stem.split(".rf.", 1)[0],
                    "original_split": split,
                    "image": image,
                    "label": label,
                    "present": present,
                    "instances": instances,
                }
            )
    return rows


def choose_validation(pool: list[dict[str, object]], seed: int, trials: int) -> set[str]:
    rng = random.Random(seed)
    totals = Counter(
        class_id for row in pool for class_id in row["present"]  # type: ignore[index]
    )
    target_size = 13
    best_score = float("inf")
    best: set[str] | None = None

    for _ in range(trials):
        chosen = rng.sample(pool, target_size)
        actual = Counter(
            class_id for row in chosen for class_id in row["present"]  # type: ignore[index]
        )
        score = 0.0
        for class_id, total in totals.items():
            target = total * target_size / len(pool)
            score += ((actual[class_id] - target) / max(target, 1.0)) ** 2
            if actual[class_id] == 0:
                score += 100.0
        # Rare classes need enough validation examples to make the metric useful.
        for class_id in (1, 4):
            if actual[class_id] < 3:
                score += (3 - actual[class_id]) * 10.0
        if score < best_score:
            best_score = score
            best = {str(row["source_id"]) for row in chosen}

    if best is None:
        raise RuntimeError("Could not choose validation split")
    return best


def copy_pair(row: dict[str, object], output: Path, split: str) -> None:
    image = row["image"]
    label = row["label"]
    assert isinstance(image, Path) and isinstance(label, Path)
    shutil.copy2(image, output / split / "images" / image.name)
    shutil.copy2(label, output / split / "labels" / label.name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=100_000)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")

    development = collect(args.source, ("train", "valid"))
    test_rows = collect(args.source, ("test",))
    all_rows = development + test_rows
    source_ids = [str(row["source_id"]) for row in all_rows]
    if len(all_rows) != 89 or len(set(source_ids)) != 89:
        raise ValueError("Expected exactly 89 unique clean source images")

    validation_ids = choose_validation(development, args.seed, args.trials)
    assignments: list[tuple[dict[str, object], str]] = []
    for row in development:
        split = "valid" if row["source_id"] in validation_ids else "train"
        assignments.append((row, split))
    assignments.extend((row, "test") for row in test_rows)

    for split in ("train", "valid", "test"):
        (args.output / split / "images").mkdir(parents=True)
        (args.output / split / "labels").mkdir(parents=True)
    for row, split in assignments:
        copy_pair(row, args.output, split)

    manifest_rows: list[dict[str, str | int]] = []
    summary: dict[str, object] = {}
    for split in ("train", "valid", "test"):
        selected = [row for row, assigned in assignments if assigned == split]
        presence = Counter(
            class_id for row in selected for class_id in row["present"]  # type: ignore[index]
        )
        instances = Counter()
        for row in selected:
            instances.update(row["instances"])  # type: ignore[arg-type]
        summary[split] = {
            "images": len(selected),
            "class_presence_images": {
                CLASS_NAMES[key]: presence[key] for key in CLASS_NAMES
            },
            "instances": {CLASS_NAMES[key]: instances[key] for key in CLASS_NAMES},
        }
        for row in selected:
            image = row["image"]
            assert isinstance(image, Path)
            manifest_rows.append(
                {
                    "source_id": str(row["source_id"]),
                    "new_split": split,
                    "original_v4_split": str(row["original_split"]),
                    "image": image.name,
                    "classes": ",".join(
                        CLASS_NAMES[key] for key in sorted(row["present"])  # type: ignore[arg-type]
                    ),
                    "instances": sum(row["instances"].values()),  # type: ignore[union-attr]
                }
            )

    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    (args.output / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "data.yaml").write_text(
        "path: .\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        "names:\n"
        + "".join(f"  {key}: {value}\n" for key, value in CLASS_NAMES.items()),
        encoding="utf-8",
    )
    (args.output / "README.md").write_text(
        "# dataset_001_optimization_clean\n\n"
        "第一次优化训练使用的干净 YOLOv8 Segmentation 数据集。来源为 Roboflow v4 origin，"
        "共 89 张未经数据增强的 640×640 图片。\n\n"
        "- train：58 张，可用于训练时在线增强或 Roboflow 离线增强。\n"
        "- valid：13 张，禁止增强。\n"
        "- test：18 张，完全保留 v4 原测试集，禁止增强，也不得参与调参。\n"
        "- seed：42。\n"
        "- 划分原则：在原 train+valid 中重新平衡验证集；原 test 原封不动，"
        "以便和第一次基线模型进行公平比较。\n\n"
        "如果上传 Roboflow，只能对 train 生成增强版本。下载后应另建新的数据集版本，"
        "不得覆盖本文件夹。\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
