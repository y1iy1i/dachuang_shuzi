#!/usr/bin/env python3
"""Create leakage-safe grouped datasets from a Roboflow YOLOv8 export."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


CLASS_NAMES = {
    0: "bubble",
    1: "default",
    2: "needle",
    3: "snake",
    4: "weldline",
}
SPLIT_SIZES = {"train": 63, "valid": 13, "test": 13}


@dataclass(frozen=True)
class Variant:
    source_split: str
    image: Path
    label: Path
    classes: frozenset[int]
    instances: int


def source_id(path: Path) -> str:
    return path.stem.split(".rf.", 1)[0]


def read_label(path: Path) -> tuple[frozenset[int], int]:
    classes: set[int] = set()
    instances = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        classes.add(int(fields[0]))
        instances += 1
    return frozenset(classes), instances


def collect_groups(dataset: Path) -> dict[str, list[Variant]]:
    groups: dict[str, list[Variant]] = defaultdict(list)
    for split in ("train", "valid", "test"):
        images_dir = dataset / split / "images"
        labels_dir = dataset / split / "labels"
        for image in sorted(images_dir.glob("*.jpg")):
            label = labels_dir / f"{image.stem}.txt"
            if not label.exists():
                raise FileNotFoundError(f"Missing label for {image}")
            classes, instances = read_label(label)
            groups[source_id(image)].append(
                Variant(split, image, label, classes, instances)
            )
    return dict(groups)


def representative(variants: list[Variant]) -> Variant:
    # Prefer the variant retaining the most class types and polygon instances.
    return sorted(
        variants,
        key=lambda item: (-len(item.classes), -item.instances, item.image.name),
    )[0]


def balanced_group_split(
    groups: dict[str, list[Variant]], seed: int = 42, trials: int = 50_000
) -> dict[str, str]:
    group_classes = {
        group_id: set().union(*(variant.classes for variant in variants))
        for group_id, variants in groups.items()
    }
    class_totals = Counter(
        class_id
        for classes in group_classes.values()
        for class_id in classes
    )
    total_groups = len(groups)
    if sum(SPLIT_SIZES.values()) != total_groups:
        raise ValueError(
            f"Expected {sum(SPLIT_SIZES.values())} groups, found {total_groups}"
        )

    rng = random.Random(seed)
    group_ids = sorted(groups)
    best_score = float("inf")
    best_assignment: dict[str, str] | None = None

    for _ in range(trials):
        rng.shuffle(group_ids)
        assignment: dict[str, str] = {}
        offset = 0
        for split, size in SPLIT_SIZES.items():
            for group_id in group_ids[offset : offset + size]:
                assignment[group_id] = split
            offset += size

        score = 0.0
        for split, size in SPLIT_SIZES.items():
            fraction = size / total_groups
            actual = Counter(
                class_id
                for group_id, assigned_split in assignment.items()
                if assigned_split == split
                for class_id in group_classes[group_id]
            )
            for class_id, total in class_totals.items():
                target = total * fraction
                score += ((actual[class_id] - target) / max(target, 1.0)) ** 2
                if actual[class_id] == 0:
                    score += 100.0

        if score < best_score:
            best_score = score
            best_assignment = assignment.copy()

    if best_assignment is None:
        raise RuntimeError("Unable to create grouped split")
    return best_assignment


def write_grouped_seed(
    dataset: Path,
    output: Path,
    groups: dict[str, list[Variant]],
    assignment: dict[str, str],
) -> None:
    output.mkdir(parents=True, exist_ok=False)
    for split in SPLIT_SIZES:
        (output / split / "images").mkdir(parents=True)
        (output / split / "labels").mkdir(parents=True)

    manifest_rows: list[dict[str, str | int]] = []
    variant_rows: list[dict[str, str | int]] = []
    summary: dict[str, dict[str, object]] = {}

    for group_id in sorted(groups):
        variants = groups[group_id]
        chosen = representative(variants)
        split = assignment[group_id]
        shutil.copy2(chosen.image, output / split / "images" / chosen.image.name)
        shutil.copy2(chosen.label, output / split / "labels" / chosen.label.name)
        union_classes = sorted(
            set().union(*(variant.classes for variant in variants))
        )
        manifest_rows.append(
            {
                "source_group": group_id,
                "new_split": split,
                "original_export_split": chosen.source_split,
                "representative_image": chosen.image.name,
                "variant_count": len(variants),
                "representative_instances": chosen.instances,
                "classes": ",".join(CLASS_NAMES[item] for item in union_classes),
                "selection_rule": "max_class_coverage_then_max_instances",
            }
        )
        for variant in variants:
            variant_rows.append(
                {
                    "source_group": group_id,
                    "assigned_split": split,
                    "export_split": variant.source_split,
                    "image": str(variant.image.relative_to(dataset)),
                    "label": str(variant.label.relative_to(dataset)),
                    "instances": variant.instances,
                    "classes": ",".join(
                        CLASS_NAMES[item] for item in sorted(variant.classes)
                    ),
                }
            )

    for split in SPLIT_SIZES:
        rows = [row for row in manifest_rows if row["new_split"] == split]
        class_presence = Counter(
            name for row in rows for name in str(row["classes"]).split(",") if name
        )
        summary[split] = {
            "source_groups": len(rows),
            "class_presence_by_source_group": dict(sorted(class_presence.items())),
        }

    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    with (output / "all_variants_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(variant_rows[0]))
        writer.writeheader()
        writer.writerows(variant_rows)

    (output / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "data.yaml").write_text(
        "path: .\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        "names:\n"
        + "".join(f"  {key}: {value}\n" for key, value in CLASS_NAMES.items()),
        encoding="utf-8",
    )
    (output / "README.md").write_text(
        "# dataset_001_grouped_seed\n\n"
        "用于重新上传 Roboflow 的分组种子数据集。共有 89 个独立来源组，"
        "按 63/13/13 分为 train/valid/test。\n\n"
        "当前 Roboflow 导出无法证明 55 个训练来源组中哪张是未经增强的原始图。"
        "本数据集从每组选择类别覆盖最多、其次实例最多的一张代表图。"
        "它是可追溯代表图，不应被描述为可验证的相机原始文件。\n\n"
        "同一来源组的全部增强版本只属于同一个新划分，避免数据泄漏。"
        "`manifest.csv` 记录代表图，`all_variants_manifest.csv` 记录全部 584 个版本。\n",
        encoding="utf-8",
    )


def copy_augmented_export(dataset: Path, output: Path) -> None:
    shutil.copytree(dataset, output)
    (output / "README_DATASET_VERSION.md").write_text(
        "# dataset_002_roboflow_augmented\n\n"
        "当前 Roboflow YOLOv8-seg 导出原样副本：584 张图片，"
        "包含 55 个训练来源组的多次增强版本，以及 16 张验证和 18 张测试图片。\n"
        "该版本用于复现 train_001 至 train_003，不建议作为新的独立原图数据库。\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()

    groups = collect_groups(args.dataset)
    assignment = balanced_group_split(groups)
    args.database.mkdir(parents=True, exist_ok=True)
    write_grouped_seed(
        args.dataset,
        args.database / "dataset_001_grouped_seed",
        groups,
        assignment,
    )
    copy_augmented_export(
        args.dataset,
        args.database / "dataset_002_roboflow_augmented",
    )
    print(json.dumps({"groups": len(groups), "variants": sum(map(len, groups.values()))}))


if __name__ == "__main__":
    main()
