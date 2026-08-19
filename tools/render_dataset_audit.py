#!/usr/bin/env python3
"""Render YOLO segmentation labels as a contact sheet for manual QA."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


NAMES = ["bubble", "default", "needle", "snake", "weldline"]
COLORS = [
    (255, 45, 45, 105),
    (255, 150, 20, 105),
    (255, 235, 30, 105),
    (20, 220, 220, 105),
    (225, 40, 225, 105),
]


def source_id(path: Path) -> str:
    return path.stem.split(".rf.", 1)[0]


def render(image_path: Path, label_path: Path, split: str) -> Image.Image:
    image = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default(size=16)
    counts = [0] * len(NAMES)

    for line in label_path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        class_id = int(fields[0])
        values = [float(value) for value in fields[1:]]
        points = [
            (values[index] * image.width, values[index + 1] * image.height)
            for index in range(0, len(values), 2)
        ]
        counts[class_id] += 1
        color = COLORS[class_id]
        draw.polygon(points, fill=color, outline=color[:3] + (255,), width=3)

    rendered = Image.alpha_composite(image, overlay).convert("RGB")
    header = Image.new("RGB", (rendered.width, 54), "white")
    header_draw = ImageDraw.Draw(header)
    summary = "  ".join(
        f"{NAMES[index]}={count}" for index, count in enumerate(counts) if count
    )
    header_draw.text((8, 5), f"{split} | {source_id(image_path)}", fill="black", font=font)
    header_draw.text((8, 29), summary, fill="black", font=font)
    panel = Image.new("RGB", (rendered.width, rendered.height + header.height), "white")
    panel.paste(header, (0, 0))
    panel.paste(rendered, (0, header.height))
    return panel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", nargs="+")
    args = parser.parse_args()

    indexed: dict[str, tuple[str, Path, Path]] = {}
    for split in ("train", "valid", "test"):
        for image in (args.dataset / split / "images").glob("*.jpg"):
            label = args.dataset / split / "labels" / f"{image.stem}.txt"
            indexed[source_id(image)] = (split, image, label)

    panels = []
    for item in args.sources:
        if item not in indexed:
            raise KeyError(f"Source not found: {item}")
        split, image, label = indexed[item]
        panels.append(render(image, label, split))

    width = 640
    panel_height = 694
    columns = 2
    rows = (len(panels) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * width, rows * panel_height), (32, 32, 32))
    for index, panel in enumerate(panels):
        sheet.paste(panel, ((index % columns) * width, (index // columns) * panel_height))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=92)
    print(args.output)


if __name__ == "__main__":
    main()
