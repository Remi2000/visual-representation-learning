"""A contact sheet of the labelled training images, one row per class, to see what the classes and domains are.

    python scripts/class_sheet.py            # writes class_sheet.png (not tracked: it holds challenge data)
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.official import training_data  # noqa: E402

PER_CLASS, SIZE, MARGIN = 10, 96, 36

ds = training_data.load_training_data(sys.argv[1] if len(sys.argv) > 1 else None)
labels = np.asarray(ds["label"])
classes = [c for c in np.unique(labels) if c != training_data.UNLABELLED]
sheet = Image.new("RGB", (MARGIN + PER_CLASS * SIZE, len(classes) * SIZE), "white")
draw = ImageDraw.Draw(sheet)
for row, c in enumerate(classes):
    index = np.flatnonzero(labels == c)
    draw.text((6, row * SIZE + SIZE // 2 - 6), f"{c}\n({len(index)})", fill="black")
    for col, i in enumerate(index[:PER_CLASS]):
        sheet.paste(ds[int(i)]["image"].convert("RGB"), (MARGIN + col * SIZE, row * SIZE))
sheet.save("class_sheet.png")
print(f"class_sheet.png: {len(classes)} classes, {PER_CLASS} images each; the number in brackets is the class size")
