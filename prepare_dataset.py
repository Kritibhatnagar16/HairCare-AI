"""Split Scalp Data into train/val/test (about 70/15/15) for multi-label training.

Originals in data/raw/ are only read. Output goes to data/processed/.
"""
import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

SOURCE = Path("data/raw/scalp_data/train")
OUTPUT = Path("data/processed")
CLASSES = {"d": "flakes", "ds": "scaling", "o": "oiliness"}  # "s" has too few images
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}

if OUTPUT.exists():
    raise SystemExit("data/processed already exists. Delete it first to rebuild.")

data = json.loads((SOURCE / "_annotations.coco.json").read_text(encoding="utf-8"))
names = {c["id"]: c["name"] for c in data["categories"]}
found = defaultdict(set)
for a in data["annotations"]:
    found[a["image_id"]].add(names[a["category_id"]])

# Group images by label combination so every split gets a similar mix
groups = defaultdict(list)
for image in sorted(data["images"], key=lambda i: i["file_name"]):
    labels = tuple(int(code in found[image["id"]]) for code in CLASSES)
    groups[labels].append(image["file_name"])

rng = random.Random(42)  # same split every time
rows = {split: [] for split in SPLITS}
for labels, files in sorted(groups.items()):
    rng.shuffle(files)
    in_group = dict.fromkeys(SPLITS, 0)
    for n, name in enumerate(files, 1):
        # Give the image to the split that is furthest below its share
        split = max(SPLITS, key=lambda s: SPLITS[s] * n - in_group[s])
        in_group[split] += 1
        rows[split].append((name, *labels))

for split, items in rows.items():
    folder = OUTPUT / split
    folder.mkdir(parents=True)
    for row in items:
        shutil.copy2(SOURCE / row[0], folder / row[0])
    with open(folder / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", *CLASSES.values()])
        writer.writerows(items)

print(f"{'split':<8}{'images':>8}" + "".join(f"{c:>10}" for c in CLASSES.values())
      + f"{'none':>8}")
for split, items in rows.items():
    counts = [sum(r[i + 1] for r in items) for i in range(len(CLASSES))]
    none = sum(1 for r in items if not any(r[1:]))
    print(f"{split:<8}{len(items):>8}" + "".join(f"{c:>10}" for c in counts)
          + f"{none:>8}")
