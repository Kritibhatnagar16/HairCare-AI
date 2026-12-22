"""Combine two scalp datasets and split into train/val/test (about 70/15/15) for multi-label training.

Originals in data/raw/ are only read. Output goes to data/processed_big/.
"""
import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image

SOURCES = [Path("data/raw/scalp_data"), Path("data/raw/scalp_big")]
OUTPUT = Path("data/processed_big")
CLASSES = {"d": "flakes", "ds": "scaling", "o": "oiliness"}  # "s" has too few images
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}

if OUTPUT.exists():
    raise SystemExit("data/processed_big already exists. Rename or delete it to rebuild.")



def dhash(path):
    px = Image.open(path).convert("L").resize((9, 8)).tobytes()
    return sum(1 << (r * 8 + c) for r in range(8) for c in range(8)
               if px[r * 9 + c] > px[r * 9 + c + 1])


# One record per original photo: Roboflow names copies "<original>.rf.<id>.jpg"
records = {}
for folder in SOURCES:
    ann_files = sorted(folder.rglob("_annotations.coco.json"))
    if not ann_files:
        raise SystemExit(f"No COCO annotations found under {folder}")
    for ann_file in ann_files:
        data = json.loads(ann_file.read_text(encoding="utf-8"))
        names = {c["id"]: c["name"] for c in data["categories"]}
        found = defaultdict(set)
        for a in data["annotations"]:
            found[a["image_id"]].add(names[a["category_id"]])
        for image in sorted(data["images"], key=lambda i: i["file_name"]):
            key = (folder.name, image["file_name"].split(".rf.")[0])
            if key not in records:
                records[key] = (ann_file.parent / image["file_name"], found[image["id"]])

# Skip near-identical pictures, including ones shared by the two datasets
unique = []  # (fingerprint, path, labels)
for path, codes in records.values():
    h = dhash(path)
    if all(bin(h ^ other[0]).count("1") > 4 for other in unique):
        unique.append((h, path, codes))
print(f"Originals: {len(records)}   Kept after removing repeats: {len(unique)}")

# Group images by label combination so every split gets a similar mix
groups = defaultdict(list)
paths = {}
for n, (_, path, codes) in enumerate(unique):
    name = f"{n:05d}.jpg"  # short, unique names
    paths[name] = path
    labels = tuple(int(code in codes) for code in CLASSES)
    groups[labels].append(name)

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
        shutil.copy2(paths[row[0]], folder / row[0])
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
