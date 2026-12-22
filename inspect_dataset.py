"""Inspect COCO-format datasets under data/raw/. Reads only; changes nothing."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path("data/raw")


def dhash(img):
    """64-bit fingerprint; identical values mean the images are very likely copies."""
    px = img.convert("L").resize((9, 8)).tobytes()
    return sum(1 << (r * 8 + c) for r in range(8) for c in range(8)
               if px[r * 9 + c] > px[r * 9 + c + 1])


hashes, sources, broken = defaultdict(list), defaultdict(set), []

for ann_file in sorted(ROOT.rglob("_annotations.coco.json")):
    folder = ann_file.parent
    data = json.loads(ann_file.read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in data["categories"]}
    boxes, images = Counter(), defaultdict(set)
    for a in data["annotations"]:
        label = names[a["category_id"]]
        boxes[label] += 1
        images[label].add(a["image_id"])

    print(f"\n{folder}  ({len(data['images'])} images)")
    for label in sorted(boxes):
        print(f"  {label:<25} images: {len(images[label]):>5}   boxes: {boxes[label]:>6}")

    for item in data["images"]:
        path = folder / item["file_name"]
        try:
            with Image.open(path) as img:
                hashes[dhash(img)].append(path)
        except OSError:
            broken.append(path)
            continue
        # Roboflow names copies of one original "<original>.rf.<id>.jpg"
        dataset, split = folder.parent.name, folder.name
        sources[(dataset, path.name.split(".rf.")[0])].add(split)

if not hashes and not broken:
    raise SystemExit("No images found. Check the folders under data/raw/.")

dupes = [v for v in hashes.values() if len(v) > 1]
leaks = [k for k, v in sources.items() if len(v) > 1]

print(f"\nBroken or missing images: {len(broken)}")
print(f"Groups of likely duplicates: {len(dupes)}")
for group in dupes[:5]:
    print("  ", " | ".join(str(p) for p in group[:3]))
print(f"Originals appearing in more than one split: {len(leaks)}")
for dataset, name in leaks[:5]:
    print("  ", dataset, name)
