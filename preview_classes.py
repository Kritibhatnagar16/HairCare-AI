"""Make one preview picture per Scalp Data class, with its labels outlined."""
import json
from pathlib import Path

from PIL import Image, ImageDraw

folder = Path("data/raw/scalp_data/train")
data = json.loads((folder / "_annotations.coco.json").read_text(encoding="utf-8"))
files = {i["id"]: i["file_name"] for i in data["images"]}
out = Path("previews")
out.mkdir(exist_ok=True)

originals = {name.split(".rf.")[0] for name in files.values()}
print(f"Images: {len(files)}   Different originals: {len(originals)}")

for cat in data["categories"]:
    boxes = {}
    for a in data["annotations"]:
        if a["category_id"] == cat["id"]:
            boxes.setdefault(a["image_id"], []).append(a["bbox"])
    if not boxes:
        continue
    # The six images with the most labels of this class
    chosen = sorted(boxes, key=lambda i: len(boxes[i]), reverse=True)[:6]
    sheet = Image.new("RGB", (1200, 800), "white")
    for n, image_id in enumerate(chosen):
        img = Image.open(folder / files[image_id]).convert("RGB")
        draw = ImageDraw.Draw(img)
        for x, y, w, h in boxes[image_id]:
            draw.rectangle([x, y, x + w, y + h], outline="lime", width=3)
        img.thumbnail((400, 400))
        sheet.paste(img, ((n % 3) * 400, (n // 3) * 400))
    sheet.save(out / f"class_{cat['name']}.jpg")
    print("Saved", out / f"class_{cat['name']}.jpg")
