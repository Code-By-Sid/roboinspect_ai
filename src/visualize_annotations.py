
import json
import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "cleaned"
COCO = ROOT / "data" / "annotations" / "instances.json"
OUT = ROOT / "data" / "reports" / "annotated"

OUT.mkdir(parents=True, exist_ok=True)

with open(COCO, "r", encoding="utf-8") as f:
    data = json.load(f)

images = {img["id"]: img for img in data["images"]}
categories = {cat["id"]: cat["name"] for cat in data["categories"]}

for img_data in data["images"]:
    img_path = RAW / img_data["file_name"]
    img = cv2.imread(str(img_path))

    if img is None:
        continue

    for ann in data["annotations"]:
        if ann["image_id"] != img_data["id"]:
            continue

        x, y, w, h = ann["bbox"]
        x = int(x)
        y = int(y)
        w = int(w)
        h = int(h)

        name = categories[ann["category_id"]]

        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            img,
            name,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    cv2.imwrite(str(OUT / img_data["file_name"]), img)

print("Visualized images saved:", OUT)
