
import json
import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "cleaned"
AUG_DIR = ROOT / "data" / "augmented"
COCO_FILE = ROOT / "data" / "annotations" / "instances_augmented.json"

with open(COCO_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

images = {img["id"]: img for img in data["images"]}
categories = {cat["id"] for cat in data["categories"]}

errors = []
checked_images = 0
checked_annotations = 0

if len(images) != len(data["images"]):
    errors.append("Duplicate image IDs")

ann_ids = [ann["id"] for ann in data["annotations"]]

if len(ann_ids) != len(set(ann_ids)):
    errors.append("Duplicate annotation IDs")

for img_data in data["images"]:
    name = img_data["file_name"]

    if name.endswith("_flip.jpg") or name.endswith("_rotate.jpg"):
        path = AUG_DIR / name
    else:
        path = CLEAN_DIR / name

    img = cv2.imread(str(path))

    if img is None:
        errors.append("Missing or unreadable image: " + name)
        continue

    h, w = img.shape[:2]

    if w != img_data["width"] or h != img_data["height"]:
        errors.append("Image size mismatch: " + name)

    checked_images += 1

for ann in data["annotations"]:
    checked_annotations += 1

    if ann["image_id"] not in images:
        errors.append("Annotation has unknown image ID")
        continue

    if ann["category_id"] not in categories:
        errors.append("Annotation has unknown category ID")
        continue

    x, y, bw, bh = ann["bbox"]
    img_data = images[ann["image_id"]]

    w = img_data["width"]
    h = img_data["height"]

    if bw <= 0 or bh <= 0:
        errors.append("Invalid bbox size")

    if x < -0.01 or y < -0.01:
        errors.append("BBox starts outside image")

    if x + bw > w + 0.01 or y + bh > h + 0.01:
        errors.append("BBox exceeds image bounds")

print("Images checked:", checked_images)
print("Annotations checked:", checked_annotations)
print("Errors:", len(errors))

for error in errors[:20]:
    print(error)

if len(errors) == 0:
    print("Dataset validation: PASS")
else:
    print("Dataset validation: FAILED")
