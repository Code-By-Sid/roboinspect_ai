
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COCO_FILE = ROOT / "data" / "annotations" / "instances_augmented.json"
OUT_FILE = ROOT / "data" / "annotations" / "audit_data.json"

with open(COCO_FILE, "r", encoding="utf-8") as f:
    coco = json.load(f)

categories = {
    cat["id"]: cat["name"]
    for cat in coco["categories"]
}

counts = {}
areas = {}

for name in categories.values():
    counts[name] = 0
    areas[name] = []

for ann in coco["annotations"]:
    name = categories[ann["category_id"]]

    counts[name] += 1
    areas[name].append(ann["area"])

summary = {}

for name in categories.values():
    values = areas[name]

    summary[name] = {
        "annotation_count": counts[name],
        "average_bbox_area": (
            sum(values) / len(values) if values else 0
        )
    }

result = {
    "total_images": len(coco["images"]),
    "total_annotations": len(coco["annotations"]),
    "classes": summary
}

with open(OUT_FILE, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
print("Audit data saved:", OUT_FILE)
