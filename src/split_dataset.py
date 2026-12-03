
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COCO_FILE = ROOT / "data" / "annotations" / "instances_augmented.json"
OUT_DIR = ROOT / "data" / "splits"

OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(COCO_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

annotations = data["annotations"]

random.seed(42)
random.shuffle(annotations)

split = int(len(annotations) * 0.8)

train_annotations = annotations[:split]
val_annotations = annotations[split:]

train_data = {
    "images": data["images"],
    "annotations": train_annotations,
    "categories": data["categories"]
}

val_data = {
    "images": data["images"],
    "annotations": val_annotations,
    "categories": data["categories"]
}

with open(OUT_DIR / "train.json", "w", encoding="utf-8") as f:
    json.dump(train_data, f, indent=2)

with open(OUT_DIR / "val.json", "w", encoding="utf-8") as f:
    json.dump(val_data, f, indent=2)

print("Total samples:", len(annotations))
print("Training samples:", len(train_annotations))
print("Validation samples:", len(val_annotations))
print("Split completed successfully")
