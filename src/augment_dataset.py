
import json
import cv2
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data" / "cleaned"
COCO_FILE = ROOT / "data" / "annotations" / "instances.json"
OUT_DIR = ROOT / "data" / "augmented"
OUT_JSON = ROOT / "data" / "annotations" / "instances_augmented.json"

OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(COCO_FILE, "r", encoding="utf-8") as f:
    coco = json.load(f)

new_images = []
new_annotations = []

image_map = {img["id"]: img for img in coco["images"]}

next_image_id = max(image_map.keys()) + 1
next_ann_id = max(
    [ann["id"] for ann in coco["annotations"]],
    default=0
) + 1

for img_data in coco["images"]:
    img_path = IMG_DIR / img_data["file_name"]
    img = cv2.imread(str(img_path))

    if img is None:
        continue

    h, w = img.shape[:2]

    anns = [
        ann for ann in coco["annotations"]
        if ann["image_id"] == img_data["id"]
    ]

    for mode in ["flip", "rotate"]:
        if mode == "flip":
            aug = cv2.flip(img, 1)
            matrix = None
        else:
            matrix = cv2.getRotationMatrix2D(
                (w / 2, h / 2), 10, 1.0
            )
            aug = cv2.warpAffine(
                img, matrix, (w, h)
            )

        boxes = []

        for ann in anns:
            x, y, bw, bh = ann["bbox"]

            corners = [
                [x, y, 1],
                [x + bw, y, 1],
                [x, y + bh, 1],
                [x + bw, y + bh, 1]
            ]

            if mode == "flip":
                new_corners = [
                    [w - p[0], p[1]]
                    for p in corners
                ]
            else:
                new_corners = [
                    [
                        matrix[0][0] * p[0] +
                        matrix[0][1] * p[1] +
                        matrix[0][2],
                        matrix[1][0] * p[0] +
                        matrix[1][1] * p[1] +
                        matrix[1][2]
                    ]
                    for p in corners
                ]

            xs = [p[0] for p in new_corners]
            ys = [p[1] for p in new_corners]

            x1 = max(0, min(xs))
            y1 = max(0, min(ys))
            x2 = min(w, max(xs))
            y2 = min(h, max(ys))

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append({
                "category_id": ann["category_id"],
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1),
                "iscrowd": ann.get("iscrowd", 0)
            })

        new_w = 640
        new_h = 640

        aug = cv2.resize(aug, (new_w, new_h))

        sx = new_w / w
        sy = new_h / h

        filename = (
            Path(img_data["file_name"]).stem
            + "_" + mode + ".jpg"
        )

        cv2.imwrite(str(OUT_DIR / filename), aug)

        new_images.append({
            "id": next_image_id,
            "file_name": filename,
            "width": new_w,
            "height": new_h
        })

        for box in boxes:
            x, y, bw, bh = box["bbox"]

            new_annotations.append({
                "id": next_ann_id,
                "image_id": next_image_id,
                "category_id": box["category_id"],
                "bbox": [
                    x * sx,
                    y * sy,
                    bw * sx,
                    bh * sy
                ],
                "area": box["area"] * sx * sy,
                "iscrowd": box["iscrowd"],
                "segmentation": []
            })

            next_ann_id += 1

        next_image_id += 1

result = {
    "images": coco["images"] + new_images,
    "annotations": coco["annotations"] + new_annotations,
    "categories": coco["categories"]
}

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)

print("Original images:", len(coco["images"]))
print("Augmented images:", len(new_images))
print("Total images:", len(result["images"]))
print("Total annotations:", len(result["annotations"]))
print("Saved:", OUT_JSON)
