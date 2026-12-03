"""Phase 1: collect robotic-arm images and create COCO annotations.
Use only image pages/sources that permit automated access and reuse.
"""
import argparse
import json
import os
import time
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import requests
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
# (run before below line of code) RAW = ROOT / "data" / "raw"
RAW = ROOT / "data" / "cleaned"
ANN = ROOT / "data" / "annotations" / "instances.json"
LABELS = ["robot_arm", "robot_joint", "robot_link", "end_effector", "gripper", "robot_base", "tool_flange"]


def collect_images(page_urls, limit=200):
    RAW.mkdir(parents=True, exist_ok=True)
    found = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        for page_url in page_urls:
            try:
                page.goto(page_url, wait_until="domcontentloaded", timeout=45000)
                page.wait_for_timeout(1500)
                urls = page.locator("img").evaluate_all(
                    "els => els.map(e => e.currentSrc || e.src).filter(Boolean)"
                )
                for image_url in urls:
                    if image_url.startswith("data:") or image_url in found:
                        continue
                    found.append(image_url)
                    if len(found) >= limit:
                        break
            except Exception as exc:
                print("Page skipped:", page_url, str(exc)[:160])
            if len(found) >= limit:
                break
        browser.close()

    count = 0
    for image_url in found:
        try:
            response = requests.get(image_url, timeout=20, headers={"User-Agent": "RoboInspectAI/1.0"})
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if "image" not in content_type:
                continue
            name = f"robot_{count + 1:04d}.jpg"
            path = RAW / name
            path.write_bytes(response.content)
            with Image.open(path) as im:
                im.verify()
            count += 1
            print("Saved", name)
        except Exception as exc:
            print("Image skipped:", str(exc)[:120])
        if count >= limit:
            break
    print(f"Downloaded {count} images into {RAW}")
    return count


def polygon_from_mask(mask):
    mask = (mask > 0).astype("uint8") * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if len(contour) >= 3:
            points = contour.reshape(-1).astype(float).tolist()
            if len(points) >= 6:
                polygons.append(points)
    return polygons


def annotate_images(box_threshold=0.20, text_threshold=0.20, use_sam=True):
    """Uses Transformers Grounding DINO; SAM masks are optional and require model weights."""
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gdino_id = "IDEA-Research/grounding-dino-tiny"
    processor = AutoProcessor.from_pretrained(gdino_id)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_id).to(device)
    sam_processor = sam_model = None
    if use_sam:
        from transformers import SamProcessor, SamModel
        sam_id = "facebook/sam-vit-base"
        sam_processor = SamProcessor.from_pretrained(sam_id)
        sam_model = SamModel.from_pretrained(sam_id).to(device)

    categories = [{"id": i + 1, "name": name, "supercategory": "robot_component"} for i, name in enumerate(LABELS)]
    images, annotations = [], []
    ann_id = 1
    #files = sorted(RAW.glob("*"))[:5] # Limit to first 5 images for testing
    files = sorted(RAW.glob("*"))

    for image_id, path in enumerate(files, start=1):
        try:
            image = Image.open(path).convert("RGB")
            width, height = image.size
            prompt = "industrial robotic arm. robot arm. robotic manipulator. robot gripper. end effector."
            inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = detector(**inputs)
            result = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[(height, width)])[0]
            boxes = result["boxes"].cpu().tolist()
            scores = result["scores"].cpu().tolist()
            labels = result.get("text_labels", result["labels"])
            images.append({"id": image_id, "file_name": path.name, "width": width, "height": height})
            masks = None
            if use_sam and boxes:
                sam_inputs = sam_processor(images=image, input_boxes=[boxes], return_tensors="pt").to(device)
                with torch.no_grad():
                    sam_outputs = sam_model(**sam_inputs)
                masks = sam_processor.image_processor.post_process_masks(
                    sam_outputs.pred_masks.cpu(), sam_inputs.original_sizes.cpu(), reshaped_input_sizes=sam_inputs.reshaped_input_sizes.cpu()
                )
            for idx, box in enumerate(boxes):
                x1, y1, x2, y2 = [float(v) for v in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                bw, bh = max(0, x2 - x1), max(0, y2 - y1)
                if bw < 2 or bh < 2:
                    continue
                label = str(labels[idx]).lower()
                category_id = next((c["id"] for c in categories if c["name"] in label), 1)
                segmentation = []
                if masks is not None:
                    mask = masks[0][idx][0].numpy()
                    segmentation = polygon_from_mask(mask)
                annotations.append({
                    "id": ann_id, "image_id": image_id, "category_id": category_id,
                    "bbox": [x1, y1, bw, bh], "area": bw * bh,
                    "segmentation": segmentation, "iscrowd": 0,
                    "score": float(scores[idx])
                })
                ann_id += 1
            print(f"Annotated {path.name}: {len(boxes)} detections")
        except Exception as exc:
            print("Annotation failed:", path.name, str(exc)[:220])
    ANN.parent.mkdir(parents=True, exist_ok=True)
    ANN.write_text(json.dumps({"images": images, "annotations": annotations, "categories": categories}, indent=2))
    print("COCO saved:", ANN, "images:", len(images), "annotations:", len(annotations))


def validate_coco():
    data = json.loads(ANN.read_text())
    image_ids = {x["id"] for x in data["images"]}
    category_ids = {x["id"] for x in data["categories"]}
    errors = []
    for ann in data["annotations"]:
        if ann["image_id"] not in image_ids:
            errors.append(f"Annotation {ann['id']} has unknown image_id")
        if ann["category_id"] not in category_ids:
            errors.append(f"Annotation {ann['id']} has unknown category_id")
        if len(ann["bbox"]) != 4 or ann["bbox"][2] <= 0 or ann["bbox"][3] <= 0:
            errors.append(f"Annotation {ann['id']} has invalid bbox")
    print("COCO validation:", "PASS" if not errors else "FAIL")
    for error in errors[:20]:
        print(error)
    return not errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", default="sources.txt", help="Text file with one allowed image/gallery page URL per line")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--annotate", action="store_true")
    parser.add_argument("--no-sam", action="store_true")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if args.collect:
        urls = [x.strip() for x in Path(args.pages).read_text().splitlines() if x.strip() and not x.startswith("#")]
        collect_images(urls)
    if args.annotate:
        annotate_images(use_sam=not args.no_sam)
    if args.validate:
        validate_coco()
