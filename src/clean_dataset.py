
import os
import csv
import json
import shutil
import hashlib
from pathlib import Path
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw" 
CLEAN_DIR = ROOT / "data" / "cleaned"
REPORT_DIR = ROOT / "data" / "reports"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MIN_WIDTH = 640
MIN_HEIGHT = 480

valid_count = 0
invalid_count = 0
duplicate_count = 0
low_quality_count = 0

seen_hashes = set()
report = []

extensions = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]

files = sorted(
    [f for f in RAW_DIR.iterdir()
     if f.is_file() and f.suffix.lower() in extensions]
)

print("Total images found:", len(files))

for file in files:

    status = "Valid"
    width = 0
    height = 0

    try:
        with Image.open(file) as img:
            img.verify()

        with Image.open(file) as img:
            img = img.convert("RGB")
            width, height = img.size

            if width < MIN_WIDTH or height < MIN_HEIGHT:
                status = "Low Resolution"
                low_quality_count += 1

            pixel_hash = hashlib.sha256(
                str(img.size).encode() + img.tobytes()
            ).hexdigest()

            if pixel_hash in seen_hashes:
                status = "Duplicate"
                duplicate_count += 1

            else:
                seen_hashes.add(pixel_hash)

                output_path = CLEAN_DIR / (file.stem + ".jpg")
                img.save(output_path, "JPEG", quality=95)

                valid_count += 1

    except Exception as e:
        status = "Corrupted"
        invalid_count += 1

    report.append({
        "filename": file.name,
        "width": width,
        "height": height,
        "status": status
    })

    print(file.name, "->", status)

# Save CSV report

csv_path = REPORT_DIR / "image_quality_report.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["filename", "width", "height", "status"]
    )

    writer.writeheader()
    writer.writerows(report)

# Save JSON summary

summary = {
    "total_images": len(files),
    "valid_images": valid_count,
    "corrupted_images": invalid_count,
    "duplicate_images": duplicate_count,
    "low_resolution_images": low_quality_count
}

json_path = REPORT_DIR / "summary.json"

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\n========== DATASET REPORT ==========")
print("Total images:", len(files))
print("Valid images:", valid_count)
print("Corrupted images:", invalid_count)
print("Duplicate images:", duplicate_count)
print("Low resolution:", low_quality_count)
print("====================================")

print("\nClean images saved:", CLEAN_DIR)
print("CSV report saved:", csv_path)
print("Summary saved:", json_path)
