
import json
import torch
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "cleaned"
AUG_DIR = ROOT / "data" / "augmented"
COCO_FILE = ROOT / "data" / "annotations" / "instances_augmented.json"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


class RobotDataset(Dataset):
    def __init__(self, json_file):
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.images = {
            img["id"]: img for img in data["images"]
        }

        self.categories = {
            cat["id"]: cat["name"]
            for cat in data["categories"]
        }

        self.samples = data["annotations"]

        self.label_map = {
            cat_id: index
            for index, cat_id in enumerate(self.categories)
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        ann = self.samples[index]
        img_data = self.images[ann["image_id"]]

        name = img_data["file_name"]

        if name.endswith("_flip.jpg") or name.endswith("_rotate.jpg"):
            img_path = AUG_DIR / name
        else:
            img_path = CLEAN_DIR / name

        image = Image.open(img_path).convert("RGB")

        x, y, w, h = ann["bbox"]

        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(image.width, int(x + w))
        y2 = min(image.height, int(y + h))

        image = image.crop((x1, y1, x2, y2))
        image = transform(image)

        label = self.label_map[ann["category_id"]]

        return image, torch.tensor(label, dtype=torch.long)


if __name__ == "__main__":
    dataset = RobotDataset(COCO_FILE)

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True
    )

    images, labels = next(iter(loader))

    print("Dataset samples:", len(dataset))
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Number of classes:", len(dataset.categories))
    print("Class names:", list(dataset.categories.values()))
