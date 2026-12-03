
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from dataset import RobotDataset
from model import RobotCNN
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VAL_FILE = ROOT / "data" / "splits" / "val.json"
MODEL_FILE = ROOT / "models" / "best_robot_cnn.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = RobotDataset(VAL_FILE)
loader = DataLoader(dataset, batch_size=8, shuffle=False)

model = RobotCNN(num_classes=7).to(device)
model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
model.eval()

actual = []
predicted = []

with torch.no_grad():
    for images, labels in loader:
        images = images.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        actual.extend(labels.tolist())
        predicted.extend(predictions.cpu().tolist())

names = [
    dataset.categories[i]
    for i in sorted(dataset.categories)
]

print("Classification Report:")
labels = list(range(len(names)))

print(classification_report(
    actual,
    predicted,
    labels=labels,
    target_names=names,
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(actual, predicted, labels=labels))
