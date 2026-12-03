
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

from dataset import RobotDataset
from model import RobotCNN

ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = ROOT / "data" / "splits" / "train.json"
VAL_FILE = ROOT / "data" / "splits" / "val.json"

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_data = RobotDataset(TRAIN_FILE)
val_data = RobotDataset(VAL_FILE)

train_loader = DataLoader(
    train_data, batch_size=8, shuffle=True
)

val_loader = DataLoader(
    val_data, batch_size=8, shuffle=False
)

model = RobotCNN(num_classes=7).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=2
)

writer = SummaryWriter(str(ROOT / "runs" / "robot_training"))

epochs = 20
best_loss = float("inf")
patience = 5
wait = 0

for epoch in range(epochs):
    model.train()
    train_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    train_loss = train_loss / len(train_loader)
    train_accuracy = 100 * correct / total

    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()
            predictions = outputs.argmax(dim=1)

            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    val_loss = val_loss / len(val_loader)
    val_accuracy = 100 * val_correct / val_total

    scheduler.step(val_loss)

    writer.add_scalar("Loss/Train", train_loss, epoch)
    writer.add_scalar("Loss/Validation", val_loss, epoch)
    writer.add_scalar("Accuracy/Train", train_accuracy, epoch)
    writer.add_scalar("Accuracy/Validation", val_accuracy, epoch)

    print(
        "Epoch:", epoch + 1,
        "Train Loss:", round(train_loss, 4),
        "Train Accuracy:", round(train_accuracy, 2),
        "Val Loss:", round(val_loss, 4),
        "Val Accuracy:", round(val_accuracy, 2)
    )

    if val_loss < best_loss:
        best_loss = val_loss
        wait = 0
        torch.save(model.state_dict(), MODEL_DIR / "best_robot_cnn.pth")
    else:
        wait += 1

    if wait >= patience:
        print("Early stopping activated")
        break

writer.close()

print("Training completed")
print("Best validation loss:", best_loss)
print("Model saved in:", MODEL_DIR)
