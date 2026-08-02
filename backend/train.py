import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from backend.dataset import get_dataloaders
from backend.model import get_model


# -------------------------------
# Device Configuration
# -------------------------------
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using Device : {device}")


# -------------------------------
# Load Dataset
# -------------------------------
train_loader, val_loader, test_loader = get_dataloaders(
    "dataset/chest_xray"
)


# -------------------------------
# Load Model
# -------------------------------
model = get_model().to(device)


# -------------------------------
# Loss Function
# -------------------------------
criterion = nn.CrossEntropyLoss()


# -------------------------------
# Optimizer
# -------------------------------
optimizer = optim.Adam(
    model.classifier.parameters(),
    lr=0.001
)
# -------------------------------
# Training Configuration
# -------------------------------
EPOCHS = 3

best_accuracy = 0.0
train_losses = []
train_accuracies = []
val_accuracies = []


# -------------------------------
# Training Loop
# -------------------------------
for epoch in range(EPOCHS):

    print(f"\nEpoch {epoch+1}/{EPOCHS}")

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(train_loader)
    for images, labels in progress_bar:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # Calculate Loss
        running_loss += loss.item()

        # Predictions
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        accuracy = 100 * correct / total
        progress_bar.set_postfix(
            Loss=loss.item(),
            Accuracy=f"{accuracy:.2f}%"
        )
    epoch_loss = running_loss / len(train_loader)
    epoch_accuracy = 100 * correct / total
    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_accuracy)
    print(f"\nTraining Loss : {epoch_loss:.4f}")
    print(f"Training Accuracy : {epoch_accuracy:.2f}%")
    # ------------------------
    # Validation starts here
    # ------------------------
    model.eval()

    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_accuracy = 100 * val_correct / val_total

    print(f"Validation Accuracy : {val_accuracy:.2f}%")
    val_accuracies.append(val_accuracy)

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_accuracy": best_accuracy
        }, "models/pneumonia_model.pth")

        print("✅ Best Model Saved!")

    print("=" * 60)
print("\n")
print("=" * 60)
print("🎉 Training Completed Successfully!")
print(f"Best Validation Accuracy : {best_accuracy:.2f}%")
print("Model saved in models/pneumonia_model.pth")
print("=" * 60)