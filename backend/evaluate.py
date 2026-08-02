import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from backend.dataset import get_dataloaders
from backend.model import get_model

#Device

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using Device : {device}")

#Load Dataset
_, _, test_loader = get_dataloaders(
    "dataset/chest_xray"
)


#Load Model

model = get_model()

checkpoint = torch.load(
    "models/pneumonia_model.pth",
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(device)

model.eval()


#prediction loop
all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        all_predictions.extend(
            predicted.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

#metrices
accuracy = accuracy_score(all_labels, all_predictions)
precision = precision_score(all_labels, all_predictions)
recall = recall_score(all_labels, all_predictions)
f1 = f1_score(all_labels, all_predictions)

print("="*60)

print(f"Accuracy : {accuracy:.4f}")

print(f"Precision : {precision:.4f}")

print(f"Recall : {recall:.4f}")

print(f"F1 Score : {f1:.4f}")

print("="*60)

print()


#confusion matrix and classification report
print(classification_report(
    all_labels,
    all_predictions,
    target_names=[
        "NORMAL",
        "PNEUMONIA"
    ]
))

cm = confusion_matrix(
    all_labels,
    all_predictions
)

print()

print("Confusion Matrix")

print(cm)