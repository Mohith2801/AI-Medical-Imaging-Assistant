from backend.dataset import get_dataloaders

train_loader, val_loader, test_loader = get_dataloaders(
    "dataset/chest_xray"
)

print("=" * 50)

print("Training Images :", len(train_loader.dataset))
print("Validation Images :", len(val_loader.dataset))
print("Testing Images :", len(test_loader.dataset))

print()

print("Classes :")
print(train_loader.dataset.classes)

print("=" * 50)