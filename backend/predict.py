import torch
from PIL import Image
from torchvision import transforms

from backend.model import get_model

#device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

#load model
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

#image transform
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

#prediction function
def predict_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0)

    image = image.to(device)

    with torch.no_grad():

        output = model(image)

        probabilities = torch.softmax(
            output,
            dim=1
        )

        confidence, prediction = torch.max(
            probabilities,
            1
        )

    classes = [
        "NORMAL",
        "PNEUMONIA"
    ]

    return (
        classes[prediction.item()],
        confidence.item()
    )


#test
if __name__ == "__main__":

    prediction, confidence = predict_image(
        "uploads/IM-0001-0001.jpeg"
    )

    print("="*50)

    print(f"Prediction : {prediction}")

    print(f"Confidence : {confidence*100:.2f}%")

    print("="*50)