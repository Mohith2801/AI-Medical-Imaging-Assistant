import os
import cv2
import numpy as np
from streamlit import image
import torch
from PIL import Image
import matplotlib.pyplot as plt

from torchvision import transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from backend.model import get_model


# ==========================================================
# Device
# ==========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using Device : {device}")


# ==========================================================
# Load Model
# ==========================================================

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


# Enable gradients for Grad-CAM
for param in model.features.parameters():
    param.requires_grad = True

model.eval()

# ==========================================================
# Image Transform
# ==========================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================================
# Function
# ==========================================================

def generate_gradcam(image_path):

    # ----------------------------
    # Read Image
    # ----------------------------
    image = Image.open(image_path).convert("RGB")
    resized_image = image.resize((224,224))
    rgb_img = np.array(resized_image).astype(np.float32)/255.0
    input_tensor = transform(image).unsqueeze(0).to(device)

    # ----------------------------
    # Prediction
    # ----------------------------

    with torch.no_grad():

        output = model(input_tensor)

        predicted_class = output.argmax(dim=1).item()

        confidence = torch.softmax(output, dim=1)[0][predicted_class].item()

    classes = [
        "NORMAL",
        "PNEUMONIA"
    ]

    # ----------------------------
    # GradCAM
    # ----------------------------

    target_layers = [
        model.features[8]
    ]

    cam = GradCAM(
        model=model,
        target_layers=target_layers
    )

    targets = [
        ClassifierOutputTarget(predicted_class)
    ]

    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=targets
    )[0]

    visualization = show_cam_on_image(
        rgb_img,
        grayscale_cam,
        use_rgb=True
    )

    # ----------------------------
    # Save
    # ----------------------------

    os.makedirs("outputs", exist_ok=True)

    save_path = "outputs/gradcam.jpg"

    cv2.imwrite(
        save_path,
        cv2.cvtColor(
            visualization,
            cv2.COLOR_RGB2BGR
        )
    )

    return (
        classes[predicted_class],
        confidence,
        save_path
    )


# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":

    image_path = "uploads/IM-0001-0001.jpeg"

    prediction, confidence, output_path = generate_gradcam(
        image_path
    )

    print("=" * 60)

    print(f"Prediction : {prediction}")

    print(f"Confidence : {confidence * 100:.2f}%")

    print(f"GradCAM Saved : {output_path}")

    print("=" * 60)

    plt.imshow(Image.open(output_path))
    plt.axis("off")