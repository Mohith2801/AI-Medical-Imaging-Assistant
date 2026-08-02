# 🩺 AI Medical Imaging Assistant

<p align="center">

![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?style=for-the-badge&logo=pytorch)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?style=for-the-badge&logo=opencv)
![Grad-CAM](https://img.shields.io/badge/Explainable%20AI-GradCAM-orange?style=for-the-badge)

</p>

<p align="center">
An AI-powered medical imaging application that classifies Chest X-Ray images using <b>EfficientNet-B0</b>, explains predictions with <b>Grad-CAM</b>, generates an <b>AI-assisted clinical report</b>, and creates a downloadable <b>PDF medical report</b>.
</p>

---

# 🚀 Live Demo

### 🌐 Streamlit Application

👉 **https://ai-medical-imaging-assistant-bikqzf9ssf654jzgbhyjqc.streamlit.app/**

---

# 🎬 Application Demo

<p align="center">
<img src="assets/demo.gif" width="900">
</p>

---

# 📖 Project Overview

The **AI Medical Imaging Assistant** is an end-to-end Deep Learning application for automated Chest X-Ray analysis.

Users can upload a Chest X-Ray image, and the application:

- Predicts whether the X-Ray is **NORMAL** or **PNEUMONIA**
- Displays prediction confidence and AI clinical metadata
- Generates a **Grad-CAM heatmap** for explainable AI
- Produces an **AI-assisted clinical report**
- Allows downloading a professional **PDF medical report**

> **Disclaimer:** This application is intended for educational and research purposes only and should not be used as a substitute for professional medical diagnosis.

---

# ✨ Features

- 🩻 Chest X-Ray Classification
- 🧠 EfficientNet-B0 Transfer Learning
- 🔥 Explainable AI using Grad-CAM
- 🤖 AI-generated Clinical Report
- 📊 Confidence & Risk Assessment
- 📄 PDF Medical Report Generation
- 🌐 Interactive Streamlit Interface
- ⚡ Fast Image Analysis

---

# 📸 Application Screenshots

## 🏠 Home Page

<p align="center">
<img src="assets/home.png" width="900">
</p>

---

## 📊 AI Clinical Metadata

<p align="center">
<img src="assets/metadata.png" width="900">
</p>

---

## 🩻 Prediction & Grad-CAM

<p align="center">
<img src="assets/prediction.png" width="900">
</p>

---

## 🤖 AI Clinical Report

<p align="center">
<img src="assets/report.png" width="900">
</p>

---

# 🏗️ Project Workflow

```text
                Chest X-Ray Image
                        │
                        ▼
                Image Preprocessing
                        │
                        ▼
             EfficientNet-B0 Prediction
                        │
        ┌───────────────┴───────────────┐
        │                               │
        ▼                               ▼
 Disease Prediction             Confidence Score
        │
        ▼
     Grad-CAM Heatmap
        │
        ▼
 OpenRouter GPT-4.1 Mini
        │
        ▼
 AI Clinical Interpretation
        │
        ▼
 Downloadable PDF Report
```

---

# 🧠 Deep Learning Model

| Component | Details |
|-----------|---------|
| Model | EfficientNet-B0 |
| Framework | PyTorch |
| Transfer Learning | Yes |
| Classes | NORMAL / PNEUMONIA |
| Loss Function | CrossEntropyLoss |
| Optimizer | Adam |
| Explainability | Grad-CAM |

---

# 🤖 AI Clinical Report

The application integrates **OpenRouter GPT-4.1 Mini** to generate a structured clinical report including:

- 🩺 Clinical Interpretation
- 🔥 Explainable AI Summary
- 📈 Confidence Assessment
- 💊 Clinical Recommendations
- ⚠️ Model Limitations
- 📌 Medical Disclaimer

---

# 🛠️ Tech Stack

### Frontend

- Streamlit

### Backend

- Python

### Deep Learning

- PyTorch
- Torchvision

### Computer Vision

- OpenCV
- Pillow

### Explainable AI

- Grad-CAM

### Generative AI

- OpenRouter API
- GPT-4.1 Mini

### Report Generation

- ReportLab

### Utilities

- NumPy
- Pandas
- Matplotlib

---

# 📂 Project Structure

```text
AI-Medical-Imaging-Assistant/
│
├── assets/
│   ├── demo.gif
│   ├── home.png
│   ├── metadata.png
│   ├── prediction.png
│   └── report.png
│
├── backend/
│   ├── ai.py
│   ├── dataset.py
│   ├── evaluate.py
│   ├── gradcam.py
│   ├── model.py
│   ├── predict.py
│   ├── report.py
│   ├── train.py
│   └── utils.py
│
├── models/
│   └── pneumonia_model.pth
│
├── app.py
├── requirements.txt
├── runtime.txt
├── .env.example
└── README.md
```

---

# ⚙️ Installation

### Clone the Repository

```bash
git clone https://github.com/Mohith2801/AI-Medical-Imaging-Assistant.git
```

### Navigate into the Project

```bash
cd AI-Medical-Imaging-Assistant
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Create a `.env` File

```env
OPENROUTER_API_KEY=YOUR_OPENROUTER_API_KEY
```

### Run the Application

```bash
streamlit run app.py
```

---

# 📂 Dataset

The dataset is **not included** in this repository because of its size.

Download it from Kaggle:

**Chest X-Ray Images (Pneumonia)**

https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Expected directory structure:

```text
dataset/
└── chest_xray/
    ├── train/
    ├── test/
    └── val/
```

---

# 🚀 Future Improvements

- Multi-class Chest Disease Classification
- DICOM Image Support
- Doctor Authentication Portal
- Patient History Integration
- Model Performance Dashboard
- GPU Fine-Tuning
- Cloud Model Serving
- Mobile Application

---

# ⚠️ Medical Disclaimer

This application is intended **only for educational, research, and demonstration purposes**.

The predictions and AI-generated reports generated by this application **must not be considered medical advice or a confirmed diagnosis**.

Always consult a qualified physician or radiologist for medical interpretation and healthcare decisions.

---

# 👨‍💻 Author

**Narra Mohith Charan**

- GitHub: https://github.com/Mohith2801

---

# ⭐ Support

If you found this project useful, consider giving it a **⭐ Star** on GitHub.

Your support is appreciated!
