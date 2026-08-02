from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

import streamlit as st
import os

try:
    api_key = st.secrets["OPENROUTER_API_KEY"]
except Exception:
    api_key = os.getenv("OPENROUTER_API_KEY")

client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1"
)

def generate_explanation(prediction, confidence):

    # ------------------------------------
    # Confidence Level
    # ------------------------------------

    if confidence >= 95:
        confidence_level = "★★★★★ Very High"
        risk = "🟢 Low"

    elif confidence >= 85:
        confidence_level = "★★★★☆ High"
        risk = "🟡 Moderate"

    elif confidence >= 70:
        confidence_level = "★★★☆☆ Moderate"
        risk = "🟠 Elevated"

    else:
        confidence_level = "★★☆☆☆ Low"
        risk = "🔴 High"

    prompt = f"""
You are an experienced Radiology AI Assistant helping healthcare professionals interpret AI-assisted Chest X-Ray analysis.

The deep learning model has already produced the following results:

Prediction: {prediction}

Confidence Score: {confidence:.2f}%

Confidence Category: {confidence_level}

Risk Level: {risk}

The metadata above has already been displayed to the user.
DO NOT repeat it.

Your task is ONLY to generate the clinical narrative.

Return the report in Markdown.
Return ONLY valid Markdown.

Do not start with sentences like:
"Here is the report."

Start immediately with:

## 🩻 Clinical Interpretation

Use the following sections exactly.

## 🩻 Clinical Interpretation

Explain in simple professional English:

- what this prediction generally suggests
- what pneumonia or normal findings usually indicate
- clearly mention that this is NOT a confirmed diagnosis
- explain that imaging findings should always be correlated with symptoms and laboratory investigations

Write approximately 100–120 words.

---

## 🔥 Explainable AI (Grad-CAM)

Explain:

- what Grad-CAM is
- why highlighted regions appear
- how Grad-CAM improves transparency
- why highlighted regions should NOT be interpreted as confirmed disease location

Write approximately 80–100 words.

---

## 📈 Confidence Assessment

Interpret the confidence score.

Explain:

- what this confidence level means
- why model confidence is different from diagnostic certainty
- mention that image quality and dataset limitations may affect confidence

---

## 💊 Clinical Recommendations

Provide five concise bullet points.

Recommendations should include:

- physician review
- correlate with symptoms
- compare with previous imaging
- consider additional investigations when clinically indicated
- follow-up if necessary

---

## ⚠ Limitations

Provide five concise bullet points describing limitations of AI-based image analysis.

Include ideas such as:

- dataset bias
- image quality
- patient history unavailable
- different imaging devices
- AI cannot replace clinicians

---

## 📌 Medical Disclaimer

Write a professional disclaimer explaining that:

- this report is AI generated
- intended for education and decision support
- should never replace a licensed radiologist or physician
- medical decisions must always be made by qualified healthcare professionals

Formatting Requirements:

- Use Markdown headings.
- Use bullet points where appropriate.
- Use bold text sparingly.
- Keep the complete report between 250 and 350 words.
- Do not repeat the prediction table or metadata already shown in the application.
"""

    try:
        response = client.chat.completions.create(
            model="openai/gpt-4.1-mini",
            max_tokens=900,
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert AI Radiology Assistant. "
                        "Provide medically responsible, educational explanations. "
                        "Never claim a confirmed diagnosis and always encourage clinical correlation."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )
        return response.choices[0].message.content

    except Exception as e:
        return f"""## ⚠ AI Report Unavailable

The AI-generated clinical report could not be created.

**Reason:**

{str(e)}

The image classification and Grad-CAM results are still available.

Please check:

- OpenRouter API key
- Internet connection
- Available API credits
"""