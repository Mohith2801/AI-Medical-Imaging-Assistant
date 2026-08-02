import os
from datetime import datetime

import streamlit as st

from backend.gradcam import generate_gradcam
from backend.ai import generate_explanation
from backend.report import generate_report


# ==========================================================
# Page Configuration
# ==========================================================

st.set_page_config(
    page_title="AI Medical Imaging Assistant",
    page_icon="🩺",
    layout="wide"
)


# ==========================================================
# Sidebar
# ==========================================================

with st.sidebar:

    st.title("🩺 AI Medical Imaging Assistant")

    st.markdown("### Version")
    st.success("v1.0")

    st.markdown("---")

    st.markdown("### AI Pipeline")

    st.write("📤 Upload Chest X-Ray")
    st.write("🧠 EfficientNet-B0 Prediction")
    st.write("🔥 Grad-CAM Explainability")
    st.write("🤖 AI Clinical Report")
    st.write("📄 PDF Report")

    st.markdown("---")

    st.markdown("### Model Information")

    st.info(
        """
Architecture : EfficientNet-B0

Classes :
• NORMAL
• PNEUMONIA

Input Size :
224 × 224
"""
    )

    st.markdown("---")

    st.warning(
        "This application is intended for educational purposes only and must not replace professional medical diagnosis."
    )


# ==========================================================
# Title
# ==========================================================

st.title("🩺 AI Medical Imaging Assistant")

st.markdown(
    "Upload a Chest X-Ray and let AI analyze it using Deep Learning, Explainable AI, and Generative AI."
)

st.divider()


# ==========================================================
# Upload Image
# ==========================================================

uploaded_file = st.file_uploader(
    "📤 Upload Chest X-Ray",
    type=["jpg", "jpeg", "png"]
)


# ==========================================================
# Main Application
# ==========================================================

if uploaded_file is not None:

    os.makedirs("uploads", exist_ok=True)

    image_path = os.path.join(
        "uploads",
        uploaded_file.name
    )

    with open(image_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    if st.button("🔍 Analyze Chest X-Ray", use_container_width=True):

        try:

            # ------------------------------------------------
            # Prediction + GradCAM
            # ------------------------------------------------

            with st.spinner("Analyzing Chest X-Ray..."):

                prediction, confidence, gradcam_path = generate_gradcam(
                    image_path
                )

            st.success("✅ Analysis Completed Successfully")

            # ------------------------------------------------
            # Confidence Category
            # ------------------------------------------------

            if confidence >= 0.95:

                confidence_level = "★★★★★ Very High"
                risk = "🟢 Low"

            elif confidence >= 0.85:

                confidence_level = "★★★★☆ High"
                risk = "🟡 Moderate"

            elif confidence >= 0.70:

                confidence_level = "★★★☆☆ Moderate"
                risk = "🟠 Elevated"

            else:

                confidence_level = "★★☆☆☆ Low"
                risk = "🔴 High"

            # ------------------------------------------------
            # AI Clinical Metadata
            # ------------------------------------------------

            st.divider()

            st.header("📊 AI Clinical Metadata")

            c1, c2, c3, c4 = st.columns(4)

            with c1:
                st.metric(
                    "🦠 Prediction",
                    prediction
                )

            with c2:
                st.metric(
                    "📊 Confidence",
                    f"{confidence*100:.2f}%"
                )

            with c3:
                st.metric(
                    "⚠ Risk Level",
                    risk
                )

            with c4:
                st.metric(
                    "🧠 Model",
                    "EfficientNet-B0"
                )

            c5, c6, c7 = st.columns(3)

            with c5:
                st.metric(
                    "📅 Date",
                    datetime.now().strftime("%d-%m-%Y")
                )

            with c6:
                st.metric(
                    "🕒 Time",
                    datetime.now().strftime("%H:%M")
                )

            with c7:
                st.metric(
                    "🖥 Device",
                    "CPU"
                )

            st.info(
                f"""
**Confidence Category:** {confidence_level}

**Image Type:** Chest X-Ray

**Analysis Status:** ✅ Completed Successfully
"""
            )

            # ------------------------------------------------
            # Images
            # ------------------------------------------------

            st.divider()

            left, right = st.columns(2)

            with left:

                st.subheader("🩻 Original Chest X-Ray")

                st.image(
                    image_path,
                    use_container_width=True
                )

            with right:

                st.subheader("🔥 Grad-CAM Heatmap")

                st.image(
                    gradcam_path,
                    use_container_width=True
                )

            # ------------------------------------------------
            # AI Report
            # ------------------------------------------------

            st.divider()

            st.header("🩺 AI Clinical Report")

            with st.spinner("Generating AI Clinical Report..."):

                explanation = generate_explanation(
                    prediction,
                    confidence * 100
                )

            with st.expander(
                "📋 View Complete Clinical Report",
                expanded=True
            ):

                st.markdown(explanation)

            # ------------------------------------------------
            # PDF Report
            # ------------------------------------------------

            pdf_path = generate_report(
                prediction,
                confidence * 100,
                image_path,
                gradcam_path,
                explanation
            )

            with open(pdf_path, "rb") as pdf:

                st.download_button(
                    label="⬇ Download Medical Report",
                    data=pdf,
                    file_name="AI_Medical_Report.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )

        except Exception as e:

            st.error(f"❌ Error : {e}")


# ==========================================================
# Footer
# ==========================================================

st.divider()

st.caption(
    "Built with ❤️ using PyTorch • EfficientNet-B0 • Streamlit • Grad-CAM • OpenRouter"
)