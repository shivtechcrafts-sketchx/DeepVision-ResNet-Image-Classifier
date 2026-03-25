import streamlit as st
from PIL import Image
from src.predict import predict_image

st.set_page_config(page_title="Real Image Classifier", layout="centered")

st.title("🚀 Real-World Image Classifier (ResNet50)")

uploaded_file = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_column_width=True)

    label, confidence, probs = predict_image(image)

    st.success(f"Prediction: {label}")
    st.metric("Confidence", f"{confidence:.2%}")

    st.subheader("📊 Class Probabilities")
    st.bar_chart(probs)