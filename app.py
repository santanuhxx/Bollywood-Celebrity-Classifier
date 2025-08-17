import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import json
import os

MODEL_PATH = "model.h5"
model = load_model(MODEL_PATH)
IMG_SIZE = (224, 224)

CLASS_INDICES_PATH = "class_indices.json"
if os.path.exists(CLASS_INDICES_PATH):
    with open(CLASS_INDICES_PATH, "r") as f:
        class_indices = json.load(f)
    class_names = list(class_indices.keys())
else:
    class_names = [f"Class {i}" for i in range(model.output_shape[-1])]

st.set_page_config(page_title="Bollywood Celebrity Classifier", layout="centered")
st.title("🎬 Bollywood Celebrity Image Classifier")
st.markdown("✨ Check what celebrity you look like ✨") 
st.markdown(" Made with ❤️ by **Santanu**")


st.sidebar.header("📤 Upload your image")
uploaded_file = st.sidebar.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", width=300)


    image_resized = img.resize(IMG_SIZE)
    img_array = image.img_to_array(image_resized) / 255.0
    image_batch = np.expand_dims(img_array, axis=0)

    with st.spinner("🔍 Classifying..."):
        prediction = model.predict(image_batch)
        predicted_class = class_names[np.argmax(prediction)]

    st.success(f"✨ You look like: **{predicted_class}** 🎬")


    st.subheader("📊 Confidence Scores")
    scores = prediction[0]
    fig, ax = plt.subplots(figsize=(20, 6))

    ax.bar(class_names, scores, color="skyblue")
    ax.set_ylabel("Confidence")
    ax.set_ylim([0, 1])
    ax.set_title("Model Confidence for Each Celebrity")
    plt.xticks(rotation=30, ha="right")
    st.pyplot(fig)
else:
    st.info("⬅️ Please upload an image to start classification.")
