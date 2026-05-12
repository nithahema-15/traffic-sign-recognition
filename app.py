import json
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "saved_model"
CLASS_PATH = ROOT / "models" / "class_names.json"

st.set_page_config(page_title="Traffic Sign Recognition", page_icon="🚦", layout="centered")

st.title("🚦 Traffic Sign Recognition")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

uploaded_file = st.file_uploader(
    "Upload a traffic sign image",
    type=["jpg", "jpeg", "png", "bmp", "ppm", "webp"]
)

class_labels = {
    0: "Speed Limit 15",
    1: "Speed Limit 30",
    2: "Speed Limit 40",
    3: "Speed Limit 50",
    4: "Speed Limit 60",
    5: "Speed Limit 70",
    6: "Speed Limit 80",
    7: "Ahead or Turn Left Only",
    8: "Yield / Give Way",
    9: "No Straight Ahead",
    10: "No Left Turn",
    11: "No Left and Right Turn",
    12: "No Right Turn",
    13: "No Overtaking",
    14: "No U Turn",
    15: "No Motor Vehicles",
    16: "No Horn",
    17: "No Entry",
    18: "No Stopping / No Parking",
    19: "Straight Ahead or Turn Right",
    20: "Ahead Only",
    21: "Turn Left",
    22: "Right and Left",
    23: "Right Turn",
    24: "Keep Left",
    25: "Keep Right",
    26: "Roundabout",
    27: "Parking Sign",
    28: "Horn Sign"
}

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", width='stretch')

    model = load_model()

    resized = image.resize((32, 32))
    array = np.array(resized).astype(np.float32) / 255.0
    array = np.expand_dims(array, axis=0)

    

    prediction = model.predict(array, verbose=0)[0]

    index = int(np.argmax(prediction))

    confidence = float(prediction[index])

    predicted_label = class_labels.get(index, "Unknown Sign")

    st.success(f"Prediction: {predicted_label}")

    st.write(f"Confidence: {confidence * 100:.2f}%")

    print(f"Prediction: {predicted_label} confidence={confidence:.4f}")

else:
    st.info("Upload an image to get prediction")