import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "skin_cancer_model.keras"
CLASS_PATH = BASE_DIR / "class_names.json"
IMAGE_SIZE = (224, 224)

DEFAULT_CLASSES = [
    "actinic keratosis",
    "basal cell carcinoma",
    "dermatofibroma",
    "melanoma",
    "nevus",
    "pigmented benign keratosis",
    "seborrheic keratosis",
    "squamous cell carcinoma",
    "vascular lesion",
]

st.set_page_config(
    page_title="Skin Cancer Image Classifier",
    page_icon="🔬",
    layout="centered",
)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

def load_class_names():
    if CLASS_PATH.exists():
        with open(CLASS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return DEFAULT_CLASSES

def prepare_image(image):
    image = image.convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(array, axis=0)

st.title("Skin Cancer Image Classification")
st.write(
    "Upload a skin-lesion image to see the model's predicted image category. "
    "This is an educational machine-learning demonstration only."
)

model = load_model()
class_names = load_class_names()

if model is None:
    st.error(
        "Model file not found. Place skin_cancer_model.keras in the same "
        "GitHub folder as this Python file."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    if st.button("Classify Image", type="primary"):
        try:
            batch = prepare_image(image)
            probabilities = model.predict(batch, verbose=0)[0]

            if len(probabilities) != len(class_names):
                st.error(
                    "The number of model outputs does not match class_names.json. "
                    "Check that the correct trained model and class order are used."
                )
                st.stop()

            best_index = int(np.argmax(probabilities))
            predicted_class = class_names[best_index]
            confidence = float(probabilities[best_index]) * 100

            st.subheader("Model output")
            st.write(f"**Predicted category:** {predicted_class}")
            st.write(f"**Model score:** {confidence:.2f}%")

            st.caption(
                "The score is the model's confidence-like output, not the "
                "probability that a person has cancer."
            )

            st.subheader("Scores for all categories")
            for name, score in sorted(
                zip(class_names, probabilities),
                key=lambda item: float(item[1]),
                reverse=True,
            ):
                st.write(f"{name}: {float(score) * 100:.2f}%")
                st.progress(float(np.clip(score, 0.0, 1.0)))

        except Exception as exc:
            st.error(f"Could not process this image: {exc}")

st.warning(
    "Important: This app is not a medical device and cannot diagnose, rule out, "
    "or confirm skin cancer. Image predictions can be wrong. Do not make health "
    "decisions from this result. For a skin concern, ask a qualified healthcare "
    "professional."
)
