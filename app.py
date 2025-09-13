
import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import os

CLASSES = ["NORMAL", "PNEUMONIA"]


@st.cache_resource
def load_model():
    """Load the trained TensorFlow model"""
    model_path = "models/final_model.h5"
    if not os.path.exists(model_path):
        st.error(f"Model file not found at {model_path}")
        return None

    try:
        model = keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def preprocess_image(image):
    """
    Preprocess PIL image for model input
    """
    # Resize to 150x150 (or your model's input size)
    image = image.resize((150, 150))

    # Convert to grayscale if not already
    if image.mode != 'L':
        image = image.convert('L')

    # Convert to numpy array
    img_array = np.array(image)

    # Add batch and channel dimensions
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array = np.expand_dims(img_array, axis=-1)  # Add channel dimension

    # Normalize pixel values
    img_array = img_array.astype('float32') / 255.0

    return img_array


st.set_page_config(page_title="Pneumonia Detection", page_icon="🩺", layout="centered")
st.title("🩺 Pneumonia Detection (X-ray)")


uploaded = st.file_uploader("Upload a chest X-ray (.png/.jpg)", type=["png", "jpg", "jpeg"])

if uploaded:
    # Load and display image
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded X-ray", use_container_width=True)

    # Preprocess image
    processed_image = preprocess_image(image)

    # Load model
    model = load_model()

    if model is not None:
        # Make prediction
        try:
            predictions = model.predict(processed_image, verbose=0)
            probs = predictions[0]  # Get first batch element

            # Get prediction
            pred_idx = int(np.argmax(probs))
            pred_name = CLASSES[pred_idx]
            confidence = float(probs[pred_idx])

            # Display results
            st.subheader(f"Prediction: **{pred_name}**")
            st.write(f"Confidence: {confidence:.2%}")
            st.progress(confidence)

            # Display probabilities
            st.write("Probability distribution:")
            col1, col2 = st.columns(2)

            with col1:
                st.metric("NORMAL", f"{probs[0]:.2%}")
            with col2:
                st.metric("PNEUMONIA", f"{probs[1]:.2%}")

            # Optional: show detailed probabilities
            with st.expander("Detailed probabilities"):
                st.json({CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))})

        except Exception as e:
            st.error(f"Error making prediction: {e}")
    else:
        st.error("Failed to load model. Please check if the model file exists.")