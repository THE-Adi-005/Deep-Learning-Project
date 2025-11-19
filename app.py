import streamlit as st
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import numpy as np
import os

# --- CONFIGURATION (UPDATE THESE) ---
MODEL_PATH = "New_dataset\outputs\effnetv2_final.h5"
IMG_SIZE = (224, 224)
# You MUST provide your class names in the same order as your model was trained on
# This list can be generated from your dataset folders
CLASS_NAMES = sorted([d for d in os.listdir(r"C:\Users\Adithya R\DL Project\New_code\activity_split\train") if os.path.isdir(os.path.join(r"C:\Users\Adithya R\DL Project\New_code\activity_split\train", d))])

# --- HELPER FUNCTIONS ---

@st.cache_resource
def load_model():
    """Loads the model and caches it for efficiency."""
    try:
        model = keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Error loading the model: {e}")
        return None

def preprocess_image(image):
    """Preprocesses an image for model prediction."""
    img = image.resize(IMG_SIZE)
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    # Use the appropriate preprocessing function for your model
    return keras.applications.resnet50.preprocess_input(img_array)

def predict(image, model):
    """Makes a prediction and returns the label and confidence."""
    preprocessed_img = preprocess_image(image)
    predictions = model.predict(preprocessed_img)
    predicted_class_index = np.argmax(predictions[0])
    predicted_class_label = CLASS_NAMES[predicted_class_index]
    confidence = np.max(predictions[0]) * 100
    return predicted_class_label, confidence

# --- STREAMLIT APP LAYOUT ---

st.title("Activity Recognition from Image")
st.markdown("Upload an image to get an activity prediction.")

# Load the model once
model = load_model()

if model:
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption='Uploaded Image', use_column_width=True)
        st.write("")
        st.write("Classifying...")
        
        # Make a prediction
        label, confidence = predict(image, model)
        
        st.success(f"Prediction: **{label}**")
        st.info(f"Confidence: **{confidence:.2f}%**")