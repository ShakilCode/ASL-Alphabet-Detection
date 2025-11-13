import keras
from keras.models import load_model
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ---------- Page Configuration ----------
st.set_page_config(
    page_title="American Sign Language Detection",
    page_icon="🔤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Load Model ----------
model = load_model('American_Sign_Language_Detection.keras')

class_names = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N',
    'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'del', 'nothing', 'space'
]

# ---------- Sidebar ----------
st.sidebar.image("assets/logo.png", width=150)
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "About"])

if page == "About":
    st.title("About This App")
    st.markdown("""
    **American Sign Language Detection** is a professional-grade CNN-based model 
    that predicts American Sign Language alphabets from uploaded images. 
    This app is built with Streamlit and TensorFlow/Keras.
    
    **Features:**
    - **Model:** CNN
    - **Framework:** TensorFlow & Keras
    - **Front-end:** Streamlit
    - **Image Size:** 180x180 
    """)

# ---------- Main App ----------
if page == "Home":
    st.title("🔤 American Sign Language Detection 🖐️🤟")
    st.markdown(
        "Upload an image to classify the American Sign Language (ASL) alphabet.")

    # Upload Image
    uploaded_file = st.file_uploader(
        "Choose an image", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image",
                 width=250)  # Fixed parameter

        # ---------- Prediction ----------
        with st.spinner('Classifying...'):
            # Keep 180x180 for model input
            input_image = image.resize((180, 180))
            input_array = tf.keras.utils.img_to_array(input_image)
            input_array = tf.expand_dims(input_array, 0)
            predictions = model.predict(input_array)
            probabilities = tf.nn.softmax(predictions[0])

            # Display Results
            predicted_class = class_names[np.argmax(probabilities)]
            confidence = np.max(probabilities)

            st.success(f"**Prediction:** {predicted_class}")
            st.info(f"**Confidence:** {confidence*100:.2f}%")

            # Show all probabilities as a bar chart
            st.subheader("All Class Probabilities")
            prob_dict = {class_names[i]: float(
                probabilities[i]) for i in range(len(class_names))}
            st.bar_chart(prob_dict)

        st.markdown("---")
        st.caption("Professional Streamlit App | Built by Shakil Ahamad Yunus")
