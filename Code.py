import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

st.set_page_config(page_title="Camera Classifier", page_icon="📸")

st.title("📸 Image Classifier with GoogLeNet")

# Camera selection
camera_option = st.radio("Select Camera:", ["Front", "Back"])
st.write(f"Using {camera_option} Camera")

# Load GoogLeNet/Inception model
@st.cache_resource
def load_model():
    model = tf.keras.applications.InceptionV3(
        weights='imagenet',
        input_shape=(224,224,3)
    )
    return model

model = load_model()

# Image capture
img_file = st.camera_input("Take a photo", key=camera_option)

if img_file is not None:
    # Load image
    img = Image.open(img_file)
    
    # Display image
    st.image(img, caption="Captured Image", use_container_width=True)
    
    # Resize to 224x224 (MATLAB imresize equivalent)
    img_resized = img.resize((224, 224))
    
    # Convert to array
    img_array = np.array(img_resized)
    img_array = tf.keras.applications.inception_v3.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    
    # Classify
    predictions = model.predict(img_array)
    decoded = tf.keras.applications.inception_v3.decode_predictions(predictions, top=1)[0]
    
    # Display result
    label = decoded[0][1]
    confidence = decoded[0][2] * 100
    
    st.success(f"**Classification:** {label}")
    st.info(f"**Confidence:** {confidence:.2f}%")
    
    # MATLAB-style debug info
    st.write("---")
    st.write("### Debug Info (MATLAB style):")
    
    img_np = np.array(img)
    st.write(f"**size of img:** {img_np.shape}")
    st.write(f"**class of img:** {type(img_np).__name__}")
    st.write(f"**min of img:** {img_np.min()}")
    st.write(f"**max of img:** {img_np.max()}")
    
    st.caption(f"Title: {label}")
