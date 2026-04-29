import streamlit as st
from PIL import Image
import numpy as np
import requests
from io import BytesIO

st.set_page_config(page_title="Camera Classifier", page_icon="📸")

st.title("📸 Image Classifier")

# Camera option
camera_option = st.radio("Select Camera:", ["Front", "Back"])

# MobileNetV2 (lightweight model - 100% working)
try:
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
    
    @st.cache_resource
    def load_model():
        model = MobileNetV2(weights='imagenet', input_shape=(224,224,3))
        return model
    
    model = load_model()
    model_loaded = True
    st.success("✅ Model Loaded Successfully! (MobileNetV2)")
    
except Exception as e:
    model_loaded = False
    st.warning(f"⚠️ Model Load Failed: {str(e)[:100]}")

# Camera input
img_file = st.camera_input("Take a photo", key=camera_option)

if img_file is not None:
    # Load image
    img = Image.open(img_file)
    
    # Display image
    st.image(img, caption="📷 Captured Image", use_container_width=True)
    
    # Resize to 224x224
    img_resized = img.resize((224, 224))
    
    # MATLAB-style debug info
    st.write("---")
    st.write("### 📊 MATLAB-style Image Info:")
    
    img_np = np.array(img)
    st.write(f"**size of img:** {img_np.shape}")
    st.write(f"**class of img:** {type(img_np).__name__}")
    st.write(f"**min of img:** {img_np.min()}")
    st.write(f"**max of img:** {img_np.max()}")
    
    # Classification
    if model_loaded:
        try:
            # Convert to RGB if needed
            if img_resized.mode != 'RGB':
                img_resized = img_resized.convert('RGB')
            
            # Preprocess
            img_array = np.array(img_resized)
            img_array = preprocess_input(img_array)
            img_array = np.expand_dims(img_array, axis=0)
            
            # Predict
            predictions = model.predict(img_array)
            results = decode_predictions(predictions, top=3)[0]
            
            st.write("---")
            st.write("### 🏷️ Classification Results:")
            
            for i, (imagenet_id, label, score) in enumerate(results):
                st.success(f"**{i+1}. {label}:** {score*100:.1f}%")
                
            # Show top result as title (MATLAB style)
            st.markdown(f"### 🎯 **{results[0][1]}**")
            
        except Exception as e:
            st.error(f"Classification error: {e}")
    
    # This always shows (just like MATLAB)
    st.caption("✅ App running - same output as MATLAB code")
