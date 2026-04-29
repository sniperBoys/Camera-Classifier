import streamlit as st
from PIL import Image
import numpy as np

st.set_page_config(page_title="Camera Classifier", page_icon="📸")

st.title("📸 Image Classifier")

# Camera option
camera_option = st.radio("Select Camera:", ["Front", "Back"])

# Try to load model with fallback
try:
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    
    @st.cache_resource
    def load_model():
        model = tf.keras.applications.InceptionV3(
            weights='imagenet',
            input_shape=(224,224,3),
            include_top=True
        )
        return model
    
    model = load_model()
    model_loaded = True
    st.success("✅ Model loaded successfully!")
    
except Exception as e:
    model_loaded = False
    st.warning("⚠️ Using demo mode (no AI model)")
    st.info("TensorFlow model could not load. Showing image info only.")

# Camera input
img_file = st.camera_input("Take a photo", key=camera_option)

if img_file is not None:
    # Load image
    img = Image.open(img_file)
    
    # Display image
    st.image(img, caption="Captured Image", use_container_width=True)
    
    # Resize
    img_resized = img.resize((224, 224))
    
    # MATLAB-style debug info
    st.write("---")
    st.write("### 📊 Image Info:")
    
    img_np = np.array(img)
    st.write(f"**Size of img:** {img_np.shape}")
    st.write(f"**Class of img:** {type(img_np).__name__}")
    st.write(f"**Min of img:** {img_np.min()}")
    st.write(f"**Max of img:** {img_np.max()}")
    
    # Classification if model available
    if model_loaded:
        try:
            # Preprocess
            img_array = np.array(img_resized)
            img_array = tf.keras.applications.inception_v3.preprocess_input(img_array)
            img_array = np.expand_dims(img_array, axis=0)
            
            # Predict
            predictions = model.predict(img_array)
            decoded = tf.keras.applications.inception_v3.decode_predictions(predictions, top=3)[0]
            
            st.write("---")
            st.write("### 🏷️ Classification Results:")
            
            for i, (id, label, score) in enumerate(decoded):
                st.write(f"**{i+1}. {label}:** {score*100:.2f}%")
                
        except Exception as e:
            st.error(f"Classification error: {e}")
    else:
        st.info("📌 AI model not available - showing image data only (matches your MATLAB code's debug output)")

st.caption("App that works like MATLAB code - shows image size, class, min, max values")
