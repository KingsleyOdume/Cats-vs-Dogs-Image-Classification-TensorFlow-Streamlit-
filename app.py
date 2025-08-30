import streamlit as st
import numpy as np
import tensorflow as tf
import os, json
from PIL import Image
from src.utils import load_and_prep_image, prepare_sample_data

# Page config
st.set_page_config(page_title="Image Classification Demo", layout="centered")
st.title("🖼️ Image Classification Demo (Cats vs Dogs)")
st.write("Upload an image or try sample images after you train the model. Uses MobileNetV2 transfer learning.")

# Paths
MODEL_PATH = "models/cnn_model.h5"
CLASS_INDICES_PATH = "models/class_indices.json"

# Load model
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        st.success("✅ Loaded trained model.")
    except Exception as e:
        st.error(f"❌ Failed to load model: {e}")
else:
    st.warning("⚠️ No trained model found. Run `python train.py` first.")

# Load class labels
if os.path.exists(CLASS_INDICES_PATH):
    with open("models/class_indices.json", "r") as f:
        class_indices = json.load(f)
    labels = {v: k for k, v in class_indices.items()}
else:
    labels = ["cat", "dog"]  # fallback if JSON not found

# Sidebar
st.sidebar.header("Options")
if st.sidebar.button("📥 Prepare sample data (CIFAR-10)"):
    prepare_sample_data(out_dir='data', samples_per_class=300, img_size=(160, 160))
    st.sidebar.success("✅ Sample data prepared in `data/` (train/val). Run `python train.py` to train.")

st.sidebar.markdown("---")
st.sidebar.write("If you haven't trained a model yet, run:\n\n```bash\npython train.py\n```")

# Upload image
uploaded_file = st.file_uploader("📂 Upload an image (jpg/png)", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # Show uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_column_width=True)

    # Preprocess (must match train.py size)
    x = np.array(image.resize((128, 128))) / 255.0
    x = np.expand_dims(x, axis=0)

    # Predict
    if model is None:
        st.warning("⚠️ No trained model loaded. Train with `python train.py` and reload app.")
    else:
        preds = model.predict(x)[0]
        top_idx = np.argmax(preds)
        st.markdown(f"**Prediction:** {labels[top_idx]} ({preds[top_idx]*100:.2f}% confidence)")

        st.write("### 🔎 Class probabilities")
        for i, l in enumerate(labels):
            st.write(f"- {l}: {preds[i]*100:.2f}%")
else:
    st.info("📌 Upload an image to classify, or train a model using `python train.py`.")

st.markdown("---")
st.caption("Built with TensorFlow Keras & Streamlit — Kingsley Odume")
