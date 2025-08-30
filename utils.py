import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import cifar10, fashion_mnist
from tensorflow.image import resize
from PIL import Image

def prepare_sample_data(out_dir='data', classes=('cat','dog'), samples_per_class=500, img_size=(160,160)):
    """
    Prepares a small cats vs dogs dataset.
    - Primary source: CIFAR-10 (class 3 = cat, 5 = dog)
    - Fallback: Fashion-MNIST (0 = cat placeholder, 2 = dog placeholder)
    
    Creates folder structure:
      data/train/cat, data/train/dog, data/val/cat, data/val/dog
    """

    # Ensure output folders exist
    for split in ['train', 'val']:
        for c in classes:
            os.makedirs(os.path.join(out_dir, split, c), exist_ok=True)

    try:
        # Try CIFAR-10 first
        print("📥 Loading CIFAR-10 dataset...")
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        class_map = {3: 'cat', 5: 'dog'}
    except Exception:
        # Fallback to Fashion-MNIST
        print("⚠️ CIFAR-10 download failed. Falling back to Fashion-MNIST...")
        (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
        # Add channel dimension (grayscale → RGB-like shape)
        x_train = np.expand_dims(x_train, -1).repeat(3, axis=-1)
        x_test = np.expand_dims(x_test, -1).repeat(3, axis=-1)
        class_map = {0: 'cat', 2: 'dog'}

    # Merge train + test
    X = np.concatenate([x_train, x_test])
    y = np.concatenate([y_train, y_test]).flatten()

    # Keep only cat & dog classes
    mask = np.isin(y, list(class_map.keys()))
    X, y = X[mask], y[mask]

    # Collect balanced subset
    X_out, y_out = [], []
    for class_id, class_name in class_map.items():
        idx = np.where(y == class_id)[0][:samples_per_class]
        X_out.append(X[idx])
        y_out.extend([class_name] * len(idx))

    X_out = np.concatenate(X_out)
    y_out = np.array(y_out)

    # Resize images
    X_resized = np.array([resize(img, img_size).numpy().astype("uint8") for img in X_out])

    # Save into folder structure
    split_idx = int(0.8 * len(X_resized))
    for i, (img, label) in enumerate(zip(X_resized, y_out)):
        split = "train" if i < split_idx else "val"
        path = os.path.join(out_dir, split, label, f"{i}.jpg")
        tf.keras.utils.save_img(path, img)

    print(f"✅ Dataset ready at {out_dir} ({len(X_resized)} images, {len(classes)} classes).")


def load_and_prep_image(img, img_size=(160,160), scale=True):
    if isinstance(img, str):  # file path
        img = tf.io.read_file(img)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, img_size)
    elif isinstance(img, Image.Image):  # PIL image
        img = img.resize(img_size)  # PIL resize
        img = np.array(img)
        img = tf.convert_to_tensor(img, dtype=tf.float32)
    elif hasattr(img, "getvalue"):  # Streamlit UploadedFile
        img = tf.image.decode_jpeg(img.getvalue(), channels=3)
        img = tf.image.resize(img, img_size)

    if scale:
        img = img / 255.0

    return img

