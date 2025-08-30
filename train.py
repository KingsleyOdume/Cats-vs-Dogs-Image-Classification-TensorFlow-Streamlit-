import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from src.models import build_model
import os, json

# Paths
train_dir = "./datasets/cats_vs_dogs/cats_and_dogs_filtered"
test_dir = "./datasets/cats_vs_dogs/cats_and_dogs_filtered_extracted/cats_and_dogs_filtered"

# Parameters
img_size = (128, 128)
batch_size = 32
epochs = 10  # train longer for better results

# Data preprocessing
datagen = ImageDataGenerator(rescale=1./255)
train_data = datagen.flow_from_directory(
    train_dir, target_size=img_size, batch_size=batch_size, class_mode="categorical"
)
test_data = datagen.flow_from_directory(
    test_dir, target_size=img_size, batch_size=batch_size, class_mode="categorical"
)

# Build model
model = build_model(input_shape=(128, 128, 3), num_classes=len(train_data.class_indices))

# Train
history = model.fit(train_data, epochs=epochs, validation_data=test_data)

# Save model
os.makedirs("models", exist_ok=True)
model.save("models/cnn_model.h5")

# Save class indices mapping
with open("models/class_indices.json", "w") as f:
    json.dump(train_data.class_indices, f)

print("✅ Training complete. Model saved at models/cnn_model.h5")
print("✅ Label mapping saved at models/class_indices.json")
