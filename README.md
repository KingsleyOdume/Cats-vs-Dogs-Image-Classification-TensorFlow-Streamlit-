# 🐾 Cats vs Dogs Image Classification (TensorFlow + Streamlit)

A deep learning project to classify images of **cats vs dogs** using **Convolutional Neural Networks (CNNs)** built with TensorFlow/Keras, and deployed with Streamlit for real-time predictions.

---

## 🚀 Features
- Train a CNN on the Cats vs Dogs dataset
- Save model (`cnn_model.h5`) and label mapping (`class_indices.json`)
- Upload an image via Streamlit app to get instant predictions
- Displays predicted label (Cat/Dog) with confidence score
- Easily extendable to other image classification tasks

---

## 🛠 Tech Stack
- **Python 3.12**
- **TensorFlow / Keras**
- **NumPy, Pandas**
- **Matplotlib** (visualizations)
- **Streamlit** (deployment)

---

## 📂 Project Structure
image-classification-deep-learning/
│── app.py # Streamlit app for predictions
│── train.py # Training script
│── src/models.py # Model architecture
│── models/
│ ├── cnn_model.h5 # Saved trained model
│ └── class_indices.json # Label mapping
│── datasets/ # Training & test data
│── requirements.txt # Python dependencies


---

## ⚙️ Setup Instructions

### 1️⃣ Clone the repo

git clone https://github.com/KingsleyOdume/image-classification-deep-learning.git
cd image-classification-deep-learning

2️⃣ Create virtual environment
python3 -m venv env
source env/bin/activate  # macOS/Linux
env\Scripts\activate     # Windows

3️⃣ Install dependencies
pip install -r requirements.txt

4️⃣ Train the model
python train.py
Model will be saved at models/cnn_model.h5
Label mapping at models/class_indices.json

5️⃣ Run Streamlit app
streamlit run app.py

Upload a Cat/Dog image to test predictions.

📊 Sample Results
Image	Prediction	Confidence
🐱 Cat	Cat	0.95
🐶 Dog	Dog	0.91

🌟 Future Improvements
Use Transfer Learning (e.g., MobileNet, ResNet)
Train with larger datasets for higher accuracy
Add multi-class classification support
Deploy on Streamlit Cloud or Docker

👤 Author
Kingsley Odume
Portfolio: https://kingsleyodume.online
GitHub: https://github.com/KingsleyOdume
LinkedIn: https://linkedin.com/in/kingsleyodume
