# 🐦 Bird Species Identification from Audio Using Mel-Spectrogram-Based Deep Learning with Grad-CAM

## 🎯 Project Objective

Develop a deep-learning-based system to identify bird species from audio recordings using Mel-spectrogram representations and the EfficientNetB0 architecture.

The system also uses Grad-CAM (Gradient-weighted Class Activation Mapping) to visualize the time-frequency regions that influence the model's predictions, improving the interpretability of the classification results.


## Project Dashboard

![BirdScope Dashboard](docs/images/dashboard.webp.png)

## 📂 Dataset

**Dataset:** BirdCLEF 2023

- 🐦 Selected species: 20
- 🎧 Total original audio recordings: 7,245
- 📚 Training recordings: 5,071
- 🔍 Validation recordings: 1,087
- 🧪 Testing recordings: 1,087

The selected recordings are distributed across 20 bird species. The dataset is split into training, validation, and testing subsets at the original-recording level before audio segmentation to help prevent data leakage.

## ⚙️ Main Pipeline

```text
🎧 Bird Audio Recording
        ↓
🔊 Audio Loading and Preprocessing
        ↓
✂️ Audio Segmentation
        ↓
📊 Mel-Spectrogram Generation
        ↓
🧠 EfficientNetB0
        ↓
🐦 Bird Species Classification
        ↓
📈 Predicted Species and Confidence
        ↓
🔥 Grad-CAM Visualization
```

## 🛠️ Technologies

- Python
- TensorFlow / Keras
- EfficientNetB0
- Librosa
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit
- OpenCV
- Grad-CAM

## 📁 Project Structure

- `data/` — Dataset and metadata
- `models/` — Trained model files
- `notebooks/` — Experimentation and analysis
- `src/` — Data processing and model implementation
- `app/` — Streamlit web application
- `outputs/` — Spectrograms, plots, predictions, and Grad-CAM visualizations
- `tests/` — Project tests

## 🎯 Expected Output

The system is designed to accept a bird audio recording and provide:

- 🐦 Predicted bird species
- 📊 Prediction confidence
- 🔥 Grad-CAM visualization highlighting important time-frequency regions

Model performance will be evaluated using the held-out test dataset after training and implementation.
