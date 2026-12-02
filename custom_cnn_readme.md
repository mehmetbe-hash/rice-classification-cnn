# Rice Variety Classification (Custom CNN)

This project classifies rice grain images into five varieties (**Arborio**, **Basmati**, **Ipsala**, **Jasmine**, **Karacadag**) using a custom Convolutional Neural Network (CNN) trained from scratch on the **Rice Image Dataset** and served via a **Streamlit** web application.

## Dataset
- **Classes:** `Arborio`, `Basmati`, `Ipsala`, `Jasmine`, `Karacadag` (75,000 images total across 5 classes)
- **Split:** 80% training (60,000 images) / 20% validation (15,000 images), `seed=42`
- **Data Loading:** Memory-efficient batch streaming with `image_dataset_from_directory` and `label_mode="categorical"` on a local Windows CPU setup

## Model & Performance
- **Approach:** Custom CNN built and trained from scratch with TensorFlow/Keras
- **Reported Accuracy:** `95.4%`
- **Deployment:** Interactive Streamlit interface for uploading grain images and viewing predicted rice varieties

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```