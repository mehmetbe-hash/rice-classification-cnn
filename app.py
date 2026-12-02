import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import cv2

model = load_model('rice_model.keras')

def process_image(img):
    img = np.array(img.convert("RGB"))
    img = cv2.resize(img, (64, 64))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

st.title("Rice Classification")
st.write("Upload an image of a rice grain to classify its variety:")
file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
file or st.stop()
img = Image.open(file)
st.image(img, caption='Uploaded Image', use_container_width=True)
image = process_image(img)
prediction = model.predict(image)
predicted_class = np.argmax(prediction)
confidence = np.max(prediction) * 100
class_names = ['Arborio', 'Basmati', 'Ipsala', 'Jasmine', 'Karacadag']
st.write(f"Prediction: {class_names[predicted_class]} (%{confidence:.2f})")