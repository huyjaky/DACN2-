import requests
from PIL import Image
import io
import streamlit as st

FASTAPI_URL_UNET = "http://127.0.0.1:8000/unet"
FASTAPI_URL_DEEPLABV3 = "http://127.0.0.1:8000/deeplabv3"
FASTAPI_URL_LRASPP = "http://127.0.0.1:8000/lraspp"


uploaded_file = st.file_uploader("Upload image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}

    st.title("U-Net Prediction")
    response = requests.post(FASTAPI_URL_UNET, files=files)

    if response.status_code == 200:
        img = Image.open(io.BytesIO(response.content))
        col1, col2 = st.columns(2)
        with col1:
            st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
        with col2:
            st.image(img, caption="Predicted Image", use_container_width=True)
    else:
        st.error(f"Error: {response.status_code} - {response.text}")

    st.title("DeepLabV3 Prediction")
    response = requests.post(FASTAPI_URL_DEEPLABV3, files=files)

    if response.status_code == 200:
        img = Image.open(io.BytesIO(response.content))
        col1, col2 = st.columns(2)
        with col1:
            st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
        with col2:
            st.image(img, caption="Predicted Image", use_container_width=True)
    else:
        st.error(f"Error: {response.status_code} - {response.text}")

    st.title("LRASPP Prediction")
    response = requests.post(FASTAPI_URL_LRASPP, files=files)

    if response.status_code == 200:
        img = Image.open(io.BytesIO(response.content))
        col1, col2 = st.columns(2)
        with col1:
            st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
        with col2:
            st.image(img, caption="Predicted Image", use_container_width=True)
    else:
        st.error(f"Error: {response.status_code} - {response.text}")
