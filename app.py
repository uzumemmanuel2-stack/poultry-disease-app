import streamlit as st
from PIL import Image
from model import load_model, predict_image, CLASS_NAMES

st.set_page_config(page_title="Poultry Disease Classifier", page_icon="🐔", layout="centered")

st.title("Poultry Disease Classifier")
st.write("Upload a poultry bird image to get a disease prediction for layers or broilers.")

model = load_model("model.pth")

st.sidebar.header("Instructions")
st.sidebar.write(
    "1. Upload a photo of a poultry bird.\n"
    "2. Wait for the model to analyze the image.\n"
    "3. Review the predicted disease and confidence score."
)

st.sidebar.write("### Example classes")
st.sidebar.write("\n".join([f"- {label}" for label in CLASS_NAMES]))

uploaded_file = st.file_uploader("Choose a poultry image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_column_width=True)

    with st.spinner("Running prediction..."):
        label, score = predict_image(model, image)

    st.success(f"Prediction: {label}")
    st.info(f"Confidence: {score*100:.1f}%")

    st.write("---")
    st.write("### Notes")
    st.write(
        "This app uses a simple CNN and requires a trained model file at `model.pth`. "
        "If you have not trained a model yet, run `python train.py` and then reload this page."
    )
else:
    st.warning("Upload an image to begin disease prediction.")
