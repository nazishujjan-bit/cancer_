import streamlit as st
import numpy as np
import joblib
from sklearn.datasets import load_breast_cancer

st.set_page_config(page_title="Breast Cancer Predictor", page_icon="🩺")

st.title("🩺 Breast Cancer Prediction App")
st.write("Enter tumor measurements to predict cancer type")

# Load dataset (for feature names)
data = load_breast_cancer()
feature_names = data.feature_names
target_names = ["Malignant", "Benign"]

# Load model
@st.cache_resource
def load_model():
    return joblib.load("cancer_model.pkl")

model = load_model()

st.sidebar.header("🔢 Input Features")

# Take first 10 features for simplicity
inputs = []
for i in range(10):
    value = st.sidebar.slider(
        feature_names[i], 
        float(data.data[:, i].min()),
        float(data.data[:, i].max()),
        float(data.data[:, i].mean())
    )
    inputs.append(value)

input_array = np.array([inputs])

if st.button("🔍 Predict"):
    prediction = model.predict(input_array)
    probability = model.predict_proba(input_array)

    st.success(f"Prediction: **{target_names[prediction[0]]}**")
    st.write("### Prediction Probability")
    st.write(f"Malignant: {probability[0][0]:.2f}")
    st.write(f"Benign: {probability[0][1]:.2f}")
