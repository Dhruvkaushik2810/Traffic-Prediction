import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

# -------------------------
# Page Config
# -------------------------
st.set_page_config(
    page_title="Traffic Flow Prediction",
    page_icon="🚦",
    layout="wide"
)

# -------------------------
# Load Models
# -------------------------
lstm_model = load_model("notebooks/lstm_traffic_model.keras")
gru_model = load_model("notebooks/gru_traffic_model.keras")

scaler = joblib.load("notebooks/scaler.pkl")

# -------------------------
# Sidebar
# -------------------------
st.sidebar.title("Traffic Prediction")

model_name = st.sidebar.selectbox(
    "Choose Model",
    ["GRU", "LSTM"]
)

window_size = st.sidebar.slider(
    "Window Size",
    6,
    24,
    12
)

# -------------------------
# Main Title
# -------------------------
st.title("🚦 Traffic Flow Prediction")

st.write(
    """
Upload the **PEMS04.npz** dataset.

The application automatically:

- Loads the traffic flow
- Normalizes data
- Uses last 12 timestamps
- Predicts next traffic flow
"""
)

# -------------------------
# Upload Dataset
# -------------------------
uploaded_file = st.file_uploader(
    "Upload PEMS04.npz",
    type=["npz"]
)

# -------------------------
# Prediction
# -------------------------
if uploaded_file is not None:

    data = np.load(uploaded_file)

    traffic = data["data"][:, :, 0]

    traffic = scaler.transform(traffic)

    sample = traffic[-window_size:]

    sample = sample.reshape(1, window_size, 307)

    if model_name == "GRU":
        prediction = gru_model.predict(sample)
    else:
        prediction = lstm_model.predict(sample)

    prediction = scaler.inverse_transform(prediction)

    st.success("Prediction Completed Successfully")

    prediction = prediction.flatten()

    st.subheader("Predicted Traffic Flow")

    st.dataframe(
        {
            "Sensor": np.arange(1,308),
            "Predicted Flow": prediction
        },
        use_container_width=True
    )

    # -------------------------
    # Graph
    # -------------------------

    st.subheader("Sensor 1 Prediction")

    fig, ax = plt.subplots(figsize=(12,4))

    actual = scaler.inverse_transform(traffic)[-100:,0]

    ax.plot(actual,label="Historical")

    ax.scatter(
        len(actual),
        prediction[0],
        color="red",
        label="Predicted"
    )

    ax.legend()

    st.pyplot(fig)

    # -------------------------
    # Download
    # -------------------------

    csv = "Sensor,Prediction\n"

    for i,v in enumerate(prediction):
        csv += f"{i+1},{v}\n"

    st.download_button(
        "Download Prediction CSV",
        csv,
        file_name="prediction.csv"
    )