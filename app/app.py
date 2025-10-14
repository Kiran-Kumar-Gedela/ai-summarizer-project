import streamlit as st
import numpy as np
import torch

from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

from utils import load_uci_har
from model import HAR1DCNN

st.set_page_config(page_title="HAR 1D-CNN Demo", page_icon="📱")

@st.cache_resource
def get_data_and_model():
    X_train, y_train, X_test, y_test, class_names = load_uci_har()
    model_path = Path("models/har_cnn.pt")
    model = HAR1DCNN(num_channels=X_train.shape[-1], num_classes=len(class_names))
    if model_path.exists():
        ckpt = torch.load(model_path, map_location="cpu")
        model.load_state_dict(ckpt['model_state'])
    model.eval()
    return (X_train, y_train, X_test, y_test, class_names, model)

X_train, y_train, X_test, y_test, class_names, model = get_data_and_model()

st.title("Human Activity Recognition (UCI HAR)")

idx = st.slider("Test sample index", 0, len(X_test)-1, 0)

x = torch.from_numpy(X_test[idx:idx+1])
with torch.no_grad():
    logits = model(x)
    pred = int(torch.argmax(logits, dim=1).item())

st.write(f"Predicted: **{class_names[pred]}** | True: **{class_names[int(y_test[idx])]}**")

st.subheader("Sensor window (128 timesteps across 9 channels)")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(3, 3, figsize=(10, 6), sharex=True)
channels = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
for i, ax in enumerate(axes.flat):
    ax.plot(X_test[idx, :, i])
    ax.set_title(channels[i])
plt.tight_layout()
st.pyplot(fig)

st.info("Tip: Train a better model with `python src/train.py` before running the app.")
