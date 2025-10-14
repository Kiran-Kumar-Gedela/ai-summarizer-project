# Lightweight Deep Learning Project: Human Activity Recognition (HAR)

This project trains a compact 1D CNN to recognize human activities (walking, sitting, etc.) from smartphone sensor data. It uses the UCI HAR Dataset and runs comfortably on CPU-only laptops.

## Features
- 1D CNN for time-series classification (PyTorch)
- Automatic dataset download and preprocessing
- Training script with evaluation metrics
- CLI prediction script
- Simple Streamlit UI for interactive demo

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train
```bash
python src/train.py --epochs 10 --batch-size 128
```

## Predict via CLI
```bash
python src/predict.py --sample-id 0
```

## Run Streamlit UI
```bash
streamlit run app/app.py
```

## Notes
- First run will download the UCI HAR dataset automatically (~85MB).
- Training on CPU for 10 epochs takes ~5-10 minutes on typical laptops.
