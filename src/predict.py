import argparse
from pathlib import Path

import numpy as np
import torch

from utils import load_uci_har
from model import HAR1DCNN


def load_model(model_path: Path, num_channels: int, num_classes: int) -> HAR1DCNN:
    model = HAR1DCNN(num_channels=num_channels, num_classes=num_classes)
    if model_path.exists():
        ckpt = torch.load(model_path, map_location="cpu")
        model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/har_cnn.pt")
    parser.add_argument("--sample-id", type=int, default=0, help="Index of test sample to classify")
    args = parser.parse_args()

    X_train, y_train, X_test, y_test, class_names = load_uci_har()

    model = load_model(Path(args.model), num_channels=X_test.shape[-1], num_classes=len(class_names))

    idx = int(args.sample_id) % len(X_test)
    x = torch.from_numpy(X_test[idx:idx+1])

    with torch.no_grad():
        logits = model(x)
        pred = int(torch.argmax(logits, dim=1).item())

    print(f"Predicted: {class_names[pred]}  |  True: {class_names[int(y_test[idx])]}")


if __name__ == "__main__":
    main()
