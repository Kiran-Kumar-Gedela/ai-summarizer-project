import os
import hashlib
import tarfile
import zipfile
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

DATA_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
DATA_DIR = Path("data/uci_har")
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=f"Downloading {dest.name}") as pbar:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def ensure_dataset() -> Tuple[Path, Path]:
    """Download and extract the UCI HAR dataset if needed.

    Returns
    -------
    (train_dir, test_dir)
        Paths to the train and test directories containing X_*.txt, y_*.txt, subject_*.txt.
    """
    zip_path = RAW_DIR / "uci_har.zip"
    train_dir = PROC_DIR / "UCI HAR Dataset" / "train"
    test_dir = PROC_DIR / "UCI HAR Dataset" / "test"

    if train_dir.exists() and test_dir.exists():
        return train_dir, test_dir

    if not zip_path.exists():
        _download_file(DATA_URL, zip_path)

    # Extract
    with zipfile.ZipFile(zip_path, 'r') as zf:
        PROC_DIR.mkdir(parents=True, exist_ok=True)
        zf.extractall(PROC_DIR)

    return train_dir, test_dir


def load_uci_har() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]:
    """Load UCI HAR dataset into numpy arrays suitable for 1D CNN.

    Returns X_train, y_train, X_test, y_test, class_names
    Shapes: X: (N, T, C) where T=128 timesteps, C=9 channels
    """
    train_dir, test_dir = ensure_dataset()

    # Signals in Inertial Signals folder (body_acc, body_gyro, total_acc) for x,y,z axes
    signals = [
        "body_acc_x_", "body_acc_y_", "body_acc_z_",
        "body_gyro_x_", "body_gyro_y_", "body_gyro_z_",
        "total_acc_x_", "total_acc_y_", "total_acc_z_",
    ]

    def read_group(split_dir: Path):
        arrays = []
        for sig in signals:
            file_path = split_dir / "Inertial Signals" / f"{sig}{split_dir.name}.txt"
            data = np.loadtxt(file_path)
            arrays.append(data)
        # Stack to shape (N, 9, 128) -> then transpose to (N, 128, 9)
        X = np.stack(arrays, axis=1).transpose(0, 2, 1)
        y = np.loadtxt(split_dir / f"y_{split_dir.name}.txt").astype(int) - 1  # labels 0..5
        return X, y

    X_train, y_train = read_group(train_dir)
    X_test, y_test = read_group(test_dir)

    # Normalize per-channel using train stats
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True) + 1e-6
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    class_names = [
        "WALKING",
        "WALKING_UPSTAIRS",
        "WALKING_DOWNSTAIRS",
        "SITTING",
        "STANDING",
        "LAYING",
    ]
    return X_train.astype(np.float32), y_train, X_test.astype(np.float32), y_test, class_names
