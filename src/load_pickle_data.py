import pickle
import numpy as np
import cv2
from pathlib import Path
from tensorflow.keras.utils import to_categorical

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data"

def load_data():

    with open(DATA_PATH / "train.pickle", "rb") as f:
        train = pickle.load(f)

    with open(DATA_PATH / "valid.pickle", "rb") as f:
        valid = pickle.load(f)

    with open(DATA_PATH / "test.pickle", "rb") as f:
        test = pickle.load(f)

    X_train, y_train = train["features"], train["labels"]

    X_valid, y_valid = valid["features"], valid["labels"]

    X_test, y_test = test["features"], test["labels"]

    X_train = np.array([cv2.resize(img, (32, 32)) for img in train["features"]])
    X_valid = np.array([cv2.resize(img, (32, 32)) for img in valid["features"]])
    X_test = np.array([cv2.resize(img, (32, 32)) for img in test["features"]])

    y_train = to_categorical(y_train)
    y_valid = to_categorical(y_valid)
    y_test = to_categorical(y_test)

    return X_train, y_train, X_valid, y_valid, X_test, y_test