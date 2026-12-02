"""Download the two OpenCV Zoo models and check that OpenCV can load them."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import cv2


MODEL_DIR = Path(__file__).resolve().parent / "models"
BASE_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
MODELS = (
    (
        "face_detection_yunet",
        "face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    (
        "facial_expression_recognition",
        "facial_expression_recognition_mobilefacenet_2022july.onnx",
        "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9",
    ),
)


def download_model(folder, filename, expected_hash):
    """Download a model only when a verified local copy is unavailable."""
    destination = MODEL_DIR / filename
    if destination.is_file():
        actual_hash = hashlib.sha256(destination.read_bytes()).hexdigest()
        if actual_hash == expected_hash:
            print(f"Already downloaded: {filename}", flush=True)
            return

    print(f"Downloading: {filename}", flush=True)
    with urlopen(f"{BASE_URL}/{folder}/{filename}", timeout=60) as response:
        content = response.read()

    if hashlib.sha256(content).hexdigest() != expected_hash:
        raise ValueError(f"Downloaded file failed its checksum: {filename}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)
    print(f"Downloaded and verified: {filename}", flush=True)


def check_models():
    """Check model formats without taking a photo or running a prediction."""
    face_path = MODEL_DIR / MODELS[0][1]
    expression_path = MODEL_DIR / MODELS[1][1]
    cv2.FaceDetectorYN.create(str(face_path), "", (320, 320))
    cv2.dnn.readNetFromONNX(str(expression_path))
    print("Both models loaded OK", flush=True)


def main():
    """Prepare the model files for the recognition service."""
    for model in MODELS:
        download_model(*model)
    check_models()


if __name__ == "__main__":
    main()
