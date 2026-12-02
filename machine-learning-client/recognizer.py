"""Detect a face and recognize its expression with OpenCV."""

from pathlib import Path

import cv2
import numpy as np


MODEL_DIR = Path(__file__).resolve().parent / "models"
LABELS = ("angry", "disgust", "fearful", "happy", "neutral", "sad", "surprise")
MAX_IMAGE_BYTES = 1024 * 1024
FACE_POINTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def load_models():
    """Load the face detector and expression model once when the app starts."""
    detector = cv2.FaceDetectorYN.create(
        str(MODEL_DIR / "face_detection_yunet_2023mar.onnx"), "", (320, 320)
    )
    classifier = cv2.dnn.readNetFromONNX(
        str(MODEL_DIR / "facial_expression_recognition_mobilefacenet_2022july.onnx")
    )
    return detector, classifier


def decode_jpeg(photo):
    """Read the JPEG and reduce large photos before face detection."""
    if not photo or len(photo) > MAX_IMAGE_BYTES:
        raise ValueError("Send a JPEG no larger than 1 MiB")
    if not photo.startswith(b"\xff\xd8\xff") or not photo.endswith(b"\xff\xd9"):
        raise ValueError("The image must be a JPEG")
    try:
        image = cv2.imdecode(np.frombuffer(photo, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise ValueError("The JPEG could not be read") from error
    if image is None:
        raise ValueError("The JPEG could not be read")

    height, width = image.shape[:2]
    if max(height, width) > 960:
        scale = 960 / max(height, width)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, size)
    return image


def recognize(photo, detector, classifier):
    """Recognize the largest face, or return a null label if there is no face."""
    image = decode_jpeg(photo)
    height, width = image.shape[:2]
    no_face = {"label": None, "confidence": 0.0, "face_count": 0}
    if min(height, width) < 32:
        return no_face

    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    if faces is None or len(faces) == 0:
        return no_face
    face = max(faces, key=lambda item: item[2] * item[3])

    # Align the eyes, nose and mouth to the model's 112 x 112 input.
    transform, _ = cv2.estimateAffinePartial2D(
        face[4:14].reshape(5, 2), FACE_POINTS, method=cv2.LMEDS
    )
    if transform is None:
        raise RuntimeError("Could not align the face")
    image = cv2.warpAffine(image, transform, (112, 112))
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    normalized = rgb / 127.5 - 1
    classifier.setInput(cv2.dnn.blobFromImage(normalized), "data")

    scores = classifier.forward("label").reshape(-1)
    if scores.size != len(LABELS) or not np.isfinite(scores).all():
        raise RuntimeError("Invalid expression scores")
    # Convert the model's scores to values between 0 and 1.
    probabilities = np.exp(scores - scores.max())
    probabilities /= probabilities.sum()
    index = int(np.argmax(probabilities))
    return {
        "label": LABELS[index],
        "confidence": float(probabilities[index]),
        "face_count": len(faces),
    }
