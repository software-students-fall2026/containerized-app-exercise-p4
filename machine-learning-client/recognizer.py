"""Detect faces and classify expressions with the OpenCV Zoo CPU models."""

import argparse
import json
from pathlib import Path
from threading import Lock

import cv2
import numpy as np


MODEL_DIR = Path(__file__).resolve().parent / "models"
LABELS = ("angry", "disgust", "fearful", "happy", "neutral", "sad", "surprise")
MAX_IMAGE_BYTES = 1024 * 1024
ALIGNMENT_POINTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


class InvalidImageError(ValueError):
    """The request does not contain a usable JPEG photo."""


class InferenceError(RuntimeError):
    """A detected face could not be processed by the expression model."""


def decode_jpeg(photo):
    """Decode a JPEG and limit the image size used for inference."""
    if not isinstance(photo, bytes) or not photo:
        raise InvalidImageError("Send the JPEG bytes as the request body")
    if len(photo) > MAX_IMAGE_BYTES:
        raise InvalidImageError("JPEG must be no larger than 1 MiB")
    if not photo.startswith(b"\xff\xd8\xff") or not photo.endswith(b"\xff\xd9"):
        raise InvalidImageError("The image must be a JPEG")

    try:
        image = cv2.imdecode(np.frombuffer(photo, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise InvalidImageError("The JPEG could not be decoded") from exc
    if image is None:
        raise InvalidImageError("The JPEG could not be decoded")

    height, width = image.shape[:2]
    if max(height, width) > 960:
        scale = 960 / max(height, width)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return image


def align_face(image, landmarks):
    """Fit a rotation, uniform scale and translation using five landmarks."""
    points = np.asarray(landmarks, dtype=np.float64)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise InferenceError("Invalid facial landmarks")

    # For each point: X = a*x - b*y + tx; Y = b*x + a*y + ty.
    design = np.zeros((10, 4), dtype=np.float64)
    design[0::2, :2] = np.column_stack((points[:, 0], -points[:, 1]))
    design[1::2, :2] = np.column_stack((points[:, 1], points[:, 0]))
    design[0::2, 2] = 1
    design[1::2, 3] = 1
    parameters, _, rank, _ = np.linalg.lstsq(
        design, ALIGNMENT_POINTS.reshape(-1), rcond=None
    )
    if rank < 4 or not np.isfinite(parameters).all():
        raise InferenceError("Could not align the detected face")

    scale, rotation, shift_x, shift_y = parameters
    transform = np.array(
        [[scale, -rotation, shift_x], [rotation, scale, shift_y]],
        dtype=np.float64,
    )
    return cv2.warpAffine(image, transform, (112, 112))


def classify_scores(output):
    """Map the seven logits to a label and a normalized model score."""
    logits = np.asarray(output, dtype=np.float64).reshape(-1)
    if logits.size != len(LABELS) or not np.isfinite(logits).all():
        raise InferenceError("The model returned invalid expression scores")

    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    index = int(np.argmax(probabilities))
    return LABELS[index], float(probabilities[index])


# One public prediction operation owns the persistent model state.
class ExpressionRecognizer:  # pylint: disable=too-few-public-methods
    """Keep the two pretrained networks loaded between predictions."""

    def __init__(self, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)
        face_path = model_dir / "face_detection_yunet_2023mar.onnx"
        expression_path = (
            model_dir / "facial_expression_recognition_mobilefacenet_2022july.onnx"
        )
        if not face_path.is_file() or not expression_path.is_file():
            raise FileNotFoundError("Run download_models.py before starting the model")

        self.detector = cv2.FaceDetectorYN.create(
            str(face_path),
            "",
            (320, 320),
            0.9,
            0.3,
            5000,
            cv2.dnn.DNN_BACKEND_OPENCV,
            cv2.dnn.DNN_TARGET_CPU,
        )
        self.classifier = cv2.dnn.readNetFromONNX(str(expression_path))
        self.classifier.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.classifier.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.lock = Lock()

    def predict(self, photo):
        """Classify the largest face, or return a null label when none is found."""
        image = decode_jpeg(photo)
        height, width = image.shape[:2]
        no_face = {"label": None, "confidence": 0.0, "face_count": 0}
        if min(height, width) < 32:
            return no_face

        # OpenCV's detector and network input state are shared across requests.
        with self.lock:
            self.detector.setInputSize((width, height))
            _, faces = self.detector.detect(image)
            if faces is None or len(faces) == 0:
                return no_face

            face = max(faces, key=lambda candidate: candidate[2] * candidate[3])
            landmarks = face[4:14].reshape(5, 2)
            aligned = align_face(image, landmarks)
            rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
            normalized = (rgb / 255.0 - 0.5) / 0.5
            blob = cv2.dnn.blobFromImage(normalized)
            self.classifier.setInput(blob, "data")
            label, confidence = classify_scores(self.classifier.forward("label"))

        return {
            "label": label,
            "confidence": confidence,
            "face_count": len(faces),
        }


def main():
    """Run a local photo through the same recognizer used by the service."""
    parser = argparse.ArgumentParser(description="Recognize a facial expression")
    parser.add_argument("photo", type=Path, help="Path to a JPEG photo")
    args = parser.parse_args()
    result = ExpressionRecognizer().predict(args.photo.read_bytes())
    print(json.dumps(result))


if __name__ == "__main__":
    main()
