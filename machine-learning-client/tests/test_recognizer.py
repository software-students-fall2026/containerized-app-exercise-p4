"""Test JPEG input, face selection and model preprocessing."""

import os
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from recognizer import (
    FACE_POINTS,
    LABELS,
    MODEL_DIR,
    decode_jpeg,
    load_models,
    recognize,
)


def jpeg(height=112, width=112):
    """Make a small JPEG with a known color."""
    image = np.full((height, width, 3), (10, 20, 30), dtype=np.uint8)
    return cv2.imencode(".jpg", image)[1].tobytes()


@pytest.fixture(name="models")
def models_fixture():
    """Provide a detected face and predictable expression scores."""
    detector = Mock()
    face = np.array([0, 0, 100, 100, *FACE_POINTS.flatten(), 0.99], dtype=np.float32)
    detector.detect.return_value = (None, np.array([face]))
    classifier = Mock()
    classifier.forward.return_value = np.array(
        [[0, 0, 0, 5, 0, 0, 0]], dtype=np.float32
    )
    return detector, classifier


@pytest.mark.parametrize("photo", [b"", b"not a photo", b"\xff\xd8\xffbad\xff\xd9"])
def test_invalid_jpeg(photo):
    """Reject missing or unreadable JPEG data."""
    with pytest.raises(ValueError):
        decode_jpeg(photo)


def test_large_body():
    """Enforce the same size limit as the HTTP service."""
    with pytest.raises(ValueError):
        decode_jpeg(b"x" * (1024 * 1024 + 1))


def test_decode_error(monkeypatch):
    """Report decoder failures as invalid photos."""
    monkeypatch.setattr(cv2, "imdecode", Mock(side_effect=cv2.error("Bad JPEG")))
    with pytest.raises(ValueError):
        decode_jpeg(jpeg())


@pytest.mark.parametrize("shape", [(1200, 600), (600, 1200)])
def test_resize_photo(shape):
    """Reduce large photos without changing their aspect ratio."""
    image = decode_jpeg(jpeg(*shape))
    assert max(image.shape[:2]) == 960
    assert min(image.shape[:2]) == 480


def test_load_models(monkeypatch, models):
    """Load both model objects without requiring weights in unit tests."""
    detector, classifier = models
    monkeypatch.setattr(cv2.FaceDetectorYN, "create", Mock(return_value=detector))
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", Mock(return_value=classifier))
    assert load_models() == models


@pytest.mark.parametrize("faces", [None, np.empty((0, 15))])
def test_no_face(models, faces):
    """Return the agreed null response when there are no detections."""
    detector, classifier = models
    detector.detect.return_value = (None, faces)
    result = recognize(jpeg(), detector, classifier)
    assert result == {"label": None, "confidence": 0.0, "face_count": 0}
    classifier.forward.assert_not_called()


def test_tiny_photo(models):
    """Skip detection for a photo too small to contain a usable face."""
    detector, classifier = models
    assert recognize(jpeg(16, 16), detector, classifier)["label"] is None
    detector.detect.assert_not_called()


@pytest.mark.parametrize("index,label", list(enumerate(LABELS)))
def test_expression_labels(models, index, label):
    """Keep all seven labels in the model's order, including surprise."""
    detector, classifier = models
    scores = np.zeros((1, 7), dtype=np.float32)
    scores[0, index] = 5
    classifier.forward.return_value = scores
    result = recognize(jpeg(), detector, classifier)
    assert result["label"] == label
    assert 0.9 < result["confidence"] <= 1
    assert result["face_count"] == 1


def test_model_input(models):
    """Send aligned RGB float32 data in NCHW layout and range [-1, 1]."""
    detector, classifier = models
    photo = jpeg()
    recognize(photo, detector, classifier)
    blob, input_name = classifier.setInput.call_args.args
    assert input_name == "data"
    assert blob.shape == (1, 3, 112, 112)
    assert blob.dtype == np.float32
    expected = decode_jpeg(photo)[56, 56, ::-1].astype(np.float32) / 127.5 - 1
    np.testing.assert_allclose(blob[0, :, 56, 56], expected, atol=0.001)
    classifier.forward.assert_called_once_with("label")


def test_largest_face(models, monkeypatch):
    """Use the largest face's landmarks when two people are detected."""
    detector, classifier = models
    large = detector.detect.return_value[1][0].copy()
    small = large.copy()
    small[2:4] = 20
    small[4:14] += 5
    detector.detect.return_value = (None, np.array([small, large]))
    align = Mock(wraps=cv2.estimateAffinePartial2D)
    monkeypatch.setattr(cv2, "estimateAffinePartial2D", align)
    assert recognize(jpeg(), detector, classifier)["face_count"] == 2
    np.testing.assert_array_equal(align.call_args.args[0], large[4:14].reshape(5, 2))


def test_alignment_failure(models, monkeypatch):
    """Report a face that cannot be aligned as a recognition failure."""
    detector, classifier = models
    monkeypatch.setattr(cv2, "estimateAffinePartial2D", Mock(return_value=(None, None)))
    with pytest.raises(RuntimeError):
        recognize(jpeg(), detector, classifier)


@pytest.mark.parametrize("scores", [np.zeros((1, 3)), np.full((1, 7), np.nan)])
def test_invalid_model_output(models, scores):
    """Avoid returning missing labels or nonfinite confidence values."""
    detector, classifier = models
    classifier.forward.return_value = scores
    with pytest.raises(RuntimeError):
        recognize(jpeg(), detector, classifier)


@pytest.mark.skipif(
    os.getenv("RUN_MODEL_INTEGRATION") != "1", reason="Optional model test"
)
def test_real_models_no_face():
    """Run the real models on Shiqi's no-face image when enabled."""
    if not list(MODEL_DIR.glob("*.onnx")):
        pytest.skip("Run download_models.py first")
    photo = (Path(__file__).parent / "fixtures" / "no-face.jpg").read_bytes()
    detector, classifier = load_models()
    assert recognize(photo, detector, classifier) == {
        "label": None,
        "confidence": 0.0,
        "face_count": 0,
    }
