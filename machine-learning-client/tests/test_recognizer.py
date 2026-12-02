"""Image, geometry and inference tests that normally use no model weights."""

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import recognizer
from recognizer import (
    ALIGNMENT_POINTS,
    MAX_IMAGE_BYTES,
    MODEL_DIR,
    ExpressionRecognizer,
    InferenceError,
    InvalidImageError,
    align_face,
    classify_scores,
    decode_jpeg,
)


FACE_MODEL = "face_detection_yunet_2023mar.onnx"
EXPRESSION_MODEL = "facial_expression_recognition_mobilefacenet_2022july.onnx"


def jpeg_bytes(image):
    """Encode a real test image instead of inventing JPEG marker bytes."""
    encoded, buffer = cv2.imencode(".jpg", image)
    assert encoded, "OpenCV could not encode the test image"
    return buffer.tobytes()


def face_row(width, height, landmarks):
    """Represent one YuNet detection with five landmarks and a score."""
    return np.concatenate(([0, 0, width, height], landmarks.reshape(-1), [0.99]))


@pytest.fixture(name="model_bundle")
def model_bundle_fixture(tmp_path, monkeypatch):
    """Load a recognizer using stub networks and temporary model paths."""
    for filename in (FACE_MODEL, EXPRESSION_MODEL):
        (tmp_path / filename).touch()

    detector = Mock(spec=["setInputSize", "detect"])
    detector.detect.return_value = (None, None)
    classifier = Mock(
        spec=["setPreferableBackend", "setPreferableTarget", "setInput", "forward"]
    )
    classifier.forward.return_value = np.array([[0, 0, 0, 4, 0, 0, 0]])
    detector_factory = Mock(return_value=detector)
    network_loader = Mock(return_value=classifier)
    monkeypatch.setattr(cv2, "FaceDetectorYN", SimpleNamespace(create=detector_factory))
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", network_loader)

    return SimpleNamespace(
        recognizer=ExpressionRecognizer(tmp_path),
        detector=detector,
        classifier=classifier,
        detector_factory=detector_factory,
        network_loader=network_loader,
        model_dir=tmp_path,
    )


def test_decode_round_trips_a_real_jpeg():
    """Preserve image size, BGR channels and approximate JPEG pixel values."""
    image = np.full((48, 80, 3), (16, 80, 200), dtype=np.uint8)

    decoded = decode_jpeg(jpeg_bytes(image))

    assert decoded.shape == image.shape
    assert decoded.dtype == np.uint8
    np.testing.assert_allclose(decoded, image, atol=4)


@pytest.mark.parametrize(
    ("height", "width", "expected_shape"),
    [(1200, 600, (960, 480, 3)), (600, 1200, (480, 960, 3))],
)
def test_decode_limits_the_long_edge_and_preserves_aspect_ratio(
    height, width, expected_shape
):
    """Keep landscape and portrait images within the inference size limit."""
    image = np.full((height, width, 3), 80, dtype=np.uint8)

    assert decode_jpeg(jpeg_bytes(image)).shape == expected_shape


@pytest.mark.parametrize("photo", [b"", None, "JPEG text", bytearray(b"JPEG")])
def test_decode_rejects_empty_or_nonbytes_input(photo):
    """Require a nonempty byte string at the recognizer boundary."""
    with pytest.raises(InvalidImageError):
        decode_jpeg(photo)


def test_decode_rejects_a_body_larger_than_one_mib():
    """Reject excessive compressed input before decoding its contents."""
    photo = b"\xff\xd8\xff" + b"x" * (MAX_IMAGE_BYTES - 4) + b"\xff\xd9"

    with pytest.raises(InvalidImageError):
        decode_jpeg(photo)


@pytest.mark.parametrize(
    "photo", [b"not a JPEG", b"\xff\xd8\xffmissing end", b"missing start\xff\xd9"]
)
def test_decode_rejects_nonjpeg_or_truncated_content(photo):
    """Require JPEG start and end markers rather than trusting a media type."""
    with pytest.raises(InvalidImageError):
        decode_jpeg(photo)


def test_decode_rejects_a_jpeg_that_opencv_cannot_decode(monkeypatch):
    """Translate the decoder's empty result into the image error contract."""
    photo = jpeg_bytes(np.zeros((40, 40, 3), dtype=np.uint8))
    monkeypatch.setattr(cv2, "imdecode", Mock(return_value=None))

    with pytest.raises(InvalidImageError):
        decode_jpeg(photo)


def test_decode_translates_an_opencv_decoder_exception(monkeypatch):
    """Report bad image decoding as invalid input rather than model failure."""
    photo = jpeg_bytes(np.zeros((40, 40, 3), dtype=np.uint8))
    monkeypatch.setattr(cv2, "imdecode", Mock(side_effect=cv2.error("Bad JPEG")))

    with pytest.raises(InvalidImageError):
        decode_jpeg(photo)


def test_alignment_preserves_an_already_aligned_image():
    """Canonical landmarks should produce the identity image transform."""
    image = np.zeros((112, 112, 3), dtype=np.uint8)
    image[20:40, 30:50] = (20, 100, 200)

    aligned = align_face(image, ALIGNMENT_POINTS)

    np.testing.assert_array_equal(aligned, image)


@pytest.mark.parametrize(
    ("angle", "scale", "offset"),
    [(math.pi / 6, 1.7, (20, -11)), (-math.pi / 4, 0.6, (-8, 16))],
)
def test_alignment_recovers_rotation_scale_and_translation(
    monkeypatch, angle, scale, offset
):
    """Recover the inverse of a known similarity transform of the landmarks."""
    linear = scale * np.array(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    )
    source_points = ALIGNMENT_POINTS @ linear.T + offset
    inverse = np.linalg.inv(linear)
    expected = np.column_stack((inverse, -inverse @ np.asarray(offset)))
    image = np.zeros((240, 240, 3), dtype=np.uint8)
    output = np.zeros((112, 112, 3), dtype=np.uint8)
    warp = Mock(return_value=output)
    monkeypatch.setattr(cv2, "warpAffine", warp)

    aligned = align_face(image, source_points)

    assert aligned is output
    np.testing.assert_allclose(warp.call_args.args[1], expected, atol=1e-9)
    assert warp.call_args.args[2] == (112, 112)


@pytest.mark.parametrize(
    "landmarks",
    [
        np.zeros((4, 2)),
        np.zeros((5, 3)),
        np.full((5, 2), np.nan),
        np.full((5, 2), np.inf),
    ],
    ids=["four-points", "wrong-dimensions", "nan", "infinity"],
)
def test_alignment_rejects_invalid_landmarks(landmarks):
    """Reject malformed or nonfinite geometry before warping an image."""
    with pytest.raises(InferenceError):
        align_face(np.zeros((112, 112, 3), dtype=np.uint8), landmarks)


def test_alignment_rejects_coincident_landmarks():
    """Five identical points cannot determine a usable face transform."""
    with pytest.raises(InferenceError):
        align_face(np.zeros((112, 112, 3), dtype=np.uint8), np.ones((5, 2)))


@pytest.mark.parametrize(
    ("index", "expected_label"),
    [
        (0, "angry"),
        (1, "disgust"),
        (2, "fearful"),
        (3, "happy"),
        (4, "neutral"),
        (5, "sad"),
        (6, "surprise"),
    ],
)
def test_expression_class_order_and_normalized_score(index, expected_label):
    """Map each of the seven exported class positions to the agreed label."""
    logits = np.zeros((1, 7))
    logits[0, index] = 2

    label, confidence = classify_scores(logits)

    assert label == expected_label
    assert confidence == pytest.approx(math.exp(2) / (math.exp(2) + 6))
    assert isinstance(confidence, float)


def test_softmax_is_stable_for_large_logits():
    """A large common offset must not overflow or alter the normalized score."""
    label, confidence = classify_scores(np.arange(7, dtype=float) + 10000)
    expected = 1 / sum(math.exp(-difference) for difference in range(7))

    assert label == "surprise"
    assert math.isfinite(confidence)
    assert confidence == pytest.approx(expected)


@pytest.mark.parametrize(
    "scores",
    [[], [0] * 6, [0] * 8, [np.nan] * 7, [np.inf] * 7, [-np.inf] * 7],
    ids=["empty", "six-classes", "eight-classes", "nan", "infinity", "negative-inf"],
)
def test_classification_rejects_invalid_model_outputs(scores):
    """Require exactly seven finite scores from the expression model."""
    with pytest.raises(InferenceError):
        classify_scores(scores)


@pytest.mark.parametrize("existing_files", [(), (FACE_MODEL,), (EXPRESSION_MODEL,)])
def test_missing_models_fail_with_a_setup_error(tmp_path, existing_files):
    """Require both local weights and explain missing model setup."""
    for filename in existing_files:
        (tmp_path / filename).touch()

    with pytest.raises(FileNotFoundError, match="download_models.py"):
        ExpressionRecognizer(tmp_path)


def test_initialization_loads_both_models_on_cpu(model_bundle):
    """Use the local YuNet and MobileFaceNet files with the CPU backend."""
    bundle = model_bundle
    detector_args = bundle.detector_factory.call_args.args
    assert detector_args[0] == str(bundle.model_dir / FACE_MODEL)
    assert detector_args[-2:] == (
        cv2.dnn.DNN_BACKEND_OPENCV,
        cv2.dnn.DNN_TARGET_CPU,
    )
    bundle.network_loader.assert_called_once_with(
        str(bundle.model_dir / EXPRESSION_MODEL)
    )
    bundle.classifier.setPreferableBackend.assert_called_once_with(
        cv2.dnn.DNN_BACKEND_OPENCV
    )
    bundle.classifier.setPreferableTarget.assert_called_once_with(
        cv2.dnn.DNN_TARGET_CPU
    )


@pytest.mark.parametrize(
    "faces", [None, np.empty((0, 15), dtype=np.float32)], ids=["none", "empty-array"]
)
def test_prediction_returns_null_when_no_faces_are_detected(model_bundle, faces):
    """Handle both OpenCV representations of an empty detection result."""
    bundle = model_bundle
    bundle.detector.detect.return_value = (None, faces)
    photo = jpeg_bytes(np.zeros((64, 96, 3), dtype=np.uint8))

    result = bundle.recognizer.predict(photo)

    assert result == {"label": None, "confidence": 0.0, "face_count": 0}
    bundle.classifier.forward.assert_not_called()
    bundle.detector.setInputSize.assert_called_once_with((96, 64))


@pytest.mark.parametrize(("height", "width"), [(20, 80), (80, 20)])
def test_tiny_images_return_no_face_without_running_models(model_bundle, height, width):
    """Avoid sending images with an unusably small dimension to the networks."""
    image = np.zeros((height, width, 3), dtype=np.uint8)

    result = model_bundle.recognizer.predict(jpeg_bytes(image))

    assert result == {"label": None, "confidence": 0.0, "face_count": 0}
    model_bundle.detector.detect.assert_not_called()
    model_bundle.classifier.forward.assert_not_called()


def test_prediction_uses_the_largest_face_and_reports_all_faces(
    model_bundle, monkeypatch
):
    """Select the largest area even when that detection is not first."""
    bundle = model_bundle
    largest_landmarks = ALIGNMENT_POINTS + (10, 20)
    detections = np.stack(
        [
            face_row(20, 30, ALIGNMENT_POINTS),
            face_row(80, 60, largest_landmarks),
            face_row(30, 40, ALIGNMENT_POINTS + 5),
        ]
    )
    bundle.detector.detect.return_value = (None, detections)
    alignment = Mock(return_value=np.zeros((112, 112, 3), dtype=np.uint8))
    monkeypatch.setattr(recognizer, "align_face", alignment)

    result = bundle.recognizer.predict(
        jpeg_bytes(np.zeros((160, 200, 3), dtype=np.uint8))
    )

    alignment.assert_called_once()
    np.testing.assert_allclose(alignment.call_args.args[1], largest_landmarks)
    assert result["label"] == "happy"
    assert 0 < result["confidence"] <= 1
    assert result["face_count"] == 3
    assert isinstance(result["confidence"], float)
    assert isinstance(result["face_count"], int)
    assert json.loads(json.dumps(result)) == result


def test_prediction_prepares_rgb_float_nchw_input(model_bundle, monkeypatch):
    """Send RGB channels scaled to [-1, 1] in the model's NCHW layout."""
    bundle = model_bundle
    bundle.detector.detect.return_value = (
        None,
        np.stack([face_row(80, 80, ALIGNMENT_POINTS)]),
    )
    aligned = np.full((112, 112, 3), (0, 127, 255), dtype=np.uint8)
    monkeypatch.setattr(recognizer, "align_face", Mock(return_value=aligned))

    bundle.recognizer.predict(jpeg_bytes(np.zeros((160, 160, 3), dtype=np.uint8)))

    blob, input_name = bundle.classifier.setInput.call_args.args
    assert input_name == "data"
    assert blob.shape == (1, 3, 112, 112)
    assert blob.dtype == np.float32
    np.testing.assert_allclose(blob[0, 0], 1, atol=1e-6)
    np.testing.assert_allclose(blob[0, 1], -1 / 255, atol=1e-6)
    np.testing.assert_allclose(blob[0, 2], -1, atol=1e-6)
    bundle.classifier.forward.assert_called_once_with("label")


def test_prediction_preserves_backend_errors_for_the_http_layer(model_bundle):
    """Let a detector failure reach the API's recognition-failed handler."""
    model_bundle.detector.detect.side_effect = cv2.error("Detector failed")

    with pytest.raises(cv2.error):
        model_bundle.recognizer.predict(
            jpeg_bytes(np.zeros((64, 64, 3), dtype=np.uint8))
        )


@pytest.mark.skipif(
    os.environ.get("RUN_MODEL_INTEGRATION") != "1",
    reason="Set RUN_MODEL_INTEGRATION=1 to test locally available real weights",
)
def test_real_models_recognize_the_supplied_no_face_fixture():
    """Optionally reproduce the team's real no-face smoke test without downloads."""
    photo = Path(__file__).parent / "fixtures" / "no-face.jpg"
    if not all(
        (MODEL_DIR / filename).is_file() for filename in (FACE_MODEL, EXPRESSION_MODEL)
    ):
        pytest.skip("The real model weights are not available locally")
    if not photo.is_file():
        pytest.skip("The team's no-face fixture is not available locally")

    result = ExpressionRecognizer().predict(photo.read_bytes())

    assert result == {"label": None, "confidence": 0.0, "face_count": 0}
