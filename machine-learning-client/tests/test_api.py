"""HTTP contract tests that do not load models or connect to MongoDB."""

from unittest.mock import Mock

import cv2
import pytest
from pymongo.errors import PyMongoError

from app import create_app
from recognizer import InferenceError, InvalidImageError


JPEG_BYTES = b"\xff\xd8\xfftest-photo\xff\xd9"


@pytest.fixture(name="recognizer")
def recognizer_fixture():
    """Replace model inference with a predictable test double."""
    return Mock(spec=["predict"])


@pytest.fixture(name="client")
def client_fixture(recognizer, store):
    """Create an isolated HTTP client without opening a server socket."""
    application = create_app(recognizer=recognizer, store=store)
    application.config.update(TESTING=True)
    return application.test_client()


@pytest.fixture(name="store")
def store_fixture():
    """Replace MongoDB operations with predictable outcomes."""
    store = Mock(spec=["ping", "save_prediction"])
    store.save_prediction.return_value = "prediction-001"
    return store


def test_health_reports_ready(client, store):
    """Report both service and database readiness."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok", "database": "ok"}
    store.ping.assert_called_once()
    store.save_prediction.assert_not_called()


def test_health_reports_database_unavailable(client, store):
    """Expose a failed database readiness check as a service error."""
    store.ping.side_effect = PyMongoError("Database unavailable")

    response = client.get("/health")

    assert response.status_code == 503
    assert response.get_json() == {
        "status": "error",
        "error": "database_unavailable",
    }


def test_predict_accepts_raw_jpeg_and_returns_result(client, recognizer, store):
    """Accept the camera's JPEG bytes and return the recognition fields."""
    result = {"label": "happy", "confidence": 0.91, "face_count": 1}
    recognizer.predict.return_value = result

    response = client.post("/predict", data=JPEG_BYTES, content_type="image/jpeg")

    assert response.status_code == 200
    assert response.get_json() == {**result, "prediction_id": "prediction-001"}
    recognizer.predict.assert_called_once_with(JPEG_BYTES)
    store.save_prediction.assert_called_once()


def test_predict_returns_null_label_when_no_face_is_detected(client, recognizer, store):
    """Treat a valid photo without a face as a successful prediction."""
    result = {"label": None, "confidence": 0.0, "face_count": 0}
    recognizer.predict.return_value = result

    response = client.post("/predict", data=JPEG_BYTES, content_type="image/jpeg")

    assert response.status_code == 200
    assert response.get_json() == {**result, "prediction_id": "prediction-001"}
    store.save_prediction.assert_called_once()


@pytest.mark.parametrize("content_type", ["application/json", "image/png", None])
def test_predict_rejects_unsupported_or_missing_content_type(
    client, recognizer, store, content_type
):
    """Require JPEG media type before invoking the recognizer."""
    response = client.post("/predict", data=JPEG_BYTES, content_type=content_type)

    assert response.status_code == 415
    assert response.get_json()["error"] == "unsupported_media_type"
    recognizer.predict.assert_not_called()
    store.save_prediction.assert_not_called()


@pytest.mark.parametrize("body", [b"", b"this is not a JPEG"])
def test_predict_reports_empty_or_invalid_image(client, recognizer, store, body):
    """Expose invalid-image failures as client errors."""
    recognizer.predict.side_effect = InvalidImageError("Unusable JPEG")

    response = client.post("/predict", data=body, content_type="image/jpeg")

    assert response.status_code == 400
    assert response.get_json()["error"] == "invalid_image"
    store.save_prediction.assert_not_called()


def test_predict_rejects_images_larger_than_one_mib(client, recognizer, store):
    """Reject oversized request bodies without running inference."""
    response = client.post(
        "/predict", data=b"x" * (1024 * 1024 + 1), content_type="image/jpeg"
    )

    assert response.status_code == 413
    assert response.get_json()["error"] == "image_too_large"
    recognizer.predict.assert_not_called()
    store.save_prediction.assert_not_called()


def test_predict_accepts_a_request_at_the_size_limit(client, recognizer):
    """Keep the documented one-MiB limit inclusive."""
    result = {"label": None, "confidence": 0.0, "face_count": 0}
    recognizer.predict.return_value = result
    body = JPEG_BYTES + b"x" * (1024 * 1024 - len(JPEG_BYTES))

    response = client.post("/predict", data=body, content_type="image/jpeg")

    assert response.status_code == 200
    assert response.get_json() == {**result, "prediction_id": "prediction-001"}


@pytest.mark.parametrize(
    "failure", [InferenceError("Inference failed"), cv2.error("OpenCV failed")]
)
def test_predict_reports_model_failures(client, recognizer, store, failure):
    """Return a stable server-error response when either model backend fails."""
    recognizer.predict.side_effect = failure

    response = client.post("/predict", data=JPEG_BYTES, content_type="image/jpeg")

    assert response.status_code == 500
    assert response.get_json()["error"] == "recognition_failed"
    store.save_prediction.assert_not_called()


def test_predict_reports_database_write_failure(client, recognizer, store):
    """Do not report a saved prediction when MongoDB rejects the write."""
    recognizer.predict.return_value = {
        "label": "happy",
        "confidence": 0.91,
        "face_count": 1,
    }
    store.save_prediction.side_effect = PyMongoError("Write failed")

    response = client.post("/predict", data=JPEG_BYTES, content_type="image/jpeg")

    assert response.status_code == 503
    assert response.get_json() == {"error": "database_unavailable"}
    store.save_prediction.assert_called_once()
