"""Check the JPEG API with simulated models and MongoDB."""

import importlib
from unittest.mock import Mock

import cv2
import pytest
from pymongo.errors import PyMongoError

import recognizer


JPEG = b"\xff\xd8\xfftest-photo\xff\xd9"


@pytest.fixture(name="api")
def api_fixture(monkeypatch):
    """Replace external resources before importing the global Flask app."""
    monkeypatch.setattr(recognizer, "load_models", Mock(return_value=(Mock(), Mock())))
    monkeypatch.setattr("pymongo.MongoClient", Mock(return_value=Mock()))
    service = importlib.reload(importlib.import_module("app"))
    monkeypatch.setattr(service, "recognize", Mock())
    service.client.admin.command.return_value = {"ok": 1}
    service.database.predictions.insert_one.return_value.inserted_id = "prediction-001"
    service.app.config.update(TESTING=True)
    return service


def test_health_checks_mongodb(api):
    """Health succeeds only after a database ping."""
    response = api.app.test_client().get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok", "database": "ok"}
    api.client.admin.command.assert_called_once_with("ping")


def test_health_reports_database_failure(api):
    """A failed readiness check returns a service error."""
    api.client.admin.command.side_effect = PyMongoError("Database unavailable")
    response = api.app.test_client().get("/health")
    assert response.status_code == 503
    assert response.get_json() == {
        "status": "error",
        "error": "database_unavailable",
    }


@pytest.mark.parametrize(
    "result",
    [
        {"label": "happy", "confidence": 0.9, "face_count": 1},
        {"label": None, "confidence": 0.0, "face_count": 0},
    ],
)
def test_predict_saves_recognized_and_no_face_results(api, result):
    """Accept raw JPEGs and save both successful analysis outcomes."""
    api.recognize.return_value = result
    response = api.app.test_client().post(
        "/predict", data=JPEG, content_type="image/jpeg"
    )
    assert response.status_code == 200
    assert response.get_json() == {**result, "prediction_id": "prediction-001"}
    assert api.recognize.call_args.args[0] == JPEG
    api.database.predictions.insert_one.assert_called_once()


@pytest.mark.parametrize("content_type", ["image/png", None])
def test_predict_requires_jpeg_content_type(api, content_type):
    """Reject unsupported media before inference or storage."""
    response = api.app.test_client().post(
        "/predict", data=JPEG, content_type=content_type
    )
    assert response.status_code == 415
    assert response.get_json() == {"error": "unsupported_media_type"}
    api.recognize.assert_not_called()
    api.database.predictions.insert_one.assert_not_called()


@pytest.mark.parametrize(
    ("failure", "status", "error"),
    [
        (ValueError("Invalid JPEG"), 400, "invalid_image"),
        (RuntimeError("Inference failed"), 500, "recognition_failed"),
        (cv2.error("OpenCV failed"), 500, "recognition_failed"),
    ],
)
def test_predict_reports_input_and_model_errors(api, failure, status, error):
    """Keep malformed images separate from failures of the models."""
    api.recognize.side_effect = failure
    response = api.app.test_client().post(
        "/predict", data=JPEG, content_type="image/jpeg"
    )
    assert response.status_code == status
    assert response.get_json() == {"error": error}
    api.database.predictions.insert_one.assert_not_called()


def test_predict_enforces_the_one_mib_limit(api):
    """Reject oversized photos before inference or storage."""
    response = api.app.test_client().post(
        "/predict", data=b"x" * (1024 * 1024 + 1), content_type="image/jpeg"
    )
    assert response.status_code == 413
    assert response.get_json() == {"error": "image_too_large"}
    api.recognize.assert_not_called()
    api.database.predictions.insert_one.assert_not_called()


def test_predict_reports_database_write_failure(api):
    """Do not return a saved prediction ID when MongoDB rejects the write."""
    api.recognize.return_value = {"label": "happy", "confidence": 0.9, "face_count": 1}
    api.database.predictions.insert_one.side_effect = PyMongoError("Write failed")
    response = api.app.test_client().post(
        "/predict", data=JPEG, content_type="image/jpeg"
    )
    assert response.status_code == 503
    assert response.get_json() == {"error": "database_unavailable"}
