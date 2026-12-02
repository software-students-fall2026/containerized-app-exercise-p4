"""Prediction storage tests using a mocked MongoDB client."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, Mock

from bson import ObjectId
import pytest
from pymongo.errors import PyMongoError

from storage import PredictionStore


MONGO_URI = "mongodb://mongodb:27017/project_db"


@pytest.fixture(name="mongo_client")
def mongo_client_fixture(monkeypatch):
    """Intercept MongoClient construction before it can access the network."""
    client = MagicMock()
    client.admin.command.return_value = {"ok": 1}
    monkeypatch.setattr("storage.MongoClient", Mock(return_value=client))
    return client


@pytest.fixture(name="prediction_store")
def prediction_store_fixture(mongo_client):  # pylint: disable=unused-argument
    """Build the store against the mocked database selected by the URI."""
    return PredictionStore(MONGO_URI)


@pytest.mark.parametrize(
    ("prediction", "expected_status"),
    [
        ({"label": "happy", "confidence": 0.91, "face_count": 2}, "recognized"),
        ({"label": None, "confidence": 0.0, "face_count": 0}, "no_face"),
    ],
)
def test_save_prediction_persists_results_and_metadata(
    prediction_store, mongo_client, prediction, expected_status
):
    """Save recognition or no-face results with their provenance and UTC time."""
    collection = mongo_client.get_default_database.return_value.predictions
    inserted_id = ObjectId("64c000000000000000000001")
    collection.insert_one.return_value.inserted_id = inserted_id
    received_at = datetime(2026, 12, 2, 20, 30, tzinfo=timezone.utc)

    prediction_id = prediction_store.save_prediction(prediction, received_at)

    assert prediction_id == str(inserted_id)
    collection.insert_one.assert_called_once()
    document = collection.insert_one.call_args.args[0]
    assert document["label"] == prediction["label"]
    assert document["confidence"] == prediction["confidence"]
    assert document["face_count"] == prediction["face_count"]
    assert document["captured_at"] == received_at
    assert isinstance(document["captured_at"], datetime)
    assert document["captured_at"].utcoffset().total_seconds() == 0
    assert document["source"] == "camera"
    assert document["status"] == expected_status
    assert document["model"] == "mobilefacenet-2022july"
    assert document["detector"] == "yunet-2023mar"


def test_save_prediction_propagates_database_errors(prediction_store, mongo_client):
    """Let the HTTP layer report a failed MongoDB write as unavailable."""
    collection = mongo_client.get_default_database.return_value.predictions
    collection.insert_one.side_effect = PyMongoError("Write failed")
    prediction = {"label": "happy", "confidence": 0.91, "face_count": 1}

    with pytest.raises(PyMongoError, match="Write failed"):
        prediction_store.save_prediction(prediction, datetime.now(timezone.utc))


def test_ping_checks_the_database_server(prediction_store, mongo_client):
    """Perform a real readiness command rather than checking client existence."""
    prediction_store.ping()

    mongo_client.admin.command.assert_called_once_with("ping")


def test_ping_propagates_database_errors(prediction_store, mongo_client):
    """Allow a failed readiness command to reach the health endpoint."""
    mongo_client.admin.command.side_effect = PyMongoError("Database unavailable")

    with pytest.raises(PyMongoError, match="Database unavailable"):
        prediction_store.ping()
