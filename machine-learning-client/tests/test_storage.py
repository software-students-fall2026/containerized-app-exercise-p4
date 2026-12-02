"""Check the analysis documents written to MongoDB."""

from datetime import datetime, timezone
from unittest.mock import Mock

from bson import ObjectId
import pytest

from storage import save_prediction


@pytest.mark.parametrize(
    ("label", "confidence", "face_count", "status"),
    [("happy", 0.9, 2, "recognized"), (None, 0.0, 0, "no_face")],
)
def test_save_prediction_records_metadata_without_a_photo(
    label, confidence, face_count, status
):
    """Save both analysis outcomes with provenance, UTC time and a string ID."""
    collection = Mock()
    inserted_id = ObjectId("64c000000000000000000001")
    collection.insert_one.return_value.inserted_id = inserted_id
    received_at = datetime(2026, 12, 2, 20, 30, tzinfo=timezone.utc)
    prediction = {"label": label, "confidence": confidence, "face_count": face_count}

    prediction_id = save_prediction(collection, prediction, received_at)

    assert prediction_id == str(inserted_id)
    collection.insert_one.assert_called_once()
    document = collection.insert_one.call_args.args[0]
    assert document == {
        **prediction,
        "captured_at": received_at,
        "source": "camera",
        "status": status,
        "model": "mobilefacenet-2022july",
        "detector": "yunet-2023mar",
    }
    assert document["captured_at"].utcoffset().total_seconds() == 0
