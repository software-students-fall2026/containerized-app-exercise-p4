"""Save expression analysis records in MongoDB."""


def save_prediction(collection, prediction, received_at):
    """Store the result and return its MongoDB ID."""
    record = {
        "label": prediction["label"],
        "confidence": prediction["confidence"],
        "face_count": prediction["face_count"],
        "captured_at": received_at,
        "source": "camera",
        "status": "no_face" if prediction["label"] is None else "recognized",
        "model": "mobilefacenet-2022july",
        "detector": "yunet-2023mar",
    }
    result = collection.insert_one(record)
    return str(result.inserted_id)
