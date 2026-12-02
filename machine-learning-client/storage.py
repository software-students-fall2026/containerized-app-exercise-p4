"""Save the machine learning client's analysis metadata in MongoDB."""

from pymongo import MongoClient


class PredictionStore:
    """Reuse one MongoDB client for analysis records and readiness checks."""

    def __init__(self, uri):
        self.client = MongoClient(
            uri,
            serverSelectionTimeoutMS=2000,
            connectTimeoutMS=2000,
            socketTimeoutMS=2000,
            connect=False,
            tz_aware=True,
        )
        self.collection = self.client.get_default_database().predictions

    def ping(self):
        """Raise a PyMongo error when the database cannot be reached."""
        self.client.admin.command("ping")

    def save_prediction(self, prediction, received_at):
        """Store a completed analysis, including the case with no face."""
        document = {
            "label": prediction["label"],
            "confidence": prediction["confidence"],
            "face_count": prediction["face_count"],
            "captured_at": received_at,
            "source": "camera",
            "status": "no_face" if prediction["label"] is None else "recognized",
            "model": "mobilefacenet-2022july",
            "detector": "yunet-2023mar",
        }
        result = self.collection.insert_one(document)
        return str(result.inserted_id)

    def close(self):
        """Release database connections when the store is no longer needed."""
        self.client.close()
