"""Receive camera photos and save their expression results."""

import os
from datetime import datetime, timezone

import cv2
from flask import Flask, request
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from werkzeug.exceptions import RequestEntityTooLarge

from recognizer import MAX_IMAGE_BYTES, load_models, recognize
from storage import save_prediction

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES
client = MongoClient(
    os.getenv("MONGO_URI", "mongodb://mongodb:27017/project_db"),
    serverSelectionTimeoutMS=3000,
)
database = client.get_default_database()
detector, classifier = load_models()


@app.get("/health")
def health():
    """Check that MongoDB can be reached."""
    try:
        client.admin.command("ping")
    except PyMongoError:
        return {"status": "error", "error": "database_unavailable"}, 503
    return {"status": "ok", "database": "ok"}


@app.post("/predict")
def predict():
    """Accept a JPEG and return its saved prediction."""
    if request.mimetype != "image/jpeg":
        return {"error": "unsupported_media_type"}, 415
    received_at = datetime.now(timezone.utc)
    try:
        result = recognize(request.get_data(), detector, classifier)
        prediction_id = save_prediction(database.predictions, result, received_at)
    except ValueError:
        return {"error": "invalid_image"}, 400
    except PyMongoError:
        app.logger.exception("Could not save the prediction")
        return {"error": "database_unavailable"}, 503
    except (RuntimeError, cv2.error):
        app.logger.exception("Could not recognize the expression")
        return {"error": "recognition_failed"}, 500
    return {**result, "prediction_id": prediction_id}


@app.errorhandler(RequestEntityTooLarge)
def image_too_large(_error):
    """Return a JSON error for photos over the size limit."""
    return {"error": "image_too_large"}, 413


if __name__ == "__main__":
    # Handle one request at a time because the model objects are shared.
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")), threaded=False)
