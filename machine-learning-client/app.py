"""HTTP interface for the facial expression recognition client."""

import os
from datetime import datetime, timezone

import cv2
from flask import Flask, jsonify, request
from pymongo.errors import PyMongoError
from werkzeug.exceptions import RequestEntityTooLarge

from recognizer import (
    MAX_IMAGE_BYTES,
    ExpressionRecognizer,
    InferenceError,
    InvalidImageError,
)
from storage import PredictionStore


def create_app(recognizer=None, store=None):
    """Create the service and load its models once at startup."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES
    if recognizer is None:
        recognizer = ExpressionRecognizer()
    if store is None:
        uri = os.environ.get("MONGO_URI", "mongodb://mongodb:27017/project_db")
        store = PredictionStore(uri)
    app.extensions["recognizer"] = recognizer
    app.extensions["prediction_store"] = store

    @app.get("/health")
    def health():
        """Report readiness of the loaded models and the database connection."""
        try:
            app.extensions["prediction_store"].ping()
        except PyMongoError:
            return {"status": "error", "error": "database_unavailable"}, 503
        return {"status": "ok", "database": "ok"}

    @app.post("/predict")
    def predict():
        """Read raw JPEG bytes and return a label, including null for no face."""
        if request.mimetype != "image/jpeg":
            return {"error": "unsupported_media_type"}, 415
        received_at = datetime.now(timezone.utc)
        try:
            result = app.extensions["recognizer"].predict(request.get_data())
            prediction_id = app.extensions["prediction_store"].save_prediction(
                result, received_at
            )
        except InvalidImageError:
            return {"error": "invalid_image"}, 400
        except PyMongoError:
            app.logger.exception("Could not save the analysis record")
            return {"error": "database_unavailable"}, 503
        except (InferenceError, cv2.error):
            app.logger.exception("Expression recognition failed")
            return {"error": "recognition_failed"}, 500
        return jsonify({**result, "prediction_id": prediction_id})

    @app.errorhandler(RequestEntityTooLarge)
    def image_too_large(_error):
        """Keep oversized request errors in the same JSON response format."""
        return {"error": "image_too_large"}, 413

    return app


def main():
    """Run the service on the container port used for local development."""
    create_app().run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
        debug=False,
        use_reloader=False,
    )


if __name__ == "__main__":
    main()
