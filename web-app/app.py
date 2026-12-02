"""Run the expression game and show its saved results."""

import os
from uuid import uuid4

from flask import Flask, make_response, render_template, request
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from game_logic import choose_target
from game_results import save_round
from recognition import RecognitionError, recognize

app = Flask(__name__)
app.config["RECOGNITION_URL"] = os.getenv("RECOGNITION_URL", "")
PROMPTS = {
    "happy": "Lift your cheeks and give the camera a big smile.",
    "surprise": "Raise your eyebrows and open your mouth wide.",
    "sad": "Turn down the corners of your mouth and soften your eyes.",
    "neutral": "Relax your eyebrows and let your lips rest together.",
    "angry": "Draw your eyebrows down and press your lips together.",
    "disgust": "Wrinkle your nose and curl your upper lip.",
    "fearful": "Widen your eyes and pull the corners of your mouth back.",
}

client = MongoClient(
    os.environ["MONGO_URI"],
    serverSelectionTimeoutMS=3000,
)
database = client.get_default_database()


@app.get("/play")
def play():
    """Deal a fresh expression card each time the player enters the booth."""
    previous = request.args.get("previous")
    target = choose_target([label for label in PROMPTS if label != previous])
    page = make_response(
        render_template(
            "play.html", target=target, cue=PROMPTS[target], round_id=uuid4()
        )
    )
    page.cache_control.no_store = True
    return page


@app.post("/rounds/<uuid:round_id>/<target>")
def check_photo(round_id, target):
    """Check a JPEG and return the saved outcome for this round."""
    if target not in PROMPTS or request.mimetype != "image/jpeg":
        return {"error": "invalid_photo"}, 400
    request.max_content_length = 1024 * 1024
    try:
        photo = request.get_data()
        if not photo.startswith(b"\xff\xd8\xff") or not photo.endswith(b"\xff\xd9"):
            return {"error": "invalid_photo"}, 400
        return score_round(str(round_id), target, photo)
    except (BadRequest, RequestEntityTooLarge) as exc:
        return {"error": "invalid_photo"}, exc.code
    except RecognitionError:
        return {"error": "recognition_unavailable"}, 503
    except PyMongoError:
        app.logger.exception("Could not read or save the round")
        return {"error": "database_unavailable"}, 503


def score_round(round_id, target, photo):
    """Recognize and store the result once per round."""
    rounds = database.game_rounds
    key = {"_id": round_id}
    result = rounds.find_one(key)
    if result is None:
        label = recognize(photo, app.config["RECOGNITION_URL"])
        if label is None:
            return {"error": "no_face"}, 422
        save_round(rounds, round_id, target, label)
        result = rounds.find_one(key)
    if result is None:
        return {"error": "database_unavailable"}, 503
    return {name: result[name] for name in ("target", "detected", "success")}


@app.get("/")
def index():
    """Read the latest predictions and render the dashboard."""
    try:
        records = list(database.predictions.find().sort("captured_at", -1).limit(20))
    except PyMongoError:
        app.logger.exception("Failed to query MongoDB")
        return (
            render_template(
                "index.html",
                records=[],
                error="Unable to read the database. Check MongoDB and its configuration.",
            ),
            503,
        )

    return render_template(
        "index.html",
        records=records,
        error=None,
    )


@app.get("/history")
def game_history():
    """Show the total and the latest completed rounds."""
    try:
        rounds = database.game_rounds

        total_rounds = rounds.count_documents({})

        recent_rounds = list(rounds.find().sort("played_at", -1).limit(20))

    except PyMongoError:

        app.logger.exception("Failed to load game history")

        return (
            render_template(
                "history.html",
                total_rounds=None,
                recent_rounds=[],
                error="Unable to load game history. Please try again.",
            ),
            503,
        )

    return render_template(
        "history.html",
        total_rounds=total_rounds,
        recent_rounds=recent_rounds,
        error=None,
    )
