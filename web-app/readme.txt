Open /play to use the expression booth. Camera access requires localhost or HTTPS.

From the repository root, run docker compose up --build and open http://localhost:5000/play.
Compose connects the web app to http://ml:8000/predict. For a native Python run,
set RECOGNITION_URL to the prediction endpoint on your host.
Flask posts the captured JPEG as image/jpeg. The endpoint should return HTTP 200
with {"label":"happy"} for a prediction or {"label":null} when no face is found.
The booth uses all seven model labels (angry, disgust, fearful, happy, neutral,
sad and surprise). A new round excludes the previous prompt. Retakes keep the same prompt.
Only completed rounds enter history.
If the endpoint is offline, the player can retry the same snapshot.

Run pipenv run pytest from this directory for the Flask tests.
To run the optional browser checks, start the app, then use a Python environment
with playwright installed and run:
    python -m playwright install chromium
    python browser/check_booth.py -v
Set BOOTH_URL if the booth is not at http://127.0.0.1:5000/play.
