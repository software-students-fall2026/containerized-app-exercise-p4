# Facial expression recognition client

This Python 3.10 service recognizes expressions in camera photos using the CPU.
Models come from OpenCV Zoo: [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
and [MobileFaceNet FER](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition).
See [model sources and licenses](models/README.md).

## Files

- `app.py`: the global Flask app, JPEG routes, and MongoDB connection.
- `recognizer.py`: model loading, face alignment, preprocessing, and recognition.
- `storage.py`: a function that saves prediction metadata.
- `download_models.py`: downloads both weights, checks SHA-256, and loads them.

The app loads both models once at startup. Its server handles one request at a
time (`threaded=False`) because the model objects are shared.

## Run with Python

From `machine-learning-client/`, with Python 3.10, Pipenv, and MongoDB available:

```sh
pipenv sync --dev
pipenv run python download_models.py
export MONGO_URI=mongodb://localhost:27017/project_db
pipenv run python app.py
```

The default port is 8000; set `PORT` to change it. In containers, the default
`MONGO_URI` is `mongodb://mongodb:27017/project_db` on the same Compose network.

## Run with Docker

From the repository root, using the existing `project4-jessie` Compose setup:

```sh
docker compose up -d --wait mongodb
docker build -t project4-ml:local ./machine-learning-client
docker run -d --name project4-ml-check \
  --network project4-jessie_default \
  -p 127.0.0.1:8001:8000 \
  -e MONGO_URI=mongodb://mongodb:27017/project_db \
  project4-ml:local
curl http://localhost:8001/health
curl -H 'Content-Type: image/jpeg' \
  --data-binary @machine-learning-client/tests/fixtures/no-face.jpg \
  http://localhost:8001/predict
```

This maps host port 8001 to container port 8000. Other checkout names may use a
different Compose network. The build needs internet access for dependencies
and verified model downloads; the finished image includes the model weights.

## HTTP API

- `GET /health`: pings MongoDB; returns `{"status":"ok","database":"ok"}`
  with HTTP 200, or HTTP 503 when MongoDB is unavailable.
- `POST /predict`: send raw JPEG bytes with `Content-Type: image/jpeg`, up to
  1 MiB. The response includes `label`, `confidence`, `face_count`, and
  `prediction_id`. For multiple faces, the largest is classified.
- No face is a normal HTTP 200 result: `label:null`, `confidence:0.0`,
  `face_count:0`, and a saved `prediction_id`.
- JSON errors use an `error` field: invalid JPEG 400, wrong media type 415,
  oversized photo 413, inference failure 500, or database failure 503.

Labels: `angry`, `disgust`, `fearful`, `happy`, `neutral`, `sad`, `surprise`.
`confidence` is a normalized model score, not measured accuracy.

## Database and team integration

The ML service saves results to `project_db.predictions`, including no-face
results. Metadata includes `label`, `confidence`, `face_count`, `captured_at`
(UTC request time), `source`, `status`, `model`, and `detector`. Uploaded photos
stay in memory and are not saved to disk or MongoDB. The Web app manages
challenge results separately in `game_rounds`.

Jacky will finish the three-container Compose setup. Use the same MongoDB URI
and shared network. If this service is named `ml`, configure the Web app with
`RECOGNITION_URL=http://ml:8000/predict`. Shiqi's backend sends the JPEG and reads
`label`; the extra response fields do not change that contract.

## Tests and code checks

From `machine-learning-client/` after `pipenv sync --dev`:

```sh
pipenv run pytest
RUN_MODEL_INTEGRATION=1 pipenv run pytest
pipenv run black .
pipenv run black --check --diff .
pipenv run pylint app.py recognizer.py storage.py download_models.py tests
```

Unit tests use simulated models and MongoDB. Coverage must be at least 80% for
the application code. The optional real-model test uses local weights and the
provided no-face photo; it skips when they are missing and never downloads them.
The ML CI workflow checks the lock, formatting, lint, tests, coverage, and Docker
build for pull requests and pushes to `main` or `master`.
