# Facial expression recognition client

The client uses the pretrained OpenCV Zoo YuNet detector and MobileFaceNet
expression model on the CPU. It accepts camera photos supplied by the web app.
See [model sources and licenses](models/README.md).

## Build the Docker image

From the repository root:

```sh
docker build --tag project4-ml:local ./machine-learning-client
```

The build installs the locked runtime dependencies and downloads both models,
verifies their hashes, and loads them with OpenCV. It needs internet access to
PyPI and OpenCV Zoo during the build. The finished image includes the models;
starting it does not download them or require host Python or a code mount.
Black, Pylint, and pytest are development dependencies.

For the existing `project4-jessie` Compose setup, first start MongoDB with
`docker compose up -d --wait mongodb`. Then run the image on the same network:

```sh
docker run -d --name project4-ml-check \
  --network project4-jessie_default \
  -p 127.0.0.1:8001:8000 \
  -e MONGO_URI=mongodb://mongodb:27017/project_db \
  project4-ml:local
curl http://localhost:8001/health
```

Port 8001 on the host avoids a conflict with the development service on 8000.
The network name depends on the Compose project name; other team members should
use their own project's network or integrate the service into Compose.

## Prepare and run

Use Python 3.10 and the dependencies in this subsystem's own `Pipfile.lock`:

```sh
pipenv sync --dev
pipenv run python download_models.py
pipenv run python app.py
```

The service listens on port 8000 by default. Set `PORT` to change the container
port. With the development container mapped to `127.0.0.1:8000`, the host can
reach it at `http://localhost:8000`.

MongoDB must also be running. `MONGO_URI` defaults to
`mongodb://mongodb:27017/project_db`, for containers on the same Compose network.
For a Python process running directly on the host, set it to
`mongodb://localhost:27017/project_db` instead.

## HTTP contract

- `GET /health` checks MongoDB and returns HTTP 200 with
  `{"status":"ok","database":"ok"}`. An unavailable database returns 503.
- `POST /predict` accepts raw JPEG bytes with `Content-Type: image/jpeg`, up to
  1 MiB. It does not require a multipart form or a JSON image wrapper.
- A detected face returns HTTP 200 with `label`, `confidence`, `face_count`,
  and the saved record's `prediction_id`.
- No face also returns HTTP 200, with `label:null`, `confidence:0.0`,
  `face_count:0`, and a `prediction_id`.
- Invalid JPEG data returns HTTP 400, unsupported media types return 415,
  oversized requests return 413, inference failures return 500, and database
  write failures return 503. Errors use a JSON `error` field.

The labels are `angry`, `disgust`, `fearful`, `happy`, `neutral`, `sad`, and
`surprise`. For multiple faces the largest detected face is classified.
`confidence` is a normalized model score, not a measurement of accuracy.

## Analysis records

The ML service itself uses PyMongo to save each completed analysis in
`project_db.predictions`. Records contain `label`, `confidence`, `face_count`,
`captured_at`, `source`, `status`, and the model names. To retain the existing
dashboard's field names, `captured_at` records the UTC time the ML service
received the request; the current JPEG-only request contains no camera timestamp.
No-face analyses are recorded with a null label and the `no_face` status.
Photos are processed in memory and are not saved to disk or MongoDB by this
service. The image build copies only the four application modules and the model
source README; test photos and local model files are excluded from its context.

The web app continues to manage challenge results in `game_rounds`. It reads
the response's `label` and can ignore the additional prediction metadata.

## Manual check

From the repository root, test the development service's no-face response with:

```sh
curl -i -H 'Content-Type: image/jpeg' \
  --data-binary @machine-learning-client/tests/fixtures/no-face.jpg \
  http://localhost:8000/predict
```

To test the standalone image described above instead, use
`http://localhost:8001/predict`. The development service uses host port 8000;
the standalone image check uses host port 8001. Both listen on container port
8000.

The web app's `RECOGNITION_URL` should point to the full prediction URL. From a
web container on Docker Desktop calling the host-mapped service, use
`http://host.docker.internal:8000/predict` for development, or
`http://host.docker.internal:8001/predict` for the standalone image check. The
final Compose integration also needs the ML container and its recognition URL
to be configured by the team.

For the final Compose setup, the ML service can build from
`./machine-learning-client`, use the same `MONGO_URI` as the web app, and depend
on a healthy `mongodb` service. If it is named `ml`, the web app should use
`RECOGNITION_URL=http://ml:8000/predict`. Both services must share a network.

## Automated tests

Run from the machine learning client directory after `pipenv sync --dev`:

```sh
pipenv run pytest
```

The suite checks JPEG validation, image preprocessing, landmark alignment,
label mapping, HTTP responses, database metadata, and repeatable model
downloads. Unit tests use isolated model and database substitutes. Coverage
includes the subsystem's application code and branches, with an 80% minimum;
tests and virtual-environment dependencies are excluded from the measurement.
The four application modules are listed explicitly in `pytest.ini`, avoiding
OpenCV loader scripts that appear as synthetic filenames in the working
directory. Include any additional application modules in that list when adding
new code.

There is also an optional test with the real locally downloaded models and
Shiqi's no-face photo. In the development container, enable it with:

```sh
docker exec -e RUN_MODEL_INTEGRATION=1 project4-ml-dev pipenv run pytest
```

The integration test skips itself if the local weights or photo are missing.
It never downloads weights during the test run.

## Formatting and linting

From this subsystem's directory, run:

```sh
pipenv run black .
pipenv run black --check --diff .
pipenv run pylint app.py recognizer.py storage.py download_models.py tests
```

All application and test files remain in scope. Pylint is allowed to inspect
OpenCV's native extension. For native members that Pylint still cannot resolve,
`pyproject.toml` lists only the exact OpenCV names exercised by the tests and
manual checks. The single-operation recognizer class has a local exception to
the minimum-public-method count; it keeps its model state between calls.

## Continuous integration

The repository's `ML CI` workflow checks the lock, installs development
dependencies, runs Black and Pylint, requires at least 80% test coverage, and
builds this subsystem's Docker image. It runs for pull requests and pushes to
`main` or `master`, and also supports manual runs. The default pytest run skips
the optional real-model test; the image build downloads and loads the actual
models. A real camera check and the optional real-model test are separate
integration checks.
