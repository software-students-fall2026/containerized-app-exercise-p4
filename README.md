<!-- ![Lint-free](https://github.com/nyu-software-engineering/containerized-app-exercise/actions/workflows/lint.yml/badge.svg)

# Containerized App Exercise

Build a containerized app that uses machine learning. See [instructions](./instructions.md) for details.

# for build the docker container
docker compose up -d --build
# for input the mock data into DB 
docker compose cp ./scripts/seed.js mongodb:/tmp/seed.js
docker compose exec mongodb mongosh --quiet /tmp/seed.js
# for stop
docker compose stop -->
[![Web CI](https://github.com/software-students-fall2026/containerized-app-exercise-p4/actions/workflows/web-ci.yml/badge.svg?branch=main)](https://github.com/software-students-fall2026/containerized-app-exercise-p4/actions/workflows/web-ci.yml)
[![ML CI](https://github.com/software-students-fall2026/containerized-app-exercise-p4/actions/workflows/ml-ci.yml/badge.svg?branch=main)](https://github.com/software-students-fall2026/containerized-app-exercise-p4/actions/workflows/ml-ci.yml)

# Face Frame

Face Frame is a camera-based facial expression challenge application.

The application displays a random target expression. After a three-second
countdown, the browser captures a photo and sends it for analysis. The application
compares the detected expression with the target and stores the completed round.

Supported labels:

- angry
- disgust
- fearful
- happy
- neutral
- sad
- surprise

The model classifies visible facial expressions. Its confidence value is a
normalized model score, not measured accuracy.

## Team

- [Shiqi](https://github.com/ShiqiWang1115): camera page and browser interactions.
- [Jessie](https://github.com/jessiezhang218): expression recognition service.
- [Tony](https://github.com/TonyyZhou): game logic, storage, and history.
- [Jacky](https://github.com/Abyssjac): Docker, CI, and system integration.

## Architecture

The project runs three services with Docker Compose:

| Service | Responsibility |
| --- | --- |
| web | Flask pages, camera uploads, challenge evaluation, and game history |
| ml | Face detection, expression classification, and prediction storage |
| mongodb | Persistent prediction and game-round data |

The browser sends JPEG images to the Web service. The Web service calls the ML
service at `http://ml:8000/predict`.

The ML service stores prediction metadata in `project_db.predictions`.
The Web service stores completed rounds in `project_db.game_rounds`.

Uploaded photos are processed in memory and are not saved as image files.

## Requirements

For the container-based application:

- Git
- Docker Desktop or Docker Engine with Docker Compose
- Linux container support
- Internet access for the first image build
- A browser with camera support and an available camera

Python, MongoDB Server, and application dependencies do not need to be installed
directly on the host when running the application with Docker.

Host ports 5000 and 27017 must be available.

## Start the application

Clone the team repository and enter its root directory:

```sh
git clone https://github.com/software-students-fall2026/containerized-app-exercise-p4.git
cd containerized-app-exercise-p4
```

Build and start the services:

```sh
docker compose up -d --build --wait --wait-timeout 180
docker compose ps
```

The first build downloads Python dependencies and two verified model files.
Model weights are included in the resulting ML image.

Open:

- Game: http://localhost:5000/play
- Prediction dashboard: http://localhost:5000/
- Game history: http://localhost:5000/history

Allow camera access, start the countdown, and follow the expression prompt.

No seed data is required to play. Predictions and completed rounds create their
collections when first saved.

## Configuration

The default Compose configuration supplies:

| Service | Variable | Default |
| --- | --- | --- |
| web and ml | MONGO_URI | mongodb://mongodb:27017/project_db |
| web | RECOGNITION_URL | http://ml:8000/predict |

No private configuration file or API key is required for the default setup.

`RECOGNITION_URL` can be overridden through the environment or a root `.env` file.
Leave it unset to use the included ML service.

The ML service uses internal port 8000. It is not published to the host.

## Database

MongoDB data is stored in the named Docker volume `mongo-data`.

From MongoDB Compass on the host, connect to:

```text
mongodb://localhost:27017
```

Open `project_db` and inspect:

- `predictions`: model results, scores, timestamps, and model metadata.
- `game_rounds`: targets, detected labels, outcomes, and completion times.

Alternatively, open the MongoDB shell:

```sh
docker compose exec mongodb mongosh
```

Then run:

```javascript
use project_db
show collections
db.predictions.find().limit(20)
db.game_rounds.find().limit(20)
exit
```

Stopping or recreating containers does not delete the named volume.
Do not use `docker compose down -v` unless you intend to delete its stored data.

## Optional demo data

To add clearly marked mock predictions and example rounds:

```sh
docker compose cp ./scripts/seed.js mongodb:/tmp/seed.js
docker compose exec mongodb mongosh --quiet /tmp/seed.js
```

The script uses fixed IDs and can be repeated without creating duplicate demo
records. Demo rounds are included in the history total.

## Stop and restart

Stop the services:

```sh
docker compose stop
```

Start them again:

```sh
docker compose up -d --wait --wait-timeout 180
```

After changing application code, rebuild:

```sh
docker compose up -d --build --wait --wait-timeout 180
```

## Tests and code checks

Running tests directly requires Python 3.10 and Pipenv.

Web checks:

```sh
cd web-app
pipenv sync --dev
pipenv run pytest
pipenv run black --check --diff .
pipenv run pylint app.py game_logic.py game_results.py recognition.py tests
```

ML checks:

```sh
cd ../machine-learning-client
pipenv sync --dev
pipenv run pytest
pipenv run black --check --diff .
pipenv run pylint app.py recognizer.py storage.py download_models.py tests
```

Both subsystems require at least 80% application-code coverage.
Unit tests simulate external resources and do not establish real-camera accuracy.

## Integration smoke check

From the repository root, with all services running and host Python available:

```sh
python scripts/check_integration.py
```

This check exercises the real Web, ML, and MongoDB services with the included
no-face JPEG. It verifies that the prediction is saved and that no completed
game round is created for an image without a face.

The check adds a no-face prediction record to the database.

It does not replace manual testing with real facial expressions.

## Manual acceptance

Use [the acceptance checklist](docs/acceptance-checklist.md) to record:

- Real-camera expression results.
- Permission and error recovery.
- History and dashboard updates.
- Data persistence after restart.
- Setup on another teammate's computer.

## Continuous integration

- `lint.yml`: shared lint and format checks.
- `web-ci.yml`: Web lint, formatting, tests, coverage, and image build.
- `ml-ci.yml`: ML lint, formatting, tests, coverage, and image build.
- `integration-ci.yml`: three-service startup and real-service smoke check.

## Troubleshooting

Inspect service states and logs:

```sh
docker compose ps -a
docker compose logs --tail 100 ml web
```

Check ML readiness:

```sh
docker compose exec ml python -c "from urllib.request import urlopen; print(urlopen('http://127.0.0.1:8000/health').read().decode())"
```

If the camera cannot start:

- Use localhost or HTTPS.
- Allow camera permissions.
- Close other applications using the camera.

If the ML image cannot build, check internet access to package and model sources.

If a host port is already occupied, stop the conflicting service or change only
the host-side port in Compose and use the corresponding browser or Compass URL.

## Model documentation

See [the ML README](machine-learning-client/README.md) and
[model sources and licenses](machine-learning-client/models/README.md).