FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir pipenv==2025.0.4

COPY Pipfile Pipfile.lock ./
RUN pipenv install --system --deploy

COPY app.py recognizer.py storage.py download_models.py ./
COPY models/README.md models/README.md
RUN python download_models.py

EXPOSE 8000

CMD ["python", "app.py"]
