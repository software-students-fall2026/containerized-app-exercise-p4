"""Send one JPEG to the expression service and read its prediction."""

import json
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from werkzeug.exceptions import BadRequest


class RecognitionError(Exception):
    """The service is unavailable or returned an unusable prediction."""


def recognize(photo, url):
    """POST image/jpeg. The service returns {"label": "happy"} or {"label": null}."""
    try:
        request = Request(url, data=photo, headers={"Content-Type": "image/jpeg"})
        with urlopen(request, timeout=8) as response:
            label = json.load(response)["label"]
    except HTTPError as exc:
        if exc.code == 400:
            raise BadRequest("Unreadable photo") from exc
        raise RecognitionError("Recognition request failed") from exc
    except (OSError, HTTPException, ValueError, KeyError, TypeError) as exc:
        raise RecognitionError("Could not read a prediction") from exc

    if label is None:
        return None
    if isinstance(label, str):
        label = label.strip().lower()
        if label.isalpha():
            return label
    raise RecognitionError("Invalid expression label")
