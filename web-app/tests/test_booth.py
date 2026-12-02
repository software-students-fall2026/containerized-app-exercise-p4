"""Check expression cards, photo uploads and the recognition contract."""

from io import BytesIO
from unittest.mock import Mock
from urllib.error import HTTPError, URLError

import pytest
from pymongo.errors import ConnectionFailure

from recognition import RecognitionError, recognize

ROUND = "/rounds/94ade99d-9695-4dc4-808b-1f051d1d946d/happy"
PHOTO = b"\xff\xd8\xfftest\xff\xd9"
LABELS = ("angry", "disgust", "fearful", "happy", "neutral", "sad", "surprise")


def upload(client, photo=PHOTO):
    """Post a frame in the format used by the browser."""
    return client.post(ROUND, data=photo, content_type="image/jpeg")


def test_play_page(client):
    """Visitors can enter the booth without granting camera access."""
    assert b'href="/play"' in client.get("/").data
    first = client.get("/play")
    assert first.status_code == 200
    assert first.cache_control.no_store
    assert b"Enable camera" in first.data
    assert b'data-check-url="/rounds/' in first.data
    assert first.data != client.get("/play").data


@pytest.mark.parametrize("previous", (None, *LABELS))
def test_next_card_excludes_previous(client, monkeypatch, previous):
    """Offer all model labels on entry and exclude the last card on later rounds."""
    chooser = Mock(side_effect=lambda labels: labels[0])
    monkeypatch.setattr("app.choose_target", chooser)
    page = client.get("/play", query_string={"previous": previous})
    assert page.status_code == 200
    assert set(chooser.call_args.args[0]) == set(LABELS) - {previous}


@pytest.mark.parametrize("detected, matched", [("happy", True), ("neutral", False)])
def test_new_result(client, database, monkeypatch, detected, matched):
    """Recognize the photo and return the round stored by the game."""
    result = {"target": "happy", "detected": detected, "success": matched}
    database.game_rounds.find_one.side_effect = [None, result]
    service = Mock(return_value=detected)
    monkeypatch.setattr("app.recognize", service)
    assert upload(client).json == result
    service.assert_called_once()
    assert service.call_args.args[0] == PHOTO
    database.game_rounds.update_one.assert_called_once()


def test_repeat_submission(client, database, monkeypatch):
    """A replay uses the saved result even if the service is offline."""
    result = {"target": "happy", "detected": "happy", "success": True}
    database.game_rounds.find_one.return_value = result
    service = Mock()
    monkeypatch.setattr("app.recognize", service)
    assert upload(client).json == result
    service.assert_not_called()
    database.game_rounds.update_one.assert_not_called()


def test_no_face_and_unavailable(client, database, monkeypatch):
    """Failed attempts stay out of game history and allow a retry."""
    database.game_rounds.find_one.return_value = None
    monkeypatch.setattr("app.recognize", Mock(side_effect=[None, RecognitionError()]))
    response = upload(client)
    assert (response.status_code, response.json["error"]) == (422, "no_face")
    response = upload(client)
    assert (response.status_code, response.json["error"]) == (
        503,
        "recognition_unavailable",
    )
    database.game_rounds.update_one.assert_not_called()


def test_database_failure(client, database):
    """Report a storage outage without declaring a result."""
    database.game_rounds.find_one.side_effect = ConnectionFailure()
    response = upload(client)
    assert response.status_code == 503
    assert response.json["error"] == "database_unavailable"


def test_invalid_capture(client, database):
    """Reject bad or oversized photos before reaching the database."""
    assert client.post(ROUND, data="text").status_code == 400
    assert upload(client, b"no jpeg").status_code == 400
    assert upload(client, b"x" * (1024 * 1024 + 1)).status_code == 413
    database.game_rounds.find_one.assert_not_called()


@pytest.mark.parametrize(
    "status, expected", [(400, "invalid_photo"), (503, "recognition_unavailable")]
)
def test_model_rejects_upload(client, database, monkeypatch, status, expected):
    """An unreadable photo needs a retake. An offline model allows a retry."""
    database.game_rounds.find_one.return_value = None
    url = "http://model/predict"
    monkeypatch.setitem(client.application.config, "RECOGNITION_URL", url)
    monkeypatch.setattr(
        "recognition.urlopen", Mock(side_effect=HTTPError(url, status, "", {}, None))
    )
    response = upload(client)
    assert (response.status_code, response.json["error"]) == (status, expected)
    database.game_rounds.update_one.assert_not_called()


@pytest.mark.parametrize(
    "body, label", [(b'{"label":" Happy "}', "happy"), (b'{"label":null}', None)]
)
def test_recognition_response(monkeypatch, body, label):
    """Send the JPEG unchanged and normalize the detected label."""
    transport = Mock(return_value=BytesIO(body))
    monkeypatch.setattr("recognition.urlopen", transport)
    assert recognize(PHOTO, "http://model/predict") == label
    request = transport.call_args.args[0]
    assert request.data == PHOTO
    assert request.get_header("Content-type") == "image/jpeg"


@pytest.mark.parametrize("body", [b"{}", b"bad", b'{"label":42}', b'{"label":"??"}'])
def test_invalid_prediction(monkeypatch, body):
    """Malformed responses must not become missed challenges."""
    monkeypatch.setattr("recognition.urlopen", Mock(return_value=BytesIO(body)))
    with pytest.raises(RecognitionError):
        recognize(PHOTO, "http://model/predict")


def test_recognition_offline(monkeypatch):
    """Handle an unset or unreachable service."""
    monkeypatch.setattr("recognition.urlopen", Mock(side_effect=URLError("offline")))
    for url in ("", "http://model/predict"):
        with pytest.raises(RecognitionError):
            recognize(PHOTO, url)
