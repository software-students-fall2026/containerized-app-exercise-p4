"""Tests for game logic, round storage, and game history."""

from datetime import datetime, timezone

from unittest.mock import Mock

import pytest

from pymongo.errors import ServerSelectionTimeoutError

from game_logic import choose_target, is_match

from game_results import save_round


def test_choose_target_uses_supplied_labels():
    """Check that the target comes from the supplied labels."""

    assert choose_target(["happy"]) == "happy"

    assert choose_target(["sad"]) == "sad"

    labels = ["happy", "sad", "surprise"]

    assert choose_target(labels) in labels


@pytest.mark.parametrize(
    ("target", "detected", "expected"),
    [
        ("happy", "happy", True),
        ("happy", "sad", False),
    ],
)
def test_is_match(target, detected, expected):
    """Check matching and mismatched expressions."""

    assert is_match(target, detected) is expected


def test_save_round_stores_a_miss():
    """Check that a missed round is saved with its ID and outcome."""

    collection = Mock()

    save_round(collection, "round-1", "happy", "sad")

    collection.update_one.assert_called_once()

    call = collection.update_one.call_args

    query, update = call.args

    assert query == {"_id": "round-1"}

    assert call.kwargs["upsert"] is True

    record = update["$setOnInsert"]

    assert record["target"] == "happy"

    assert record["detected"] == "sad"

    assert record["success"] is False

    assert isinstance(record["played_at"], datetime)


def test_history_shows_empty_state(client, database):
    """Check that an empty history shows zero rounds."""

    rounds = database.game_rounds

    rounds.count_documents.return_value = 0

    rounds.find.return_value.sort.return_value.limit.return_value = []

    response = client.get("/history")

    page = response.get_data(as_text=True)

    assert response.status_code == 200

    assert "Total rounds played: <strong>0</strong>" in page

    assert "No rounds played yet." in page


def test_history_shows_total_and_recent_results(client, database):
    """Check the total count and the query for the latest 20 rounds."""

    rounds = database.game_rounds

    rounds.count_documents.return_value = 25

    cursor = rounds.find.return_value

    cursor.sort.return_value.limit.return_value = [
        {
            "played_at": datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc),
            "target": "happy",
            "detected": "sad",
            "success": False,
        }
    ]

    response = client.get("/history")

    page = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Total rounds played: <strong>25</strong>" in page
    assert "happy" in page
    assert "sad" in page
    assert "Miss" in page
    cursor.sort.assert_called_once_with("played_at", -1)
    cursor.sort.return_value.limit.assert_called_once_with(20)


def test_history_handles_database_error(client, database):
    """Check that a database failure returns a service error."""

    database.game_rounds.count_documents.side_effect = ServerSelectionTimeoutError(
        "Database unavailable"
    )

    response = client.get("/history")

    assert response.status_code == 503

    assert "Unable to load game history" in response.get_data(as_text=True)
