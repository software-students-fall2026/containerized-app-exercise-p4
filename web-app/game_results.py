"""Store game results in MongoDB."""

from datetime import datetime, timezone

from game_logic import is_match


def save_round(collection, round_id, target, detected):
    """Save a completed round only if its ID is new."""

    result = {
        "target": target,
        "detected": detected,
        "success": is_match(target, detected),
        "played_at": datetime.now(timezone.utc),
    }

    collection.update_one(
        {"_id": round_id},
        {"$setOnInsert": result},
        upsert=True,
    )
