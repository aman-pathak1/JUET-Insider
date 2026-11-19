
import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

STORE = Path(__file__).resolve().parent / "data" / "unanswered_queries.json"
_LOCK = threading.RLock()

FALLBACK_PATTERNS = [
    r"i (?:do not|don't) (?:know|have)\b",
    r"i (?:couldn't|could not|can't|cannot) (?:find|generate|answer|provide)\b",
    r"(?:no|not enough|insufficient) (?:relevant |verified |specific )?(?:information|context|data|details)\b",
    r"(?:documents|sources) do not contain\b",
    r"(?:information|details|name) (?:is|are) not (?:available|provided|mentioned|found)\b",
    r"(?:not found|couldn't find|could not find) in (?:the )?(?:available )?(?:juet )?(?:documents|sources|records)\b",
    r"(?:mujhe|mere paas) (?:is|iske|iss|yeh|ye|uske|iski)?\s*(?:bare mein|baare mein)?\s*(?:jaankari|jankari|information|pata|malum|maalum) nahi\b",
    r"(?:pata|malum|maalum) nahi\b",
    r"(?:jaankari|jankari|information|details|naam)\b.{0,120}\b(?:nahi|nahin)\b.{0,60}\b(?:di|mili|milta|milti|milte|hai|hain|gaya|gayi|gaye)\b",
    r"\b(?:nahi|nahin)\b.{0,50}\b(?:milta|milti|milte|mila|mili|di gayi|diya gaya)\b",
    r"(?:documents|sources|records) mein.{0,120}(?:nahi|nahin).{0,60}(?:hai|mila|mili|milta|milti|diya|gayi|gaya)\b",
    r"(?:जानकारी|पता|नाम) नहीं\b",
]


def is_unanswered(answer: str) -> bool:
    if not isinstance(answer, str) or not answer.strip():
        return False

    return any(
        re.search(pattern, answer, flags=re.IGNORECASE)
        for pattern in FALLBACK_PATTERNS
    )


def _read():
    if not STORE.exists():
        return []

    with STORE.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("Unanswered JSON must contain a list")

    return records


def _write(records):
    STORE.parent.mkdir(parents=True, exist_ok=True)
    temporary = STORE.with_name(STORE.name + ".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=2, ensure_ascii=False)

    temporary.replace(STORE)


def save_pending(question, bot_answer, user_id=None, thread_id=None):
    question = (question or "").strip()

    if not question or not is_unanswered(bot_answer):
        return None

    with _LOCK:
        records = _read()

        for record in records:
            if (
                record.get("thread_id") == thread_id
                and record.get("question") == question
                and record.get("bot_answer") == bot_answer
            ):
                return record["id"]

        record = {
            "id": str(uuid.uuid4()),
            "question": question,
            "bot_answer": bot_answer,
            "answer": None,
            "status": "pending",
            "user_id": user_id,
            "thread_id": thread_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "resolved_at": None,
        }

        records.append(record)
        _write(records)

        return record["id"]


def find_record(question, bot_answer, thread_id):
    with _LOCK:
        for record in reversed(_read()):
            if (
                record.get("question") == question
                and record.get("bot_answer") == bot_answer
                and record.get("thread_id") == thread_id
            ):
                return record

    return None


def resolve_record(record_id, answer):
    answer = (answer or "").strip()

    if not answer:
        raise ValueError("Answer cannot be empty")

    with _LOCK:
        records = _read()

        for record in records:
            if record.get("id") == record_id:
                record["answer"] = answer
                record["status"] = "resolved"
                record["resolved_at"] = datetime.now(timezone.utc).isoformat()

                _write(records)
                return record

    raise ValueError("Question not found")
