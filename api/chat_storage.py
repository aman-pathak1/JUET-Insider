import re
import sqlite3
import uuid
from pathlib import Path
from datetime import datetime, timezone


BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "data"
DB_PATH = DB_DIR / "chat_history.db"


def get_connection():
    DB_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(
        DB_PATH,
        timeout=30,
        check_same_thread=False
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def current_timestamp():
    return datetime.now(timezone.utc).isoformat()


def init_db():
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conversations (
                thread_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT 'New chat',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id)
                    REFERENCES users(user_id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS messages (
                message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (thread_id)
                    REFERENCES conversations(thread_id)
                    ON DELETE CASCADE,
                FOREIGN KEY (user_id)
                    REFERENCES users(user_id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS user_memories (
                user_id TEXT NOT NULL,
                memory_key TEXT NOT NULL,
                memory_value TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, memory_key),
                FOREIGN KEY (user_id)
                    REFERENCES users(user_id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_conversations_user
            ON conversations(user_id, updated_at);

            CREATE INDEX IF NOT EXISTS idx_messages_thread
            ON messages(thread_id, message_id);

            CREATE INDEX IF NOT EXISTS idx_user_memories_user
            ON user_memories(user_id);
        """)


def ensure_user(user_id):
    with get_connection() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO users (user_id, created_at)
            VALUES (?, ?)
            """,
            (user_id, current_timestamp())
        )


def create_conversation(user_id, title="New chat"):
    thread_id = str(uuid.uuid4())
    timestamp = current_timestamp()

    with get_connection() as conn:
        user = conn.execute(
            "SELECT user_id FROM users WHERE user_id = ?",
            (user_id,)
        ).fetchone()

        if user is None:
            raise ValueError("User does not exist.")

        conn.execute(
            """
            INSERT INTO conversations
            (thread_id, user_id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (thread_id, user_id, title, timestamp, timestamp)
        )

    return {
        "thread_id": thread_id,
        "user_id": user_id,
        "title": title,
        "created_at": timestamp,
        "updated_at": timestamp
    }


def list_conversations(user_id):
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                c.thread_id,
                c.title,
                c.created_at,
                c.updated_at,
                COUNT(m.message_id) AS message_count
            FROM conversations c
            LEFT JOIN messages m
                ON c.thread_id = m.thread_id
            WHERE c.user_id = ?
            GROUP BY c.thread_id
            ORDER BY c.updated_at DESC
            """,
            (user_id,)
        ).fetchall()

    return [dict(row) for row in rows]


def get_conversation(user_id, thread_id):
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT *
            FROM conversations
            WHERE user_id = ? AND thread_id = ?
            """,
            (user_id, thread_id)
        ).fetchone()

    return dict(row) if row else None


def get_messages(user_id, thread_id, limit=None):
    with get_connection() as conn:
        conversation = conn.execute(
            """
            SELECT thread_id
            FROM conversations
            WHERE user_id = ? AND thread_id = ?
            """,
            (user_id, thread_id)
        ).fetchone()

        if conversation is None:
            return None

        if limit is not None:
            rows = conn.execute(
                """
                SELECT message_id, role, content, created_at
                FROM (
                    SELECT message_id, role, content, created_at
                    FROM messages
                    WHERE thread_id = ? AND user_id = ?
                    ORDER BY message_id DESC
                    LIMIT ?
                )
                ORDER BY message_id ASC
                """,
                (thread_id, user_id, int(limit))
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT message_id, role, content, created_at
                FROM messages
                WHERE thread_id = ? AND user_id = ?
                ORDER BY message_id ASC
                """,
                (thread_id, user_id)
            ).fetchall()

    return [dict(row) for row in rows]


def add_message(user_id, thread_id, role, content):
    if role not in ("user", "assistant"):
        raise ValueError("Invalid message role.")

    timestamp = current_timestamp()

    with get_connection() as conn:
        conversation = conn.execute(
            """
            SELECT thread_id
            FROM conversations
            WHERE user_id = ? AND thread_id = ?
            """,
            (user_id, thread_id)
        ).fetchone()

        if conversation is None:
            raise ValueError("Conversation does not exist.")

        conn.execute(
            """
            INSERT INTO messages
            (thread_id, user_id, role, content, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (thread_id, user_id, role, content, timestamp)
        )

        conn.execute(
            """
            UPDATE conversations
            SET updated_at = ?
            WHERE thread_id = ? AND user_id = ?
            """,
            (timestamp, thread_id, user_id)
        )

        if role == "user":
            conn.execute(
                """
                UPDATE conversations
                SET title = CASE
                    WHEN title = 'New chat' THEN ?
                    ELSE title
                END
                WHERE thread_id = ? AND user_id = ?
                """,
                (content[:60], thread_id, user_id)
            )


def get_user_memory(user_id):
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT memory_key, memory_value
            FROM user_memories
            WHERE user_id = ?
            """,
            (user_id,)
        ).fetchall()

    return {row["memory_key"]: row["memory_value"] for row in rows}


def save_user_memory(user_id, memory_key, memory_value):
    key = str(memory_key).strip().lower()
    value = str(memory_value).strip()

    if not key or not value:
        return False

    with get_connection() as conn:
        user = conn.execute(
            "SELECT user_id FROM users WHERE user_id = ?",
            (user_id,)
        ).fetchone()
        if user is None:
            raise ValueError("User does not exist.")

        conn.execute(
            """
            INSERT INTO user_memories
                (user_id, memory_key, memory_value, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id, memory_key)
            DO UPDATE SET
                memory_value = excluded.memory_value,
                updated_at = excluded.updated_at
            """,
            (user_id, key, value, current_timestamp())
        )
    return True


def remember_explicit_name(user_id, message):
    """
    Save a name only when the user explicitly states it.
    Examples:
      - My name is Aman Pathak
      - I am Aman Pathak (only explicit name-like form is matched below)
      - Mera naam Aman Pathak hai
      - Call me Aman
    """
    if not isinstance(message, str):
        return False

    patterns = (
        r"\bmy\s+name\s+is\s+([A-Za-z][A-Za-z .'-]{1,59})",
        r"\bmera\s+naam\s+([A-Za-z][A-Za-z .'-]{1,59}?)(?:\s+hai\b|[.!?,]|$)",
        r"\bcall\s+me\s+([A-Za-z][A-Za-z .'-]{1,59})",
        r"\byou\s+can\s+call\s+me\s+([A-Za-z][A-Za-z .'-]{1,59})",
    )

    candidate = None
    for pattern in patterns:
        match = re.search(pattern, message.strip(), flags=re.IGNORECASE)
        if match:
            candidate = match.group(1)
            break

    if not candidate:
        return False

    candidate = re.sub(r"\s+", " ", candidate).strip(" .,'\"")
    candidate = re.split(
        r"\b(?:and|but|because|from|i am|i'm|my)\b",
        candidate,
        maxsplit=1,
        flags=re.IGNORECASE
    )[0].strip()

    if not candidate or len(candidate) > 60:
        return False

    # Explicit-name patterns should not store sentence fragments.
    words = candidate.split()
    if not 1 <= len(words) <= 5:
        return False
    if any(not re.fullmatch(r"[A-Za-z][A-Za-z'-]*", word) for word in words):
        return False

    name = " ".join(word[0].upper() + word[1:] for word in words)
    return save_user_memory(user_id, "name", name)


# ============================================================
# NEW (Long-term memory upgrade): generalized explicit-fact memory
# ------------------------------------------------------------
# The old design remembered only the user's name. These patterns extend
# persistent memory to other explicitly stated personal facts (branch,
# year, hometown, hostel, interests) in English and Hinglish, while
# keeping the same safety policy: only store what the user explicitly
# states — never infer facts.
# ============================================================
EXPLICIT_FACT_PATTERNS = (
    ("branch", (
        r"\bmy\s+branch\s+is\s+([A-Za-z][A-Za-z &.-]{1,40})",
        r"\bi\s+(?:study|am\s+studying)\s+(?:in\s+)?"
        r"(cse|ece|ee|me|ce|it|computer\s+science|electronics|mechanical|civil|chemical)\b",
        r"\bmeri\s+branch\s+([A-Za-z][A-Za-z &.-]{1,40}?)\s+hai\b",
    )),
    ("year", (
        r"\bi\s+am\s+(?:in|a)\s+((?:1st|2nd|3rd|4th|first|second|third|fourth|final)\s+year)\b",
        r"\bmain\s+((?:1st|2nd|3rd|4th|first|second|third|fourth|final)\s+year)\s+(?:me|mein)\s+h(?:u|oo)n?\b",
    )),
    ("hometown", (
        r"\bi\s+am\s+from\s+([A-Za-z][A-Za-z .-]{1,40})",
        r"\bmain\s+([A-Za-z][A-Za-z .-]{1,40}?)\s+se\s+h(?:u|oo)n?\b",
    )),
    ("hostel", (
        r"\bi\s+(?:live|stay)\s+in\s+([A-Za-z0-9][A-Za-z0-9 .-]{0,40}?)\s+hostel\b",
    )),
    ("interests", (
        r"\bi\s+am\s+interested\s+in\s+([A-Za-z0-9][A-Za-z0-9 ,&.-]{1,60})",
        r"\bmujhe\s+([A-Za-z0-9][A-Za-z0-9 ,&.-]{1,60}?)\s+(?:me|mein)\s+interest\s+hai\b",
    )),
)


def _clean_fact_value(value):
    value = re.sub(r"\s+", " ", str(value)).strip(" .,'\"")
    # NEW: stop at the first sentence boundary so multi-sentence messages
    # don't leak trailing text into the stored fact value.
    value = re.split(r"[.!?,;]", value, maxsplit=1)[0].strip()
    value = re.split(
        r"\b(?:and i|but|because|so|aur main)\b",
        value,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    return value


def remember_explicit_facts(user_id, message):
    """
    NEW: extract and persist every explicitly stated personal fact
    in one message. Wraps remember_explicit_name() so the original
    name behaviour is fully preserved.
    """
    if not isinstance(message, str) or not message.strip():
        return False
    saved = bool(remember_explicit_name(user_id, message))
    text = message.strip()
    for key, patterns in EXPLICIT_FACT_PATTERNS:
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue
            value = _clean_fact_value(match.group(1))
            if value and 1 <= len(value) <= 60:
                saved = bool(save_user_memory(user_id, key, value)) or saved
            break
    return saved


def delete_user_memory(user_id, memory_key=None):
    """NEW: let users clear one remembered fact or their entire memory."""
    with get_connection() as conn:
        if memory_key:
            cursor = conn.execute(
                """
                DELETE FROM user_memories
                WHERE user_id = ? AND memory_key = ?
                """,
                (user_id, str(memory_key).strip().lower()),
            )
        else:
            cursor = conn.execute(
                "DELETE FROM user_memories WHERE user_id = ?",
                (user_id,),
            )
        return cursor.rowcount


def rename_conversation(user_id, thread_id, title):
    """NEW (UI enhancement support): rename a saved conversation."""
    title = re.sub(r"\s+", " ", str(title)).strip()[:80]
    if not title:
        return False
    with get_connection() as conn:
        cursor = conn.execute(
            """
            UPDATE conversations
            SET title = ?, updated_at = ?
            WHERE user_id = ? AND thread_id = ?
            """,
            (title, current_timestamp(), user_id, thread_id),
        )
        return cursor.rowcount > 0


def delete_conversation(user_id, thread_id):
    with get_connection() as conn:
        cursor = conn.execute(
            """
            DELETE FROM conversations
            WHERE user_id = ? AND thread_id = ?
            """,
            (user_id, thread_id)
        )
        return cursor.rowcount > 0
