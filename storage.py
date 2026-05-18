import sqlite3, json
from datetime import datetime
from typing import Optional, Dict, List, Any

DB_PATH = "linkedin_agent.db"

class UserStorage:
    def __init__(self):
        self.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        self._create_tables()

    def _create_tables(self):
        with self.conn:
            self.conn.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    preferences TEXT DEFAULT '{}',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS posts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT,
                    date TEXT,
                    time TEXT,
                    content TEXT,
                    metadata TEXT DEFAULT '{}',
                    FOREIGN KEY(user_id) REFERENCES users(user_id)
                );
                CREATE TABLE IF NOT EXISTS proactive_schedule (
                    user_id TEXT PRIMARY KEY,
                    next_suggestion_time TEXT,
                    FOREIGN KEY(user_id) REFERENCES users(user_id)
                );
            """)

    # ----- User preferences -----
    def get_preferences(self, user_id: str) -> Dict:
        row = self.conn.execute(
            "SELECT preferences FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
        if row:
            return json.loads(row[0])
        self.conn.execute("INSERT OR IGNORE INTO users (user_id) VALUES (?)", (user_id,))
        self.conn.commit()
        return {}

    def update_preferences(self, user_id: str, prefs: Dict):
        self.conn.execute(
            "UPDATE users SET preferences = ? WHERE user_id = ?",
            (json.dumps(prefs), user_id)
        )
        self.conn.commit()

    # ----- Post history -----
    def add_post(self, user_id: str, date: str, time: str, content: str, metadata: Optional[Dict] = None):
        self.conn.execute(
            "INSERT INTO posts (user_id, date, time, content, metadata) VALUES (?, ?, ?, ?, ?)",
            (user_id, date, time, content, json.dumps(metadata or {}))
        )
        self.conn.commit()

    def get_recent_posts(self, user_id: str, limit: int = 5) -> List[Dict]:
        rows = self.conn.execute(
            "SELECT date, time, content, metadata FROM posts WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit)
        ).fetchall()
        return [{"date": r[0], "time": r[1], "content": r[2], "metadata": json.loads(r[3])} for r in rows]

    def get_last_post_date(self, user_id: str) -> Optional[str]:
        row = self.conn.execute(
            "SELECT date FROM posts WHERE user_id = ? ORDER BY id DESC LIMIT 1",
            (user_id,)
        ).fetchone()
        return row[0] if row else None

    # ----- Proactive notifications -----
    def set_next_suggestion_time(self, user_id: str, time_iso: str):
        self.conn.execute(
            "INSERT OR REPLACE INTO proactive_schedule (user_id, next_suggestion_time) VALUES (?, ?)",
            (user_id, time_iso)
        )
        self.conn.commit()

    def get_next_suggestion_time(self, user_id: str) -> Optional[str]:
        row = self.conn.execute(
            "SELECT next_suggestion_time FROM proactive_schedule WHERE user_id = ?",
            (user_id,)
        ).fetchone()
        return row[0] if row else None