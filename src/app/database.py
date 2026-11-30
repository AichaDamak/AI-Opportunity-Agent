import json
import sqlite3
from pathlib import Path
from typing import Any

from src.matching.offer_schema import JobOffer
from src.profile_analysis.candidate_schema import CandidateProfile


class AppDatabase:
    """Persistance SQLite pour les profils candidats, les offres et l'historique du chat."""

    def __init__(self, db_path: str | Path = "data/app.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_tables()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_tables(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS candidates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    profile_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS offers (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    company TEXT NOT NULL,
                    location TEXT NOT NULL,
                    contract_type TEXT NOT NULL,
                    description TEXT NOT NULL,
                    required_skills_json TEXT NOT NULL,
                    preferred_skills_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def save_candidate(self, profile: CandidateProfile) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO candidates (name, email, profile_json) VALUES (?, ?, ?)",
                (profile.name, profile.email, profile.model_dump_json()),
            )
            return int(cursor.lastrowid)

    def get_latest_candidate(self) -> CandidateProfile | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT profile_json FROM candidates ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return CandidateProfile.model_validate_json(row["profile_json"])

    def upsert_offer(self, offer: JobOffer) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO offers (
                    id, title, company, location, contract_type,
                    description, required_skills_json, preferred_skills_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    company = excluded.company,
                    location = excluded.location,
                    contract_type = excluded.contract_type,
                    description = excluded.description,
                    required_skills_json = excluded.required_skills_json,
                    preferred_skills_json = excluded.preferred_skills_json
                """,
                (
                    offer.id,
                    offer.title,
                    offer.company,
                    offer.location,
                    offer.contract_type,
                    offer.description,
                    json.dumps(offer.required_skills),
                    json.dumps(offer.preferred_skills),
                ),
            )

    def list_offers(self) -> list[JobOffer]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM offers ORDER BY created_at DESC, id ASC"
            ).fetchall()
        offers: list[JobOffer] = []
        for row in rows:
            offers.append(
                JobOffer(
                    id=row["id"],
                    title=row["title"],
                    company=row["company"],
                    location=row["location"],
                    contract_type=row["contract_type"],
                    description=row["description"],
                    required_skills=json.loads(row["required_skills_json"]),
                    preferred_skills=json.loads(row["preferred_skills_json"]),
                )
            )
        return offers

    def save_message(self, thread_id: str, role: str, message: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO chat_history (thread_id, role, message) VALUES (?, ?, ?)",
                (thread_id, role, message),
            )

    def get_messages(self, thread_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, message, created_at FROM chat_history WHERE thread_id = ? ORDER BY id ASC",
                (thread_id,),
            ).fetchall()
        return [
            {"role": row["role"], "message": row["message"], "created_at": row["created_at"]}
            for row in rows
        ]
