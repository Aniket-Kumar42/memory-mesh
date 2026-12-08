"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


SOURCE_RELIABILITY_DEFAULTS: dict[str, float] = {
    "system_telemetry": 0.95,
    "admin_verified": 0.92,
    "deployment_log": 0.90,
    "documentation": 0.80,
    "user_note": 0.70,
    "chat_mention": 0.50,
    "unverified_rumor": 0.30,
}


@dataclass(frozen=True)
class Settings:
    mysql_host: str
    mysql_port: int
    mysql_user: str
    mysql_password: str
    mysql_database: str
    database_url_override: str
    gemini_api_key: str
    gemini_model: str
    api_base_url: str
    embedding_backend: str
    embedding_model: str

    @property
    def database_url(self) -> str:
        if self.database_url_override:
            return self.database_url_override
        user = quote_plus(self.mysql_user)
        password = quote_plus(self.mysql_password)
        auth = f"{user}:{password}" if self.mysql_password else user
        return (
            f"mysql+mysqlconnector://{auth}@{self.mysql_host}:{self.mysql_port}"
            f"/{self.mysql_database}"
        )

    @property
    def server_base_url(self) -> str:
        """MySQL URL without database name, used to ensure schema exists."""
        user = quote_plus(self.mysql_user)
        password = quote_plus(self.mysql_password)
        auth = f"{user}:{password}" if self.mysql_password else user
        return f"mysql+mysqlconnector://{auth}@{self.mysql_host}:{self.mysql_port}"

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.gemini_api_key.strip())


def get_settings() -> Settings:
    return Settings(
        mysql_host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        mysql_port=int(os.getenv("MYSQL_PORT", "3306")),
        mysql_user=os.getenv("MYSQL_USER", "root"),
        mysql_password=os.getenv("MYSQL_PASSWORD", ""),
        mysql_database=os.getenv("MYSQL_DATABASE", "memorymesh"),
        database_url_override=os.getenv("DATABASE_URL", "").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        api_base_url=os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/"),
        embedding_backend=os.getenv("EMBEDDING_BACKEND", "auto").strip().lower(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip(),
    )
