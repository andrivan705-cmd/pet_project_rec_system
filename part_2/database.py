"""Подключение к PostgreSQL для запуска из каталога этапа."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from db_config import postgres_connection, postgres_engine

__all__ = ["postgres_connection", "postgres_engine"]
