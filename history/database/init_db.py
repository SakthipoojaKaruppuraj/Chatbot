"""Idempotent database schema initialization (safe on existing databases)."""

from history.database.connection import Base, engine
from history.database import models  # noqa: F401 - register ORM models


def init_db() -> None:
    """Create missing tables/indexes cleanly without altering or dropping existing data."""
    Base.metadata.create_all(bind=engine, checkfirst=True)


if __name__ == "__main__":
    init_db()
    print("Database schema initialized cleanly.")
