from collections.abc import Generator
import os

# TestClient requests exercise the explicitly permitted test mode.
os.environ.setdefault("APP_ENV", "test")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.main import app, get_db, _rate_windows
from app.models import DocumentChunk  # Ensure chunk tables are registered in metadata.


@pytest.fixture
def api_client(monkeypatch: pytest.MonkeyPatch) -> Generator:
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(test_engine, "connect")
    def enable_sqlite_foreign_keys(connection, _record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    test_sessions = sessionmaker(
        bind=test_engine, autoflush=False, expire_on_commit=False
    )
    monkeypatch.setattr("app.main.engine", test_engine)

    def override_get_db():
        with test_sessions() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    _rate_windows.clear()
    try:
        with TestClient(app) as client:
            yield client, test_sessions, test_engine
    finally:
        app.dependency_overrides.clear()
        _rate_windows.clear()
        test_engine.dispose()
