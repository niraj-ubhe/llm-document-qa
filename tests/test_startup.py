import logging

import pytest
from sqlalchemy import create_engine, inspect, text

import app.startup as startup


def test_startup_runs_migrations_before_server(monkeypatch):
    calls = []
    monkeypatch.setattr(startup, "run_migrations", lambda: calls.append("migrate"))
    monkeypatch.setattr(startup, "start_server", lambda: calls.append("server"))

    startup.main()

    assert calls == ["migrate", "server"]


def test_migration_failure_prevents_server_start_and_does_not_log_exception_text(
    monkeypatch, caplog
):
    secret_detail = "PRIVATE_DB_CONNECTION_DETAIL"
    server_calls = []

    def fail_migrations():
        raise RuntimeError(secret_detail)

    monkeypatch.setattr(startup, "run_migrations", fail_migrations)
    monkeypatch.setattr(startup, "start_server", lambda: server_calls.append(True))

    with caplog.at_level(logging.ERROR, logger="app.startup"):
        with pytest.raises(SystemExit) as error:
            startup.main()

    assert error.value.code == 1
    assert server_calls == []
    assert "exception_type=RuntimeError" in caplog.text
    assert secret_detail not in caplog.text


def test_startup_runs_real_alembic_upgrade_before_starting_server(
    tmp_path, monkeypatch
):
    database_path = tmp_path / "startup-repair.sqlite3"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    engine = create_engine(database_url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE document_chunks "
                "(id INTEGER PRIMARY KEY, text TEXT NOT NULL)"
            )
        )
        connection.execute(
            text(
                "CREATE TABLE documents "
                "(id INTEGER PRIMARY KEY, filename TEXT NOT NULL)"
            )
        )
        connection.execute(
            text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)")
        )
        connection.execute(
            text("INSERT INTO alembic_version (version_num) VALUES ('20261215_02')")
        )
    engine.dispose()

    observed = []
    monkeypatch.setattr(startup, "start_server", lambda: observed.append("server"))
    startup.main()
    assert observed == ["server"]

    engine = create_engine(database_url)
    with engine.connect() as connection:
        assert "page_number" in {
            column["name"]
            for column in inspect(connection).get_columns("document_chunks")
        }
        assert "extracted_text_version" in {
            column["name"]
            for column in inspect(connection).get_columns("documents")
        }
        assert connection.execute(
            text("SELECT version_num FROM alembic_version")
        ).scalar_one() == "20261216_03"
    engine.dispose()


def test_startup_does_not_start_server_when_real_migration_fails(
    tmp_path, monkeypatch
):
    database_path = tmp_path / "startup-invalid-schema.sqlite3"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    engine = create_engine(database_url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE document_chunks "
                "(id INTEGER PRIMARY KEY, text TEXT NOT NULL)"
            )
        )
        connection.execute(
            text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)")
        )
        connection.execute(
            text("INSERT INTO alembic_version (version_num) VALUES ('20261215_02')")
        )
    engine.dispose()

    server_calls = []
    monkeypatch.setattr(startup, "start_server", lambda: server_calls.append(True))
    with pytest.raises(SystemExit) as error:
        startup.main()

    assert error.value.code == 1
    assert server_calls == []
    engine = create_engine(database_url)
    with engine.connect() as connection:
        assert connection.execute(
            text("SELECT version_num FROM alembic_version")
        ).scalar_one() == "20261215_02"
    engine.dispose()
