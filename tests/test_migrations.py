from alembic import command
from alembic.config import Config
import pytest
from sqlalchemy import create_engine, inspect, text


def test_page_number_migration_preserves_rows_and_downgrades_only_new_column(
    tmp_path, monkeypatch
):
    database_path = tmp_path / "migration-test.sqlite3"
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
                "(id INTEGER PRIMARY KEY, extracted_text TEXT)"
            )
        )
        connection.execute(
            text("INSERT INTO document_chunks (id, text) VALUES (7, 'legacy chunk')")
        )
        connection.execute(
            text(
                "INSERT INTO documents (id, extracted_text) "
                "VALUES (3, 'legacy document text')"
            )
        )
    engine.dispose()

    config = Config("alembic.ini")
    command.upgrade(config, "head")

    engine = create_engine(database_url)
    with engine.connect() as connection:
        columns = {
            column["name"]: column
            for column in inspect(connection).get_columns("document_chunks")
        }
        document_columns = {
            column["name"]: column
            for column in inspect(connection).get_columns("documents")
        }
        assert columns["page_number"]["nullable"] is True
        assert document_columns["extracted_text_version"]["nullable"] is True
        assert connection.execute(
            text("SELECT id, text, page_number FROM document_chunks")
        ).one() == (7, "legacy chunk", None)
        assert connection.execute(
            text("SELECT id, extracted_text, extracted_text_version FROM documents")
        ).one() == (3, "legacy document text", None)
    engine.dispose()

    command.downgrade(config, "20261215_01")

    engine = create_engine(database_url)
    with engine.connect() as connection:
        chunk_columns = {
            column["name"]
            for column in inspect(connection).get_columns("document_chunks")
        }
        assert chunk_columns == {"id", "text", "page_number"}
        assert connection.execute(
            text("SELECT id, text, page_number FROM document_chunks")
        ).one() == (7, "legacy chunk", None)
        document_column_names = {
            column["name"]
            for column in inspect(connection).get_columns("documents")
        }
        assert document_column_names == {"id", "extracted_text"}
        assert connection.execute(
            text("SELECT id, extracted_text FROM documents")
        ).one() == (3, "legacy document text")
    engine.dispose()

    command.downgrade(config, "base")

    engine = create_engine(database_url)
    with engine.connect() as connection:
        chunk_columns = {
            column["name"]
            for column in inspect(connection).get_columns("document_chunks")
        }
        assert chunk_columns == {"id", "text"}
        assert connection.execute(
            text("SELECT id, text FROM document_chunks")
        ).one() == (7, "legacy chunk")
        document_column_names = {
            column["name"]
            for column in inspect(connection).get_columns("documents")
        }
        assert document_column_names == {"id", "extracted_text"}
        assert connection.execute(
            text("SELECT id, extracted_text FROM documents")
        ).one() == (3, "legacy document text")
    engine.dispose()


def test_migration_fails_clearly_when_document_chunks_table_is_missing(
    tmp_path, monkeypatch
):
    database_path = tmp_path / "missing-chunks.sqlite3"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    config = Config("alembic.ini")

    with pytest.raises(RuntimeError, match="document_chunks does not exist"):
        command.upgrade(config, "head")

    engine = create_engine(database_url)
    with engine.connect() as connection:
        tables = set(inspect(connection).get_table_names())
        if "alembic_version" in tables:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).all() == []
    engine.dispose()


def test_encoding_version_migration_fails_when_documents_table_is_missing(
    tmp_path, monkeypatch
):
    database_path = tmp_path / "missing-documents.sqlite3"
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
    engine.dispose()

    config = Config("alembic.ini")
    with pytest.raises(RuntimeError, match="documents does not exist"):
        command.upgrade(config, "head")

    engine = create_engine(database_url)
    with engine.connect() as connection:
        tables = set(inspect(connection).get_table_names())
        revision = connection.execute(
            text("SELECT version_num FROM alembic_version")
        ).scalar_one()
        assert revision == "20261215_01"
        assert "documents" not in tables
    engine.dispose()
