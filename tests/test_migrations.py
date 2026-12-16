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


def test_reconciliation_migration_repairs_head_schema_without_changing_rows(
    tmp_path, monkeypatch
):
    database_path = tmp_path / "schema-drift.sqlite3"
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
            text("INSERT INTO document_chunks (id, text) VALUES (7, 'kept chunk')")
        )
        connection.execute(
            text("INSERT INTO documents (id, filename) VALUES (3, 'kept.pdf')")
        )
        connection.execute(
            text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)")
        )
        connection.execute(
            text("INSERT INTO alembic_version (version_num) VALUES ('20261215_02')")
        )
    engine.dispose()

    config = Config("alembic.ini")
    command.upgrade(config, "head")
    command.upgrade(config, "head")  # Re-running at head is a no-op.

    engine = create_engine(database_url)
    with engine.connect() as connection:
        chunk_columns = {
            column["name"]: column
            for column in inspect(connection).get_columns("document_chunks")
        }
        document_columns = {
            column["name"]: column
            for column in inspect(connection).get_columns("documents")
        }
        assert chunk_columns["page_number"]["nullable"] is True
        assert document_columns["extracted_text_version"]["nullable"] is True
        assert connection.execute(
            text("SELECT id, text, page_number FROM document_chunks")
        ).one() == (7, "kept chunk", None)
        assert connection.execute(
            text("SELECT id, filename, extracted_text_version FROM documents")
        ).one() == (3, "kept.pdf", None)
        assert connection.execute(
            text("SELECT version_num FROM alembic_version")
        ).scalar_one() == "20261216_03"
    engine.dispose()

    command.downgrade(config, "20261215_02")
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
            text("SELECT id, text FROM document_chunks")
        ).one() == (7, "kept chunk")
        assert connection.execute(
            text("SELECT id, filename FROM documents")
        ).one() == (3, "kept.pdf")
    engine.dispose()
    command.upgrade(config, "head")  # Re-upgrading sees the columns and is safe.


@pytest.mark.parametrize("preexisting_column", ["page_number", "extracted_text_version"])
def test_reconciliation_migration_preserves_either_existing_metadata_column(
    tmp_path, monkeypatch, preexisting_column
):
    database_path = tmp_path / f"partial-{preexisting_column}.sqlite3"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)

    chunk_metadata = ", page_number INTEGER" if preexisting_column == "page_number" else ""
    document_metadata = (
        ", extracted_text_version SMALLINT"
        if preexisting_column == "extracted_text_version"
        else ""
    )
    chunk_page = ", page_number" if preexisting_column == "page_number" else ""
    chunk_value = ", 4" if preexisting_column == "page_number" else ""
    document_version = (
        ", extracted_text_version"
        if preexisting_column == "extracted_text_version"
        else ""
    )
    document_value = ", 1" if preexisting_column == "extracted_text_version" else ""

    engine = create_engine(database_url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE document_chunks "
                f"(id INTEGER PRIMARY KEY, text TEXT NOT NULL{chunk_metadata})"
            )
        )
        connection.execute(
            text(
                "CREATE TABLE documents "
                f"(id INTEGER PRIMARY KEY, filename TEXT NOT NULL{document_metadata})"
            )
        )
        connection.execute(
            text(
                "INSERT INTO document_chunks (id, text"
                f"{chunk_page}) VALUES (7, 'kept chunk'{chunk_value})"
            )
        )
        connection.execute(
            text(
                "INSERT INTO documents (id, filename"
                f"{document_version}) VALUES (3, 'kept.pdf'{document_value})"
            )
        )
        connection.execute(
            text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)")
        )
        connection.execute(
            text("INSERT INTO alembic_version (version_num) VALUES ('20261215_02')")
        )
    engine.dispose()

    command.upgrade(Config("alembic.ini"), "head")

    engine = create_engine(database_url)
    with engine.connect() as connection:
        chunk_row = connection.execute(
            text("SELECT id, text, page_number FROM document_chunks")
        ).one()
        expected_page = 4 if preexisting_column == "page_number" else None
        assert chunk_row == (7, "kept chunk", expected_page)
        document_row = connection.execute(
            text("SELECT id, filename, extracted_text_version FROM documents")
        ).one()
        expected_version = (
            1 if preexisting_column == "extracted_text_version" else None
        )
        assert document_row == (3, "kept.pdf", expected_version)
    engine.dispose()


def test_reconciliation_migration_preserves_both_existing_columns(tmp_path, monkeypatch):
    database_path = tmp_path / "both-columns-present.sqlite3"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)

    engine = create_engine(database_url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE document_chunks "
                "(id INTEGER PRIMARY KEY, text TEXT NOT NULL, page_number INTEGER)"
            )
        )
        connection.execute(
            text(
                "CREATE TABLE documents "
                "(id INTEGER PRIMARY KEY, filename TEXT NOT NULL, "
                "extracted_text_version SMALLINT)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO document_chunks (id, text, page_number) "
                "VALUES (7, 'kept chunk', 4)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO documents (id, filename, extracted_text_version) "
                "VALUES (3, 'kept.pdf', 1)"
            )
        )
        connection.execute(
            text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)")
        )
        connection.execute(
            text("INSERT INTO alembic_version (version_num) VALUES ('20261215_02')")
        )
    engine.dispose()

    command.upgrade(Config("alembic.ini"), "head")

    engine = create_engine(database_url)
    with engine.connect() as connection:
        assert connection.execute(
            text("SELECT id, text, page_number FROM document_chunks")
        ).one() == (7, "kept chunk", 4)
        assert connection.execute(
            text("SELECT id, filename, extracted_text_version FROM documents")
        ).one() == (3, "kept.pdf", 1)
        assert connection.execute(
            text("SELECT version_num FROM alembic_version")
        ).scalar_one() == "20261216_03"
    engine.dispose()


def test_reconciliation_migration_fails_without_required_table_and_keeps_revision(
    tmp_path, monkeypatch
):
    database_path = tmp_path / "missing-repair-table.sqlite3"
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

    with pytest.raises(RuntimeError, match="documents does not exist"):
        command.upgrade(Config("alembic.ini"), "head")

    engine = create_engine(database_url)
    with engine.connect() as connection:
        assert connection.execute(
            text("SELECT version_num FROM alembic_version")
        ).scalar_one() == "20261215_02"
        assert "page_number" not in {
            column["name"]
            for column in inspect(connection).get_columns("document_chunks")
        }
    engine.dispose()
