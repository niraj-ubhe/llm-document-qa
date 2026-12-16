from types import SimpleNamespace

import pytest

from app.migration_lock import migration_lock


class FakeConnection:
    def __init__(self, dialect="postgresql", fail_on=None):
        self.dialect = SimpleNamespace(name=dialect)
        self.fail_on = fail_on
        self.operations = []

    def execute(self, statement, parameters):
        operation = "lock" if "pg_advisory_lock(" in str(statement) else "unlock"
        self.operations.append((operation, parameters))
        if self.fail_on == operation:
            raise OSError(f"{operation} failed")

    def commit(self):
        self.operations.append(("commit", None))


def test_postgres_migration_lock_is_released_after_success():
    connection = FakeConnection()

    with migration_lock(connection):
        connection.operations.append(("migration", None))

    assert [operation for operation, _ in connection.operations] == [
        "lock",
        "commit",
        "migration",
        "unlock",
        "commit",
    ]


def test_postgres_migration_lock_is_released_after_migration_failure():
    connection = FakeConnection()

    with pytest.raises(RuntimeError, match="migration failed"):
        with migration_lock(connection):
            raise RuntimeError("migration failed")

    assert [operation for operation, _ in connection.operations] == [
        "lock",
        "commit",
        "unlock",
        "commit",
    ]


def test_migration_failure_is_preserved_if_unlock_also_fails():
    connection = FakeConnection(fail_on="unlock")

    with pytest.raises(RuntimeError, match="original migration failure"):
        with migration_lock(connection):
            raise RuntimeError("original migration failure")

    assert [operation for operation, _ in connection.operations] == [
        "lock",
        "commit",
        "unlock",
    ]


def test_unlock_failure_after_success_is_reported():
    connection = FakeConnection(fail_on="unlock")

    with pytest.raises(OSError, match="unlock failed"):
        with migration_lock(connection):
            pass


def test_non_postgres_migration_does_not_acquire_advisory_lock():
    connection = FakeConnection(dialect="sqlite")

    with migration_lock(connection):
        connection.operations.append(("migration", None))

    assert connection.operations == [("migration", None)]


def test_lock_acquisition_failure_does_not_enter_or_attempt_unlock():
    connection = FakeConnection(fail_on="lock")
    entered = []

    with pytest.raises(OSError, match="lock failed"):
        with migration_lock(connection):
            entered.append(True)

    assert entered == []
    assert [operation for operation, _ in connection.operations] == ["lock"]
