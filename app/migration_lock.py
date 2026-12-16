"""Serialize PostgreSQL schema migrations across concurrently starting processes."""

from contextlib import contextmanager

from sqlalchemy import text

_LOCK_NAMESPACE = 1280067916
_LOCK_RESOURCE = 1296648775


def _execute_lock(connection, action: str) -> None:
    connection.execute(
        text(f"SELECT pg_advisory_{action}(:namespace, :resource)"),
        {"namespace": _LOCK_NAMESPACE, "resource": _LOCK_RESOURCE},
    )
    connection.commit()


@contextmanager
def migration_lock(connection):
    """Hold a session advisory lock for PostgreSQL; no-op for other dialects."""
    acquired = connection.dialect.name == "postgresql"
    if acquired:
        _execute_lock(connection, "lock")

    try:
        yield
    except BaseException:
        if acquired:
            try:
                _execute_lock(connection, "unlock")
            except Exception:
                # The outer connection context closes the session and releases
                # its advisory lock; preserve the original migration exception.
                pass
        raise
    else:
        if acquired:
            # On normal completion, surface an unlock failure. The outer
            # connection context still closes the session and releases the lock.
            _execute_lock(connection, "unlock")
