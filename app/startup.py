"""Run database migrations before starting the FastAPI web process."""

import logging
import os
from pathlib import Path

import uvicorn
from alembic import command
from alembic.config import Config

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_migrations() -> None:
    """Upgrade to the repository head; raise on failure so serving never starts."""
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    command.upgrade(config, "head")


def start_server() -> None:
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
    )


def main() -> None:
    try:
        run_migrations()
    except Exception as error:
        # Do not stringify SQLAlchemy/provider exceptions: they can contain
        # connection details or parameter values. A nonzero exit blocks deploy.
        logger.error(
            "Database migration failed; API server was not started "
            "exception_type=%s",
            type(error).__name__,
        )
        raise SystemExit(1) from None
    start_server()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
