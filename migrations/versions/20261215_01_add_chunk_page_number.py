"""Add nullable PDF page metadata to document chunks.

Revision ID: 20261215_01
Revises:
Create Date: 2026-12-15
"""

from alembic import op
import sqlalchemy as sa

revision = "20261215_01"
down_revision = None
branch_labels = None
depends_on = None


def _has_page_number(bind) -> bool:
    inspector = sa.inspect(bind)
    if "document_chunks" not in inspector.get_table_names():
        return False
    return any(
        column["name"] == "page_number"
        for column in inspector.get_columns("document_chunks")
    )


def upgrade() -> None:
    bind = op.get_bind()
    if "document_chunks" not in sa.inspect(bind).get_table_names():
        raise RuntimeError(
            "Cannot add page_number: document_chunks does not exist. "
            "Initialize the application schema before upgrading this revision."
        )
    if _has_page_number(bind):
        return
    with op.batch_alter_table("document_chunks") as batch_op:
        batch_op.add_column(sa.Column("page_number", sa.Integer(), nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    if not _has_page_number(bind):
        return
    with op.batch_alter_table("document_chunks") as batch_op:
        batch_op.drop_column("page_number")
