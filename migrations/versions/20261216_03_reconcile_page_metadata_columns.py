"""Reconcile missing nullable PDF page metadata columns.

Revision ID: 20261216_03
Revises: 20261215_02
Create Date: 2026-12-16
"""

from alembic import op
import sqlalchemy as sa

revision = "20261216_03"
down_revision = "20261215_02"
branch_labels = None
depends_on = None


def _has_column(bind, table_name: str, column_name: str) -> bool:
    inspector = sa.inspect(bind)
    if table_name not in inspector.get_table_names():
        return False
    return any(
        column["name"] == column_name
        for column in inspector.get_columns(table_name)
    )


def upgrade() -> None:
    bind = op.get_bind()
    existing_tables = set(sa.inspect(bind).get_table_names())
    for table_name in ("document_chunks", "documents"):
        if table_name not in existing_tables:
            raise RuntimeError(
                f"Cannot reconcile PDF metadata: {table_name} does not exist. "
                "Verify the target database before upgrading."
            )

    if not _has_column(bind, "document_chunks", "page_number"):
        with op.batch_alter_table("document_chunks") as batch_op:
            batch_op.add_column(sa.Column("page_number", sa.Integer(), nullable=True))
    if not _has_column(bind, "documents", "extracted_text_version"):
        with op.batch_alter_table("documents") as batch_op:
            batch_op.add_column(
                sa.Column("extracted_text_version", sa.SmallInteger(), nullable=True)
            )


def downgrade() -> None:
    # This reconciliation may have found columns that predated this revision.
    # Without a separate ownership marker, dropping either column risks data loss.
    # Keep the nullable metadata columns on downgrade; downgrade to earlier
    # revisions remains explicitly destructive and should be reviewed separately.
    pass
