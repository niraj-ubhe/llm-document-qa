"""Track the encoding used for stored extracted text.

Revision ID: 20261215_02
Revises: 20261215_01
Create Date: 2026-12-15
"""

from alembic import op
import sqlalchemy as sa

revision = "20261215_02"
down_revision = "20261215_01"
branch_labels = None
depends_on = None


def _has_encoding_version(bind) -> bool:
    inspector = sa.inspect(bind)
    if "documents" not in inspector.get_table_names():
        return False
    return any(
        column["name"] == "extracted_text_version"
        for column in inspector.get_columns("documents")
    )


def upgrade() -> None:
    bind = op.get_bind()
    if "documents" not in sa.inspect(bind).get_table_names():
        raise RuntimeError(
            "Cannot add extracted_text_version: documents does not exist. "
            "Initialize the application schema before upgrading this revision."
        )
    if _has_encoding_version(bind):
        return
    with op.batch_alter_table("documents") as batch_op:
        batch_op.add_column(
            sa.Column("extracted_text_version", sa.SmallInteger(), nullable=True)
        )


def downgrade() -> None:
    bind = op.get_bind()
    if not _has_encoding_version(bind):
        return
    with op.batch_alter_table("documents") as batch_op:
        batch_op.drop_column("extracted_text_version")
