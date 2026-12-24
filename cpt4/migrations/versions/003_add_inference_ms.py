"""Сохранить время инференса каждого предсказания."""

import sqlalchemy as sa
from alembic import op

revision = "003"
down_revision = "002"


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    columns = {column["name"] for column in inspector.get_columns("predictions")}
    if "inference_ms" not in columns:
        op.add_column("predictions", sa.Column("inference_ms", sa.Float(), nullable=True))


def downgrade() -> None:
    op.drop_column("predictions", "inference_ms")
