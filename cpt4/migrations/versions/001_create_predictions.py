"""Создать историю предсказаний или сохранить таблицу из первой версии сервиса."""

import sqlalchemy as sa
from alembic import op

revision = "001"
down_revision = None


def upgrade() -> None:
    op.create_table(
        "predictions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("tumor_voxels", sa.Integer(), nullable=False),
        sa.Column("volume_cm3", sa.Float(), nullable=False),
        if_not_exists=True,
    )


def downgrade() -> None:
    op.drop_table("predictions")
