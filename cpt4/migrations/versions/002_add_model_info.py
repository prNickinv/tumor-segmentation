"""Сохранить имя и версию модели для каждого предсказания."""

import sqlalchemy as sa
from alembic import op

revision = "002"
down_revision = "001"


def upgrade() -> None:
    # До Alembic сервис добавлял эти поля сам, поэтому часть баз уже обновлена.
    inspector = sa.inspect(op.get_bind())
    columns = {column["name"]: column for column in inspector.get_columns("predictions")}

    if "model" not in columns:
        op.add_column(
            "predictions",
            sa.Column("model", sa.String(), nullable=False, server_default="light_ml"),
        )
    # Только старые записи можно однозначно отнести к light_ml.
    if "model" not in columns or columns["model"].get("default") is not None:
        with op.batch_alter_table("predictions") as batch:
            batch.alter_column("model", server_default=None)

    if "model_version" not in columns:
        op.add_column("predictions", sa.Column("model_version", sa.String(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("predictions") as batch:
        batch.drop_column("model_version")
        batch.drop_column("model")
