import os
from collections.abc import Iterator
from datetime import datetime
from uuid import UUID

from fastapi import Request
from sqlalchemy import URL, DateTime, func
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    model: Mapped[str]
    model_version: Mapped[str | None]
    tumor_voxels: Mapped[int]
    volume_cm3: Mapped[float]
    inference_ms: Mapped[float | None]


def database_url() -> URL:
    return URL.create(
        "postgresql+psycopg",
        host="db",
        database="tumor",
        username="tumor",
        password=os.environ["POSTGRES_PASSWORD"],
    )


def get_session(request: Request) -> Iterator[Session]:
    with Session(request.app.state.engine, expire_on_commit=False) as session:
        yield session
