from datetime import UTC, date, datetime, time
from typing import Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator


class ModelInfo(BaseModel):
    name: str
    version: str
    description: str


class ServiceInfo(BaseModel):
    purpose: str
    models: list[ModelInfo]
    input_format: str
    output_format: str


class Health(BaseModel):
    status: Literal["ok"] = "ok"


class ServiceStats(BaseModel):
    calls: int = Field(description="Число успешных предсказаний в истории")
    p50_ms: float | None = Field(None, description="Медиана времени инференса в миллисекундах")
    p95_ms: float | None = Field(
        None, description="95-й процентиль времени инференса в миллисекундах"
    )


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class PredictionSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    created_at: datetime
    model: str
    model_version: str | None
    tumor_voxels: int = Field(description="Число вокселей маски на исходной сетке КТ")
    volume_cm3: float = Field(description="Объём выделенной моделью области в см³")
    inference_ms: float | None = Field(None, description="Время инференса в миллисекундах")

    @computed_field
    def mask_url(self) -> str:
        return f"/history/{self.id}/mask"


class HistoryFilters(BaseModel):
    model: str | None = None
    model_version: str | None = None
    date_from: datetime | None = Field(None, description="Начало периода, дата или время ISO 8601")
    date_to: datetime | None = Field(
        None, description="Конец периода включительно, дата или время ISO 8601"
    )
    limit: int = Field(20, ge=1, le=100)
    offset: int = Field(0, ge=0)

    @field_validator("date_to", mode="before")
    @classmethod
    def include_whole_day(cls, value: object) -> object:
        if isinstance(value, str) and len(value) == 10:
            return datetime.combine(date.fromisoformat(value), time.max, tzinfo=UTC)
        return value

    @field_validator("date_from", "date_to")
    @classmethod
    def as_utc(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def check_range(self) -> Self:
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from должна быть не позже date_to")
        return self


class HistoryPage(BaseModel):
    total: int = Field(description="Количество записей после фильтрации, до пагинации")
    limit: int
    offset: int
    items: list[PredictionSummary]


class Error(BaseModel):
    detail: str
