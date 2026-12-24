import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse
from sqlalchemy import create_engine, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from .auth import AuthSettings, require_token
from .auth import router as auth_router
from .database import Prediction, database_url, get_session
from .ml.registry import MODELS, load_models
from .scan import InvalidScan
from .schemas import (
    Error,
    Health,
    HistoryFilters,
    HistoryPage,
    ModelInfo,
    PredictionSummary,
    ServiceInfo,
    ServiceStats,
)
from .service import PredictionService, get_history, get_stats


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.auth = AuthSettings.from_env()
    models = load_models(Path(os.environ["MODELS_DIR"]))
    app.state.service = PredictionService(models, Path(os.environ["MASKS_DIR"]))
    engine = create_engine(database_url(), pool_pre_ping=True)
    app.state.engine = engine
    try:
        yield
    finally:
        engine.dispose()


app = FastAPI(
    title="Сегментация опухолей печени",
    description=(
        "Учебный сервис для 3D КТ. Введите логин и пароль команды через Authorize "
        "или получите JWT в /token и передайте его в заголовке Authorization: Bearer <token>."
    ),
    lifespan=lifespan,
)
app.include_router(auth_router)
protected = APIRouter(dependencies=[Depends(require_token)], responses={401: {"model": Error}})
Database = Annotated[Session, Depends(get_session)]


@app.get("/models", summary="Модели, доступные для обработки КТ")
def available_models(request: Request) -> list[ModelInfo]:
    service: PredictionService = request.app.state.service
    return [
        ModelInfo(name=name, version=model.version, description=model.segmenter.description)
        for name, model in service.models.items()
    ]


@app.get("/info", summary="Назначение сервиса и доступные модели")
def info(request: Request) -> ServiceInfo:
    return ServiceInfo(
        purpose="Сегментация опухолей печени на КТ. Учебный прототип.",
        models=available_models(request),
        input_format="Трёхмерная КТ в формате NIfTI-1 (.nii.gz), значения в HU, шаг в мм.",
        output_format="JSON со сводкой и ссылкой на бинарную маску .nii.gz в исходной сетке КТ.",
    )


@app.get("/health", summary="Готовность моделей и базы данных", responses={503: {"model": Error}})
def health(session: Database) -> Health:
    try:
        session.execute(select(1))
    except SQLAlchemyError as error:
        raise HTTPException(503, "База данных недоступна") from error
    return Health()


@app.get("/stats", summary="Число успешных предсказаний и квантили времени инференса")
def stats(session: Database) -> ServiceStats:
    return get_stats(session)


@protected.post(
    "/forward", status_code=201, summary="Обработать КТ", responses={400: {"model": Error}}
)
def forward(
    request: Request,
    session: Database,
    file: Annotated[UploadFile, File(description="Трёхмерная КТ в формате .nii.gz")],
    model: Annotated[
        str, Form(description="Имя модели из /models", json_schema_extra={"enum": list(MODELS)})
    ],
) -> PredictionSummary:
    if not file.filename or not file.filename.lower().endswith(".nii.gz"):
        raise HTTPException(400, "Загрузите файл .nii.gz")
    service: PredictionService = request.app.state.service
    if model not in service.models:
        raise HTTPException(400, "Неизвестная модель. Доступные модели перечислены в /models")
    try:
        result = service.predict(file.file, model, session)
    except InvalidScan as error:
        raise HTTPException(400, str(error)) from error
    return PredictionSummary.model_validate(result)


@protected.get("/history", summary="История предсказаний команды, начиная с последнего")
def history(session: Database, filters: Annotated[HistoryFilters, Query()]) -> HistoryPage:
    return get_history(session, filters)


@protected.delete(
    "/history/{prediction_id}",
    status_code=204,
    summary="Удалить предсказание вместе с маской",
    responses={404: {"model": Error}},
)
def delete_prediction(prediction_id: UUID, request: Request, session: Database) -> Response:
    service: PredictionService = request.app.state.service
    if not service.delete_predictions(session, prediction_id):
        raise HTTPException(404, "Предсказание не найдено")
    return Response(status_code=204)


@protected.delete(
    "/history",
    status_code=204,
    summary="Удалить всю историю команды и все её маски",
    responses={400: {"model": Error}},
)
def clear_history(request: Request, session: Database) -> Response:
    if request.query_params:
        raise HTTPException(400, "Полная очистка истории не принимает фильтры")
    service: PredictionService = request.app.state.service
    service.delete_predictions(session)
    return Response(status_code=204)


@protected.get(
    "/history/{prediction_id}/mask",
    summary="Скачать маску NIfTI-1 (0 — фон, 1 — опухоль)",
    response_class=FileResponse,
    responses={
        200: {"content": {"application/gzip": {"schema": {"type": "string", "format": "binary"}}}},
        404: {"model": Error},
    },
)
def download_mask(prediction_id: UUID, request: Request, session: Database) -> FileResponse:
    service: PredictionService = request.app.state.service
    path = service.mask_path(prediction_id)
    if session.get(Prediction, prediction_id) is None or not path.is_file():
        raise HTTPException(404, "Маска не найдена")
    return FileResponse(path, filename=path.name, media_type="application/gzip")


app.include_router(protected)
