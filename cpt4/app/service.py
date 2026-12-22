from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import BinaryIO
from uuid import UUID, uuid4

import nibabel as nib
import numpy as np
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from .database import Prediction
from .ml.registry import LoadedModel
from .scan import read_scan
from .schemas import HistoryFilters, HistoryPage, PredictionSummary


def get_history(session: Session, filters: HistoryFilters) -> HistoryPage:
    query = select(Prediction)
    if filters.model is not None:
        query = query.where(Prediction.model == filters.model)
    if filters.model_version is not None:
        query = query.where(Prediction.model_version == filters.model_version)
    if filters.date_from is not None:
        query = query.where(Prediction.created_at >= filters.date_from)
    if filters.date_to is not None:
        query = query.where(Prediction.created_at <= filters.date_to)

    total = session.scalar(select(func.count()).select_from(query.subquery()))
    query = query.order_by(Prediction.created_at.desc(), Prediction.id.desc())
    rows = session.scalars(query.limit(filters.limit).offset(filters.offset))
    return HistoryPage(
        total=total or 0,
        limit=filters.limit,
        offset=filters.offset,
        items=[PredictionSummary.model_validate(row) for row in rows],
    )


class PredictionService:
    def __init__(self, models: dict[str, LoadedModel], masks_dir: Path):
        self.models = models
        self.masks_dir = masks_dir
        self.masks_dir.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()

    def mask_path(self, prediction_id: UUID) -> Path:
        return self.masks_dir / f"{prediction_id}.nii.gz"

    def delete_predictions(self, session: Session, prediction_id: UUID | None = None) -> int:
        query = delete(Prediction)
        if prediction_id is not None:
            query = query.where(Prediction.id == prediction_id)

        # Удаляем файлы только после фиксации транзакции. При откате возвращаем их на место.
        with TemporaryDirectory(dir=self.masks_dir) as tmp:
            try:
                with session.begin():
                    ids = session.scalars(query.returning(Prediction.id)).all()
                    for item_id in ids:
                        path = self.mask_path(item_id)
                        if path.is_file():
                            path.rename(Path(tmp) / path.name)
            except Exception:
                for path in Path(tmp).iterdir():
                    path.rename(self.masks_dir / path.name)
                raise
        return len(ids)

    def predict(self, file: BinaryIO, model: str, session: Session) -> Prediction:
        selected = self.models[model]
        # Большие 3D-снимки обрабатываем по одному, чтобы не переполнять память.
        with self.lock:
            image = read_scan(file)
            mask = selected.segmenter.predict(image)
            voxels = int(np.count_nonzero(mask.dataobj))
            voxel_mm3 = float(np.prod(image.header.get_zooms(), dtype=float))
            prediction = Prediction(
                id=uuid4(),
                model=model,
                model_version=selected.version,
                tumor_voxels=voxels,
                volume_cm3=voxels * voxel_mm3 / 1000,
            )
            path = self.mask_path(prediction.id)
            try:
                nib.save(mask, path)
                session.add(prediction)
                session.commit()
            except Exception:
                path.unlink(missing_ok=True)
                raise
            return prediction
