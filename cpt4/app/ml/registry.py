from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import nibabel as nib

from .downloader import matches_checksum, read_manifest
from .light_ml.pipeline import LightML


class Segmenter(Protocol):
    description: str

    def predict(self, image: nib.Nifti1Image) -> nib.Nifti1Image:
        """Вернуть бинарную маску в исходной сетке КТ."""
        ...


MODELS: dict[str, Callable[[Path], Segmenter]] = {
    "light_ml": LightML,
}


@dataclass(frozen=True)
class LoadedModel:
    version: str
    segmenter: Segmenter


def load_models(root: Path) -> dict[str, LoadedModel]:
    specs = read_manifest()
    models = {}
    for name, factory in MODELS.items():
        spec = specs[name]
        directory = root / name / spec.version
        # При отдельном перезапуске API загрузчик может не запускаться.
        for filename, checksum in spec.files.items():
            if not matches_checksum(directory / filename, checksum):
                raise RuntimeError(f"Проверьте веса {name} {spec.version}: {filename}")
        models[name] = LoadedModel(spec.version, factory(directory))
    return models
