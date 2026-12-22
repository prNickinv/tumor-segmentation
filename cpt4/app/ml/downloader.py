"""Загрузка версий моделей из GitHub Releases в общий том Docker."""

import hashlib
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from pydantic import BaseModel, TypeAdapter

MANIFEST = Path(__file__).resolve().parents[2] / "models.json"
RELEASES = "https://github.com/prNickinv/tumor-segmentation/releases/download"


class ModelSpec(BaseModel):
    version: str
    release: str
    files: dict[str, str]


def read_manifest() -> dict[str, ModelSpec]:
    return TypeAdapter(dict[str, ModelSpec]).validate_json(MANIFEST.read_bytes())


def matches_checksum(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == expected


def download_file(url: str, target: Path, checksum: str) -> None:
    # Частично скачанный файл не должен заменять рабочие веса.
    with TemporaryDirectory(dir=target.parent) as tmp:
        temp = Path(tmp) / target.name
        with urlopen(url, timeout=60) as response, temp.open("wb") as file:
            shutil.copyfileobj(response, file)
        if not matches_checksum(temp, checksum):
            raise ValueError(f"Не совпала контрольная сумма {target.name}")
        temp.replace(target)


def prepare_models(root: Path) -> None:
    for name, spec in read_manifest().items():
        directory = root / name / spec.version
        directory.mkdir(parents=True, exist_ok=True)
        for filename, checksum in spec.files.items():
            target = directory / filename
            if matches_checksum(target, checksum):
                print(f"Файл уже проверен: {target}")
                continue
            print(f"Скачиваю {filename} из {spec.release}")
            download_file(f"{RELEASES}/{spec.release}/{filename}", target, checksum)


if __name__ == "__main__":
    prepare_models(Path(os.environ["MODELS_DIR"]))
