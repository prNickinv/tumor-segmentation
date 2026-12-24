import gzip
import secrets
from uuid import uuid4

import nibabel as nib
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from app import main
from app.ml.registry import LoadedModel


@pytest.fixture
def client(tmp_path, monkeypatch):
    password = secrets.token_hex(16)
    monkeypatch.setenv("API_USERNAME", "team")
    monkeypatch.setenv("API_PASSWORD", password)
    monkeypatch.setenv("JWT_SECRET", secrets.token_hex(32))
    monkeypatch.setenv("MASKS_DIR", str(tmp_path / "masks"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))

    sqlite_url = f"sqlite:///{tmp_path}/test.db"
    monkeypatch.setattr(main, "database_url", lambda: sqlite_url)
    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", sqlite_url)
    command.upgrade(config, "head")

    class FakeSegmenter:
        description = "Тестовая модель"

        def __init__(self, threshold):
            self.threshold = threshold

        def predict(self, image):
            mask = (image.get_fdata() > self.threshold).astype(np.uint8)
            return nib.Nifti1Image(mask, image.affine)

    models = {
        "light_ml": LoadedModel("1.0.0", FakeSegmenter(0)),
        "other": LoadedModel("2.0.0", FakeSegmenter(200)),
    }
    monkeypatch.setattr(main, "load_models", lambda path: models)
    with TestClient(main.app) as api:
        token = api.post("/token", data={"username": "team", "password": password})
        api.headers["Authorization"] = "Bearer " + token.json()["access_token"]
        yield api


def test_access(client):
    del client.headers["Authorization"]
    models = client.get("/models").json()
    versions = {m["name"]: m["version"] for m in models}
    assert versions == {"light_ml": "1.0.0", "other": "2.0.0"}
    assert client.get("/info").json()["models"] == models
    assert client.get("/health").status_code == 200
    assert client.get("/stats").json() == {"calls": 0, "p50_ms": None, "p95_ms": None}
    assert client.get("/history").status_code == 401
    assert client.delete(f"/history/{uuid4()}").status_code == 401
    assert client.delete("/history").status_code == 401


def test_invalid_upload(client):
    files = {"file": ("bad.nii.gz", gzip.compress(b"not a CT"))}
    assert client.post("/forward", files=files).status_code == 422
    assert client.post("/forward", data={"model": "light_ml"}).status_code == 422
    unknown = client.post("/forward", files=files, data={"model": "missing"})
    assert unknown.status_code == 400 and "/models" in unknown.json()["detail"]
    assert client.post("/forward", files=files, data={"model": "light_ml"}).status_code == 400
    assert client.get("/history").json()["total"] == 0


@pytest.fixture
def image():
    data = np.zeros((12, 14, 16), dtype=np.int16)
    data[2:4, 3:6, 5:9] = 100
    return nib.Nifti1Image(data, np.diag([-1, 2, 3, 1]))


def predict(client, image, model):
    files = {"file": ("ct.nii.gz", gzip.compress(image.to_bytes()))}
    response = client.post("/forward", files=files, data={"model": model})
    assert response.status_code == 201
    return response.json()


@pytest.mark.parametrize(
    "model, version, voxels", [("light_ml", "1.0.0", 24), ("other", "2.0.0", 0)]
)
def test_prediction(client, image, model, version, voxels):
    result = predict(client, image, model)
    assert result["model"] == model
    assert result["model_version"] == version
    assert result["tumor_voxels"] == voxels
    assert result["volume_cm3"] == pytest.approx(voxels * 0.006)
    assert result["inference_ms"] >= 0
    assert client.get("/history").json() == {
        "total": 1,
        "limit": 20,
        "offset": 0,
        "items": [result],
    }

    download = client.get(result["mask_url"])
    mask = nib.Nifti1Image.from_bytes(gzip.decompress(download.content))
    np.testing.assert_array_equal(mask.affine, image.affine)
    expected = image.get_fdata() > 0 if voxels else np.zeros(image.shape)
    np.testing.assert_array_equal(mask.get_fdata(), expected)


def test_history(client, image):
    first = predict(client, image, "light_ml")
    second = predict(client, image, "other")
    history = client.get("/history").json()["items"]
    page = client.get("/history?limit=1&offset=1").json()
    assert page == {"total": 2, "limit": 1, "offset": 1, "items": history[1:]}
    assert client.get("/history?limit=0").status_code == 422
    assert client.get("/history?date_from=2026-03-10&date_to=2026-03-01").status_code == 422

    day = first["created_at"][:10]
    params = {"model": "light_ml", "date_from": day, "date_to": day}
    filtered = client.get("/history", params=params).json()
    assert filtered["total"] == 1 and filtered["items"] == [first]
    assert client.get("/history?model_version=2.0.0").json()["items"] == [second]
    assert client.get("/history?date_to=2000-01-01").json()["total"] == 0
    assert client.get("/history?date_from=2100-01-01").json()["total"] == 0


def test_delete_history(client, image, tmp_path):
    first = predict(client, image, "light_ml")
    second = predict(client, image, "other")
    masks = tmp_path / "masks"
    url = f"/history/{first['id']}"
    assert client.delete(url).status_code == 204
    assert client.delete(url).status_code == 404
    assert not (masks / f"{first['id']}.nii.gz").exists()
    assert client.get("/history").json()["items"] == [second]
    assert client.get(second["mask_url"]).status_code == 200

    assert client.delete("/history?model=light_ml").status_code == 400
    assert client.get("/history").json()["total"] == 1
    assert client.delete("/history").status_code == 204
    assert client.get("/history").json()["total"] == 0
    assert not list(masks.glob("*.nii.gz"))


def test_stats(client, image):
    predict(client, image, "light_ml")
    predict(client, image, "other")
    stats = client.get("/stats").json()
    assert stats["calls"] == 2
    assert stats["p50_ms"] >= 0
    assert stats["p95_ms"] >= stats["p50_ms"]

    first = client.get("/history").json()["items"][0]
    assert client.delete(f"/history/{first['id']}").status_code == 204
    assert client.get("/stats").json()["calls"] == 1
