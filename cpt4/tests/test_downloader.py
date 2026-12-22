import hashlib

import pytest

from app.ml import downloader


def test_download_and_cache(tmp_path, monkeypatch):
    releases = tmp_path / "releases"
    source = releases / "demo-v1" / "weights.bin"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"weights")
    spec = downloader.ModelSpec(
        version="1",
        release="demo-v1",
        files={"weights.bin": hashlib.sha256(b"weights").hexdigest()},
    )
    monkeypatch.setattr(downloader, "RELEASES", releases.as_uri())
    monkeypatch.setattr(downloader, "read_manifest", lambda: {"demo": spec})

    cache = tmp_path / "models"
    target = cache / "demo" / "1" / "weights.bin"
    downloader.prepare_models(cache)
    assert target.read_bytes() == b"weights"

    # Исправный кеш работает без обращения к релизу.
    source.unlink()
    downloader.prepare_models(cache)

    target.write_bytes(b"damaged")
    source.write_bytes(b"wrong file")
    with pytest.raises(ValueError, match="контрольная сумма"):
        downloader.prepare_models(cache)
    assert target.read_bytes() == b"damaged"

    source.write_bytes(b"weights")
    downloader.prepare_models(cache)
    assert target.read_bytes() == b"weights"
