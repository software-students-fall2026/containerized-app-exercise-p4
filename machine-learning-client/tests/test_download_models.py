"""Check model downloads without accessing the network."""

import hashlib
from io import BytesIO
from unittest.mock import Mock

import cv2
import pytest

import download_models


@pytest.mark.parametrize("cached", [None, b"old model", b"model weights"])
def test_download_and_cache(tmp_path, monkeypatch, cached):
    """Download missing or changed weights and reuse a verified copy."""
    weights = b"model weights"
    expected_hash = hashlib.sha256(weights).hexdigest()
    path = tmp_path / "model.onnx"
    if cached is not None:
        path.write_bytes(cached)
    request = Mock(return_value=BytesIO(weights))
    monkeypatch.setattr(download_models, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(download_models, "urlopen", request)

    download_models.download_model("test", "model.onnx", expected_hash)

    assert path.read_bytes() == weights
    assert request.call_count == (0 if cached == weights else 1)


def test_bad_download(tmp_path, monkeypatch):
    """Do not save a download that fails its checksum."""
    monkeypatch.setattr(download_models, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(download_models, "urlopen", Mock(return_value=BytesIO(b"bad")))
    with pytest.raises(ValueError, match="checksum"):
        download_models.download_model("test", "model.onnx", "wrong hash")
    assert not (tmp_path / "model.onnx").exists()


def test_prepare_models(monkeypatch):
    """Download both models and check that OpenCV can read them."""
    download = Mock()
    monkeypatch.setattr(download_models, "download_model", download)
    monkeypatch.setattr(cv2.FaceDetectorYN, "create", Mock())
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", Mock())

    download_models.main()

    assert download.call_count == 2
    assert download.call_args_list[0].args == download_models.MODELS[0]
    assert download.call_args_list[1].args == download_models.MODELS[1]
