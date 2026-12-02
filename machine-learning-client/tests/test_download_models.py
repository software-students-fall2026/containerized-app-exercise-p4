"""Check repeatable model preparation without downloading real model weights."""

import hashlib
from http.client import IncompleteRead
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, call
from urllib.error import URLError

import pytest

import download_models


FOLDER = "face_detection_yunet"
FILENAME = "face_detection_yunet_2023mar.onnx"
MODEL_BYTES = b"verified model weights for an isolated test"
MODEL_HASH = hashlib.sha256(MODEL_BYTES).hexdigest()


@pytest.fixture(name="model_dir")
def model_dir_fixture(tmp_path, monkeypatch):
    """Keep all model files temporary and block unexpected network access."""
    directory = tmp_path / "models"
    monkeypatch.setattr(download_models, "MODEL_DIR", directory)
    monkeypatch.setattr(
        download_models,
        "urlopen",
        Mock(side_effect=AssertionError("A test attempted an unexpected download")),
    )
    return directory


def test_verified_cache_does_not_request_or_replace_weights(model_dir, monkeypatch):
    """Repeated setup reuses bytes that already match the published checksum."""
    model_dir.mkdir()
    destination = model_dir / FILENAME
    destination.write_bytes(MODEL_BYTES)
    transport = Mock(side_effect=AssertionError("Verified weights need no download"))
    monkeypatch.setattr(download_models, "urlopen", transport)

    download_models.download_model(FOLDER, FILENAME, MODEL_HASH)

    transport.assert_not_called()
    assert destination.read_bytes() == MODEL_BYTES


@pytest.mark.parametrize("cached_bytes", [None, b"damaged cached model"])
def test_missing_or_damaged_cache_is_replaced_with_verified_weights(
    model_dir, monkeypatch, cached_bytes
):
    """A clean checkout and a corrupted cache both recover from a valid download."""
    destination = model_dir / FILENAME
    if cached_bytes is not None:
        model_dir.mkdir()
        destination.write_bytes(cached_bytes)
    transport = Mock(return_value=BytesIO(MODEL_BYTES))
    monkeypatch.setattr(download_models, "urlopen", transport)

    download_models.download_model(FOLDER, FILENAME, MODEL_HASH)

    transport.assert_called_once_with(
        f"{download_models.BASE_URL}/{FOLDER}/{FILENAME}", timeout=60
    )
    assert destination.read_bytes() == MODEL_BYTES
    assert sorted(path.name for path in model_dir.iterdir()) == [FILENAME]


@pytest.mark.parametrize("cached_bytes", [None, b"existing model to preserve"])
def test_checksum_failure_never_installs_download_or_overwrites_cache(
    model_dir, monkeypatch, cached_bytes
):
    """Reject a bad response, including an LFS pointer, before changing local files."""
    destination = model_dir / FILENAME
    if cached_bytes is not None:
        model_dir.mkdir()
        destination.write_bytes(cached_bytes)
    transport = Mock(
        return_value=BytesIO(b"version https://git-lfs.github.com/spec/v1")
    )
    monkeypatch.setattr(download_models, "urlopen", transport)

    with pytest.raises(ValueError, match="failed its checksum"):
        download_models.download_model(FOLDER, FILENAME, MODEL_HASH)

    if cached_bytes is None:
        assert not destination.exists()
    else:
        assert destination.read_bytes() == cached_bytes


@pytest.mark.parametrize("failure_stage", ["connect", "read"])
@pytest.mark.parametrize("cached_bytes", [None, b"existing damaged cache"])
def test_network_failures_leave_no_partial_replacement(
    model_dir, monkeypatch, failure_stage, cached_bytes
):
    """Connection and interrupted-read failures must leave the cache untouched."""
    destination = model_dir / FILENAME
    if cached_bytes is not None:
        model_dir.mkdir()
        destination.write_bytes(cached_bytes)

    if failure_stage == "connect":
        failure = URLError("network unavailable")
        transport = Mock(side_effect=failure)
    else:
        failure = IncompleteRead(b"partial model bytes", len(MODEL_BYTES))
        response = BytesIO(MODEL_BYTES)
        monkeypatch.setattr(response, "read", Mock(side_effect=failure))
        transport = Mock(return_value=response)
    monkeypatch.setattr(download_models, "urlopen", transport)

    with pytest.raises(type(failure)):
        download_models.download_model(FOLDER, FILENAME, MODEL_HASH)

    if cached_bytes is None:
        assert not destination.exists()
    else:
        assert destination.read_bytes() == cached_bytes


def test_check_models_loads_both_networks_from_the_configured_directory(
    model_dir, monkeypatch
):
    """Successful checksum preparation still requires both OpenCV parsers to load."""
    face_loader = Mock()
    expression_loader = Mock()
    monkeypatch.setattr(
        download_models.cv2,
        "FaceDetectorYN",
        SimpleNamespace(create=face_loader),
    )
    monkeypatch.setattr(download_models.cv2.dnn, "readNetFromONNX", expression_loader)

    download_models.check_models()

    face_loader.assert_called_once_with(
        str(model_dir / download_models.MODELS[0][1]), "", (320, 320)
    )
    expression_loader.assert_called_once_with(
        str(model_dir / download_models.MODELS[1][1])
    )


def test_main_downloads_both_models_before_checking_them(monkeypatch):
    """The command prepares both artifacts before declaring them loadable."""
    preparation = Mock()
    downloader = Mock()
    validator = Mock()
    preparation.attach_mock(downloader, "download")
    preparation.attach_mock(validator, "check")
    monkeypatch.setattr(download_models, "download_model", downloader)
    monkeypatch.setattr(download_models, "check_models", validator)

    download_models.main()

    assert preparation.mock_calls == [
        call.download(*download_models.MODELS[0]),
        call.download(*download_models.MODELS[1]),
        call.check(),
    ]


def test_main_stops_when_a_model_cannot_be_prepared(monkeypatch):
    """A failed download cannot be followed by a misleading successful check."""
    downloader = Mock(side_effect=ValueError("checksum mismatch"))
    validator = Mock()
    monkeypatch.setattr(download_models, "download_model", downloader)
    monkeypatch.setattr(download_models, "check_models", validator)

    with pytest.raises(ValueError, match="checksum mismatch"):
        download_models.main()

    downloader.assert_called_once_with(*download_models.MODELS[0])
    validator.assert_not_called()
