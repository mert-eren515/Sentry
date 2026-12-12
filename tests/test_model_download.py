"""The hand model download: verified, and never left half written."""
import hashlib
import io

import pytest

from sentry import hand_detector

GOOD = b"model bytes " * 1000


class Broken(io.BytesIO):
    """A response that drops the connection after the first chunk."""

    def read(self, size=-1):
        if self.tell() > 0:
            raise ConnectionResetError("connection dropped")
        return super().read(1024)


@pytest.fixture
def model(tmp_path, monkeypatch):
    path = tmp_path / "models" / "hand_landmarker.task"
    monkeypatch.setattr(hand_detector, "MODELS_DIR", path.parent)
    monkeypatch.setattr(hand_detector, "MODEL_PATH", path)
    monkeypatch.setattr(hand_detector, "MODEL_SHA256", hashlib.sha256(GOOD).hexdigest())
    calls = []

    def serve(body):
        def urlopen(url, timeout=None):
            calls.append((url, timeout))
            return body() if callable(body) else io.BytesIO(body)
        monkeypatch.setattr(hand_detector.urllib.request, "urlopen", urlopen)

    return path, serve, calls


def leftovers(path):
    return sorted(p.name for p in path.parent.iterdir() if p != path)


def test_downloads_verifies_and_moves_into_place(model):
    path, serve, calls = model
    serve(GOOD)
    hand_detector._ensure_model()
    assert path.read_bytes() == GOOD
    assert leftovers(path) == []
    assert calls[0][1] is not None, "download must have a timeout"


def test_a_corrupted_download_is_refused_and_not_kept(model):
    path, serve, _ = model
    serve(b"something else")
    with pytest.raises(RuntimeError, match="checksum"):
        hand_detector._ensure_model()
    assert not path.exists()
    assert leftovers(path) == []


def test_an_interrupted_download_leaves_nothing_behind(model):
    path, serve, _ = model
    serve(lambda: Broken(GOOD))
    with pytest.raises(ConnectionResetError):
        hand_detector._ensure_model()
    assert not path.exists()
    assert leftovers(path) == []


def test_a_good_model_on_disk_is_not_downloaded_again(model):
    path, serve, calls = model
    path.parent.mkdir()
    path.write_bytes(GOOD)
    serve(GOOD)
    hand_detector._ensure_model()
    assert calls == []


def test_a_damaged_model_on_disk_is_replaced(model, capsys):
    path, serve, calls = model
    path.parent.mkdir()
    path.write_bytes(GOOD[:100])          # what an old interrupted download left
    serve(GOOD)
    hand_detector._ensure_model()
    assert path.read_bytes() == GOOD
    assert len(calls) == 1
    assert "does not match its checksum" in capsys.readouterr().out


def test_the_pinned_checksum_matches_the_published_model():
    # Computed from a copy whose MD5 matches the one Google publishes for this
    # URL (15318430ea3851670fe9914116a9cfad, 7,819,105 bytes).
    assert hand_detector.MODEL_SHA256 == (
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1")
    assert "/float16/1/" in hand_detector.MODEL_URL
