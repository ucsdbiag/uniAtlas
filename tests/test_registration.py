from pathlib import Path

import pytest

import uniatlas.registration
from uniatlas.registration import default_weights


def fake_model_zoo(content, error=None):
    """Writes the weights where unigradicon does, relative to the current folder."""
    calls = []

    def get_model(model):
        calls.append(model)
        path = Path("network_weights") / f"{model}1.0" / "Step_2_final.trch"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        if error:
            raise error

    return get_model, calls


def test_default_weights_are_downloaded_once_into_the_cache(tmp_path, monkeypatch):
    get_model, calls = fake_model_zoo(b"weights")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(uniatlas.registration, "get_model_from_model_zoo", get_model)
    monkeypatch.chdir(tmp_path)
    path = Path(default_weights("multigradicon"))
    assert path == tmp_path / "cache" / "uniatlas" / "network_weights" / "multigradicon1.0" / "Step_2_final.trch"
    assert path.read_bytes() == b"weights"
    assert default_weights("multigradicon") == str(path)
    assert calls == ["multigradicon"]
    assert Path.cwd() == tmp_path and sorted(p.name for p in tmp_path.iterdir()) == ["cache"]


def test_interrupted_download_leaves_no_weights(tmp_path, monkeypatch):
    get_model, _ = fake_model_zoo(b"half", OSError("connection lost"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(uniatlas.registration, "get_model_from_model_zoo", get_model)
    with pytest.raises(OSError):
        default_weights("unigradicon")
    assert list((tmp_path / "uniatlas" / "network_weights" / "unigradicon1.0").iterdir()) == []
