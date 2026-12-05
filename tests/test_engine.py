"""The whole path, with the real signal processing and a stand-in for the tagging model:
audio in, a verdict out, and the numbers it hands back judge to the same verdict."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from audio_analyzer import audio, tagger
from audio_analyzer.api import create_app
from audio_analyzer.config import Settings
from audio_analyzer.engine import Engine
from conftest import render, write_wav


@pytest.fixture
def fake_tagger(monkeypatch, labels):
    """A tagger that hears calm piano music, whatever it is given."""
    def tag(mono, sr, max_windows=None, batch_size=4):
        windows = len(tagger.window_starts(int(len(mono) * tagger.MODEL_SR / sr), max_windows))
        probabilities = np.full((windows, len(labels)), 0.001, dtype=np.float32)
        probabilities[:, labels.index("Piano")] = 0.6
        probabilities[:, labels.index("Music")] = 0.85
        return {"labels": labels, "probabilities": probabilities,
                "window_times": [(i * 10.24, (i + 1) * 10.24) for i in range(windows)]}

    monkeypatch.setattr(tagger, "tag", tag)
    monkeypatch.setattr(tagger, "model_id", lambda: "fake-model")
    monkeypatch.setattr(tagger, "labels", lambda: labels)


@pytest.fixture
def track(tmp_path):
    path = tmp_path / "track.wav"
    write_wav(path, render(100, 4, 24))
    return path


@pytest.fixture
def settings():
    return Settings(token="t" * 32, preload=False)


def test_a_file_is_listened_to_and_judged(fake_tagger, track, settings):
    result = Engine(settings).analyze_file(str(track), "game_music")
    assert result["verdict"] == "accept"
    assert result["intensity"]["band"] in ("calm", "moderate")
    assert result["analyzer_version"] and result["model"] == "fake-model"
    assert result["duration_ms"] > 5000 and result["truncated"] is False
    assert result["numbers"]["measurements"]["tempo"] == pytest.approx(100, rel=0.03)
    json.dumps(result)  # all plain JSON, so it can go over the wire


def test_the_numbers_it_hands_back_judge_to_the_same_answer(fake_tagger, track, settings):
    engine = Engine(settings)
    analysed = engine.analyze_file(str(track), "game_music")
    stored = json.loads(json.dumps(analysed["numbers"]))  # kept in a database column, read back later
    rejudged = engine.judge(stored, "game_music")
    for key in ("verdict", "reasons", "intensity", "features", "classification"):
        assert rejudged[key] == analysed[key]
    assert rejudged["numbers_version"] == analysed["analyzer_version"]


def test_the_same_audio_can_be_judged_for_piano_radio(fake_tagger, track, settings):
    result = Engine(settings).analyze_file(str(track), "piano")
    assert result["verdict"] == "accept" and result["classification"]["style"] == "solo"
    assert "intensity" not in result


def test_bytes_and_files_agree(fake_tagger, track, settings):
    engine = Engine(settings)
    a = engine.analyze_file(str(track), "game_music")
    b = engine.analyze_bytes(track.read_bytes(), "game_music")
    assert a["numbers"]["measurements"] == b["numbers"]["measurements"]


def test_a_bad_profile_fails_before_any_work(fake_tagger, settings, monkeypatch):
    monkeypatch.setattr(audio, "load_file", lambda *a: pytest.fail("audio was loaded"))
    with pytest.raises(Exception, match="unknown profile"):
        Engine(settings).analyze_file("whatever.wav", "karaoke")


def test_a_url_on_no_list_fails_before_any_download(fake_tagger, settings, monkeypatch):
    monkeypatch.setattr(audio, "download", lambda *a: pytest.fail("a download was attempted"))
    with pytest.raises(audio.HostNotAllowed):
        Engine(settings).analyze_url("https://example.com/a.mp3", "game_music")


def test_upload_through_the_http_service(fake_tagger, track, settings):
    with TestClient(create_app(settings)) as client:
        response = client.post("/v1/analyze/upload?profile=game_music",
                               headers={"Authorization": "Bearer " + "t" * 32}, content=track.read_bytes())
        assert response.status_code == 200
        body = response.json()
        assert body["verdict"] == "accept" and body["numbers"]["schema"] == 1

        again = client.post("/v1/judge", headers={"Authorization": "Bearer " + "t" * 32},
                            json={"numbers": body["numbers"], "profile": "game_music",
                                  "thresholds": {"band_calm": 0.01}})
        assert again.status_code == 200
        assert again.json()["intensity"]["band"] != "calm"  # the new cutoff, no audio involved


def test_garbage_upload_is_a_clean_422(fake_tagger, settings):
    with TestClient(create_app(settings)) as client:
        response = client.post("/v1/analyze/upload", headers={"Authorization": "Bearer " + "t" * 32},
                               content=b"definitely not audio" * 50)
    assert response.status_code == 422 and response.json()["code"] == "audio_error"
