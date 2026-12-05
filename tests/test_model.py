"""Smoke test with the real tagging model. It downloads about 350 MB the first time, so it only
runs when asked:  AUDIO_ANALYZER_RUN_MODEL=1 pytest tests/test_model.py"""

import os

import pytest

from audio_analyzer import groups, tagger
from audio_analyzer.config import Settings
from audio_analyzer.engine import Engine
from conftest import render, write_wav

pytestmark = pytest.mark.skipif(os.environ.get("AUDIO_ANALYZER_RUN_MODEL") != "1",
                                reason="set AUDIO_ANALYZER_RUN_MODEL=1 to run with the real model")


def test_every_class_name_we_rely_on_exists_in_the_model():
    assert len(tagger.labels()) == 527
    assert groups.missing_labels(tagger.labels()) == []


def test_synthesised_piano_goes_through_the_real_model(tmp_path):
    path = tmp_path / "piano.wav"
    write_wav(path, render(90, 4, 24))
    result = Engine(Settings(preload=False)).analyze_file(str(path), "game_music")
    assert result["numbers"]["schema"] == 1
    assert len(result["numbers"]["window_times"]) >= 1
    assert result["classification"]["vocals"] < 0.08  # a synthesised piano has no voice
    assert 0.0 <= result["intensity"]["score"] <= 1.0
