import numpy as np
import pytest

from conftest import SR, render
from audio_analyzer import dsp


def analyze(mono):
    return dsp.analyze(np.stack([mono, mono], axis=1), mono, SR)["measurements"]


@pytest.mark.parametrize("bpm", [72, 96, 120, 144])
def test_tempo_is_within_two_percent(bpm):
    measured = analyze(render(bpm, 4, 24))
    assert measured["tempo"] == pytest.approx(bpm, rel=0.02)
    assert measured["tempo_confidence"] > 0.5


@pytest.mark.parametrize("tonic, minor, expected", [
    (60, False, (0, 1)),   # C major
    (57, True, (9, 0)),    # A minor
    (63, False, (3, 1)),   # E-flat major
    (54, True, (6, 0)),    # F-sharp minor
])
def test_key_and_mode(tonic, minor, expected):
    measured = analyze(render(100, 4, 24, tonic=tonic, minor=minor))
    assert (measured["key"], measured["mode"]) == expected


def test_key_name_uses_conventional_spelling():
    assert analyze(render(100, 4, 16, tonic=63))["key_name"] == "Eb major"


@pytest.mark.parametrize("beats_per_bar", [3, 4])
def test_time_signature(beats_per_bar):
    assert analyze(render(110, beats_per_bar, 32))["time_signature"] == beats_per_bar


def test_loudness_follows_level():
    loud = render(100, 4, 16)
    quiet = loud * 0.5  # -6.02 dB
    difference = analyze(loud)["loudness"] - analyze(quiet)["loudness"]
    assert difference == pytest.approx(6.02, abs=0.1)


def test_silence_does_not_crash():
    measured = analyze(np.zeros(SR * 5, dtype=np.float32))
    assert measured["loudness"] == -70.0
    assert measured["time_signature"] == 4


def test_vector_is_all_finite_numbers():
    mono = render(100, 4, 16)
    vector = dsp.analyze(np.stack([mono, mono], axis=1), mono, SR)["vector"]
    assert all(np.isfinite(v) for v in vector.values())
