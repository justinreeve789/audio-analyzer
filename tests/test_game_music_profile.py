"""QuestLab's gate: instrumental only, and the intensity score."""

import json

import numpy as np
import pytest

from audio_analyzer import dsp, judge
from audio_analyzer.profiles import game_music
from conftest import SR, render


def music(make_tags, windows=12, **classes):
    """Tagger output for music: the model is sure it is music unless told otherwise."""
    classes.setdefault("Music", 0.8)
    return make_tags(windows, **classes)


def run(make_numbers, tags, thresholds=None, **measurements):
    return judge.judge(make_numbers(tags, **measurements), "game_music", thresholds)


# --- instrumental only ---------------------------------------------------------------

def test_calm_instrumental_is_accepted(make_tags, make_numbers):
    result = run(make_numbers, music(make_tags, Piano=0.5))
    assert result["verdict"] == "accept"
    assert result["reasons"] == []
    assert result["classification"]["instrumental"] is True
    assert result["intensity"]["band"] == "calm"


@pytest.mark.parametrize("classes", [
    {"Singing": 0.2},
    {"Female_singing": 0.2},
    {"Choir": 0.15},        # wordless voices count
    {"Humming": 0.15},
    {"Chant": 0.15},
    {"Opera": 0.15},
])
def test_any_voice_is_rejected(make_tags, make_numbers, classes):
    result = run(make_numbers, music(make_tags, Piano=0.5, **classes))
    assert result["verdict"] == "reject"
    assert result["classification"]["instrumental"] is False
    assert "vocals" in result["reasons"][0]


def test_borderline_vocals_are_rejected_not_held(make_tags, make_numbers):
    # 0.09 sits in piano-radio's "review" band; here there is no review.
    result = run(make_numbers, music(make_tags, Piano=0.5, Singing=0.09))
    assert result["verdict"] == "reject"


def test_faint_voice_below_the_line_is_accepted(make_tags, make_numbers):
    assert run(make_numbers, music(make_tags, Piano=0.5, Singing=0.05))["verdict"] == "accept"


def test_a_single_sung_window_is_rejected(make_tags, make_numbers):
    singing = np.full(24, 0.001)
    singing[7] = 0.2
    result = run(make_numbers, music(make_tags, 24, Piano=0.5, Singing=singing))
    assert result["verdict"] == "reject"
    assert "brief vocals" in result["reasons"][0]


def test_speech_is_rejected(make_tags, make_numbers):
    result = run(make_numbers, music(make_tags, Speech=0.3))
    assert result["verdict"] == "reject"
    assert "speech" in result["reasons"][0]


def test_something_that_is_not_music_is_rejected(make_tags, make_numbers):
    result = run(make_numbers, make_tags(12, Rain=0.8))
    assert result["verdict"] == "reject"
    assert "not clearly music" in result["reasons"][0]


def test_every_reason_is_listed(make_tags, make_numbers):
    result = run(make_numbers, make_tags(12, Singing=0.3, Speech=0.4))
    assert len(result["reasons"]) == 3  # vocals, speech, not music


# --- intensity -----------------------------------------------------------------------

def loud(**override):
    base = dict(loudness=-14.0, dynamic_range_db=10.0, tempo=120.0, tempo_confidence=0.5,
                brightness_hz=2500.0, note_density=5.0)
    base.update(override)
    return base


def test_busy_loud_driven_music_is_intense_but_still_accepted(make_tags, make_numbers):
    drums = np.array([0.6, 0.0] * 6)  # drums in half the windows
    tags = music(make_tags, Drum_kit=drums, Exciting_music=0.3)
    result = run(make_numbers, tags, **loud())
    assert result["intensity"]["band"] == "intense"
    assert 0.48 <= result["intensity"]["score"] < 0.80
    assert result["verdict"] == "accept"  # the caller picks bands; only the extreme is refused


def test_the_extreme_is_rejected(make_tags, make_numbers):
    tags = music(make_tags, Drum_kit=0.8, Scary_music=0.6)
    result = run(make_numbers, tags, loudness=-8.0, dynamic_range_db=20.0, tempo=170.0,
                 brightness_hz=4500.0, note_density=9.0)
    assert result["intensity"]["score"] >= 0.80
    assert result["verdict"] == "reject"
    assert "too intense" in result["reasons"][-1]


def test_a_quiet_slow_track_is_calm(make_tags, make_numbers):
    result = run(make_numbers, music(make_tags, Piano=0.5), loudness=-27.0, tempo=70.0,
                 note_density=1.0, brightness_hz=900.0, dynamic_range_db=3.0)
    assert result["intensity"]["band"] == "calm"
    assert result["intensity"]["score"] < 0.15


def test_without_a_clear_pulse_tempo_is_neutral(make_tags, make_numbers):
    slow = run(make_numbers, music(make_tags), tempo=60.0, tempo_confidence=0.05)
    fast = run(make_numbers, music(make_tags), tempo=170.0, tempo_confidence=0.05)
    assert slow["intensity"]["parts"]["tempo"] == fast["intensity"]["parts"]["tempo"]


def test_louder_is_more_intense_and_the_parts_add_up(make_tags, make_numbers):
    soft = run(make_numbers, music(make_tags), loudness=-26.0)
    hard = run(make_numbers, music(make_tags), loudness=-12.0)
    assert hard["intensity"]["score"] > soft["intensity"]["score"]
    weights = game_music.DEFAULTS["weights"]
    parts = soft["intensity"]["parts"]
    assert soft["intensity"]["score"] == pytest.approx(sum(parts[k] * weights[k] for k in parts), abs=1e-3)


def test_real_measurements_order_a_lullaby_below_a_march():
    """Measured by dsp from synthesised audio, not hand-written numbers."""
    def measure(mono):
        return dsp.analyze(np.stack([mono, mono], axis=1), mono, SR)["measurements"]

    lullaby, march = render(66, 4, 16) * 0.05, render(150, 4, 48)
    quiet, busy = measure(lullaby), measure(march)
    assert quiet["loudness"] < busy["loudness"] - 10
    assert busy["tempo"] > quiet["tempo"]


def test_weights_can_be_overridden_and_need_not_add_up(make_tags, make_numbers):
    only_loudness = {"loudness": 5.0, "dynamics": 0, "tempo": 0, "brightness": 0, "density": 0,
                     "percussion": 0, "mood": 0}
    result = run(make_numbers, music(make_tags), {"weights": only_loudness}, loudness=-20.0)
    assert result["intensity"]["score"] == pytest.approx(0.5, abs=1e-3)  # (-20 + 30) / 20


def test_cutoffs_can_be_moved(make_tags, make_numbers):
    tags = music(make_tags, Piano=0.5)
    assert run(make_numbers, tags)["intensity"]["band"] == "calm"
    assert run(make_numbers, tags, {"band_calm": 0.05})["intensity"]["band"] == "moderate"


# --- mood ----------------------------------------------------------------------------

@pytest.mark.parametrize("classes, expected", [
    ({"Sad_music": 0.3}, "sad"),
    ({"Tender_music": 0.3}, "tender"),
    ({"Happy_music": 0.3}, "joyful"),
    ({"Scary_music": 0.3}, "tense"),
    ({"Angry_music": 0.3}, "tense"),
    ({"Exciting_music": 0.3}, "tense"),
])
def test_mood_from_the_models_mood_classes(make_tags, make_numbers, classes, expected):
    assert run(make_numbers, music(make_tags, **classes))["intensity"]["mood"] == expected


def test_a_quiet_minor_track_is_mysterious_and_a_quiet_major_one_calm(make_tags, make_numbers):
    assert run(make_numbers, music(make_tags), mode=0)["intensity"]["mood"] == "mysterious"
    assert run(make_numbers, music(make_tags), mode=1)["intensity"]["mood"] == "calm"


# --- the result ----------------------------------------------------------------------

def test_result_is_plain_json_and_has_the_expected_blocks(make_tags, make_numbers):
    result = run(make_numbers, music(make_tags, Piano=0.5))
    json.dumps(result)
    assert set(result) >= {"profile", "verdict", "reasons", "classification", "intensity", "features", "extended"}
    assert set(result["intensity"]) == {"score", "band", "mood", "parts"}
    assert 0.0 <= result["features"]["energy"] <= 1.0
