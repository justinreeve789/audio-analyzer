"""The expensive part: measure and tag one decoded track. Its output, the *numbers*, is what a
caller stores; `judge.judge` turns it into a verdict."""

from __future__ import annotations

import numpy as np

from . import NUMBERS_SCHEMA, __version__, dsp, groups, tagger
from .audio import Audio


def listen(sound: Audio, max_windows: int | None = None) -> dict:
    """Measure and tag `sound`. Plain JSON-able numbers, a few kilobytes."""
    measured = dsp.analyze(sound.stereo, sound.mono, sound.sr)
    tags = tagger.tag(sound.mono, sound.sr, max_windows=max_windows)

    return {
        "schema": NUMBERS_SCHEMA,
        "analyzer_version": __version__,
        "model": tagger.model_id(),
        "duration": round(sound.duration, 3),
        "truncated": sound.truncated,
        "measurements": _plain(measured["measurements"]),
        "window_times": [[round(a, 2), round(b, 2)] for a, b in tags["window_times"]],
        "window_scores": groups.window_scores(tags["probabilities"], tags["labels"]),
        "instrument_means": groups.instrument_means(tags["probabilities"], tags["labels"]),
    }


def _plain(values: dict) -> dict:
    """Numpy scalars to Python ones, so the numbers serialise."""
    out = {}
    for key, value in values.items():
        out[key] = value.item() if isinstance(value, np.generic) else value
    return out
