"""From numbers to a verdict. No audio is involved, so this is fast and can be re-run on
stored numbers whenever a threshold or a profile changes."""

from __future__ import annotations

import numpy as np

from . import NUMBERS_SCHEMA, features, groups, profiles

# Measurements copied into the result's "extended" block: what Spotify's API never gave you.
EXTENDED = ["tempo_confidence", "tempo_stability", "time_signature_confidence", "key_name",
            "key_confidence", "dynamic_range_db", "peak_db", "tuning_cents", "note_density",
            "brightness_hz", "beat_strength"]

_REQUIRED = ["schema", "duration", "measurements", "window_times", "window_scores"]


class NumbersError(ValueError):
    """The numbers can't be judged (wrong schema, or incomplete)."""


def validate_numbers(numbers: dict) -> None:
    if not isinstance(numbers, dict):
        raise NumbersError("numbers must be an object")
    if numbers.get("schema") != NUMBERS_SCHEMA:
        raise NumbersError(f"numbers were made under schema {numbers.get('schema')!r}, "
                           f"this analyzer reads schema {NUMBERS_SCHEMA}: analyse the track again")
    missing = [k for k in _REQUIRED if k not in numbers]
    if missing:
        raise NumbersError("numbers are missing: " + ", ".join(missing))
    scores = numbers["window_scores"]
    windows = len(numbers["window_times"])
    for kind, names in (("groups", groups.GROUPS), ("hints", groups.HINTS)):
        for name in names:
            values = scores.get(kind, {}).get(name)
            if values is None or len(values) != windows:
                raise NumbersError(f"window_scores.{kind}.{name} is missing or the wrong length")


def summarize(numbers: dict, segment_threshold: float = 0.08) -> dict:
    """Track-level scores from the per-window ones: what is in the track, before any verdict."""
    g = {k: np.array(v, dtype=float) for k, v in numbers["window_scores"]["groups"].items()}
    h = {k: np.array(v, dtype=float) for k, v in numbers["window_scores"]["hints"].items()}
    times = [tuple(t) for t in numbers["window_times"]]

    return {
        "vocals": round(groups.sustained(g["vocals"]), 4),
        "vocals_peak": round(float(g["vocals"].max()), 4),
        "speech": round(groups.sustained(g["speech"]), 4),
        "speech_peak": round(float(g["speech"].max()), 4),
        "piano": round(float(g["piano"].mean()), 4),
        "other_instruments": round(float((g["other_instruments"] >= groups.WINDOW_PRESENCE).mean()), 4),
        "percussion": round(float((g["percussion"] >= groups.WINDOW_PRESENCE).mean()), 4),
        "instruments": dict(sorted(numbers.get("instrument_means", {}).items(), key=lambda kv: -kv[1])[:5]),
        "electronic": round(float(g["electronic"].mean()), 4),
        "audience": round(groups.sustained(g["audience"]), 4),
        "ambience": round(float(g["ambience"].mean()), 4),
        "music": round(float(g["music"].mean()), 4),
        "vocal_segments": groups.segments(g["vocals"], times, segment_threshold),
        "hints": {k: round(float(v.mean()), 4) for k, v in h.items()},
        # The strongest passages, for the mood classes that matter if they appear only briefly.
        "hints_peak": {k: round(groups.sustained(v), 4) for k, v in h.items()},
        "windows": len(times),
    }


def judge(numbers: dict, profile: str = "game_music", thresholds: dict | None = None) -> dict:
    """Judge one track's numbers under a profile.

    Returns {"profile", "verdict", "reasons", "classification", "features", "features_source",
    "extended", ...} plus whatever the profile adds ("intensity" for game_music).
    """
    chosen = profiles.get(profile)
    validate_numbers(numbers)

    unknown = sorted(set(thresholds or {}) - set(chosen.DEFAULTS))
    if unknown:
        raise NumbersError(f"unknown thresholds for profile '{profile}': {', '.join(unknown)}")
    t = {**chosen.DEFAULTS, **(thresholds or {})}

    measurements = numbers["measurements"]
    summary = summarize(numbers, chosen.segment_threshold(t))
    built = features.build(measurements, summary)
    outcome = chosen.evaluate(summary, measurements, built["features"], t)

    result = {
        "profile": profile,
        "verdict": outcome["verdict"],
        "reasons": outcome["reasons"],
        "classification": {**summary, **outcome.get("classification", {})},
        "features": built["features"],
        "features_source": built["features_source"],
        "extended": {k: measurements[k] for k in EXTENDED if k in measurements},
    }
    if "intensity" in outcome:
        result["intensity"] = outcome["intensity"]
    return result
