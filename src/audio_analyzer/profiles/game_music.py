"""QuestLab's gate for background music: instrumental only, and how intense is it?

verdict: "accept"  instrumental music; `intensity.band` says how calm it is
         "reject"  vocals or speech of any kind, not music, or far too intense

There is no "review": a borderline track is left out, not held. A few good tracks lost in a
large catalogue cost little, and a voice in a lesson costs a lot. Wordless voices (choir,
humming, chant) count as vocals.

The intensity score is a weighted sum of seven readings, each mapped to 0-1. The weights and
ramps below are a starting point, not a fit: tune them against tracks someone has labelled
calm / moderate / intense (the README says how). `judge` can re-score stored numbers with
different weights or cut-offs without listening again.
"""

from __future__ import annotations

import numpy as np

DEFAULTS = {
    # Voices. Sustained scores compare against the first of each pair; a single loud window
    # compares against the "peak" one. Instrumental music scores under 0.05 for vocals.
    "vocals_reject": 0.08,
    "vocals_peak_reject": 0.15,
    "speech_reject": 0.10,
    "speech_peak_reject": 0.30,
    # Mean "Music" score below this means a sound effect or a recording, not music.
    "music_min": 0.20,
    # Intensity cut-offs (0-1). Never the top of the scale. Set by looking at 19 real Freesound
    # tracks: quiet piano and pads scored 0.11-0.17, a dubstep loop 0.51, a suspense cue 0.52.
    # Everything between is poorly separated until someone labels tracks (see the README).
    "band_calm": 0.35,
    "band_moderate": 0.48,
    "intensity_reject": 0.80,
    # How much each reading counts. They are scaled to add up to one, so a partial override
    # (for example {"percussion": 0.3}) works.
    "weights": {
        "loudness": 0.25,    # integrated loudness
        "dynamics": 0.10,    # how far the level swings
        "tempo": 0.12,       # fast reads as urgent (only when the pulse is clear)
        "brightness": 0.12,  # spectral centroid
        "density": 0.12,     # notes per second
        "percussion": 0.14,  # share of the track with drums or hit percussion
        "mood": 0.15,        # the model's Scary / Angry / Exciting music classes
    },
}


def segment_threshold(t: dict) -> float:
    return t["vocals_reject"]


def _ramp(x: float, low: float, high: float) -> float:
    return float(np.clip((x - low) / (high - low), 0.0, 1.0))


def intensity(summary: dict, measurements: dict, t: dict) -> dict:
    """The intensity score (0-1), its band and the readings it was made from."""
    hints = summary["hints_peak"]
    tense = max(hints["scary"], hints["angry"], 0.8 * hints["exciting"])
    pulse_clear = measurements["tempo_confidence"] >= 0.15

    parts = {
        # -30 LUFS is a quiet pad, -10 is a loud master.
        "loudness": _ramp(measurements["loudness"], -30.0, -10.0),
        "dynamics": _ramp(measurements["dynamic_range_db"], 2.0, 18.0),
        # Without a clear pulse the tempo figure means little: use a mild middle value.
        "tempo": _ramp(measurements["tempo"], 70.0, 160.0) if pulse_clear else 0.35,
        "brightness": _ramp(measurements["brightness_hz"], 1000.0, 4000.0),
        "density": _ramp(measurements["note_density"], 1.0, 8.0),
        "percussion": _ramp(summary["percussion"], 0.0, 0.8),
        "mood": _ramp(tense, 0.02, 0.35),
    }

    weights = {**DEFAULTS["weights"], **(t.get("weights") or {})}
    total = sum(weights.values())
    score = sum(parts[k] * weights.get(k, 0.0) for k in parts) / total if total > 0 else 0.0
    score = round(float(score), 4)

    band = "calm" if score < t["band_calm"] else "moderate" if score < t["band_moderate"] else "intense"
    return {
        "score": score,
        "band": band,
        "mood": mood(summary, measurements, score, t),
        "parts": {k: round(v, 4) for k, v in parts.items()},
    }


def mood(summary: dict, measurements: dict, score: float, t: dict) -> str:
    """One word for the feel of the track. A rough rule of thumb, not a measurement."""
    hints = summary["hints_peak"]
    if max(hints["scary"], hints["angry"], 0.8 * hints["exciting"]) >= 0.15:
        return "tense"
    feelings = {"sad": hints["sad"], "tender": hints["tender"], "joyful": hints["happy"]}
    strongest = max(feelings, key=feelings.get)
    if feelings[strongest] >= 0.10:
        return strongest
    if measurements["mode"] == 0 and score < t["band_moderate"]:
        return "mysterious"
    return "calm" if score < t["band_calm"] else "neutral"


def evaluate(summary: dict, measurements: dict, features: dict, t: dict) -> dict:
    reasons: list[str] = []

    if summary["vocals"] >= t["vocals_reject"]:
        reasons.append(f"vocals detected ({summary['vocals']:.2f})")
    elif summary["vocals_peak"] >= t["vocals_peak_reject"]:
        reasons.append(f"brief vocals (peak {summary['vocals_peak']:.2f})")

    if summary["speech"] >= t["speech_reject"]:
        reasons.append(f"speech detected ({summary['speech']:.2f})")
    elif summary["speech_peak"] >= t["speech_peak_reject"]:
        reasons.append(f"brief speech (peak {summary['speech_peak']:.2f})")

    instrumental = not reasons

    if summary["music"] < t["music_min"]:
        reasons.append(f"not clearly music ({summary['music']:.2f})")

    result = intensity(summary, measurements, t)
    if result["score"] >= t["intensity_reject"]:
        reasons.append(f"too intense ({result['score']:.2f})")

    return {
        "verdict": "reject" if reasons else "accept",
        "reasons": reasons,
        "classification": {"instrumental": instrumental},
        "intensity": result,
    }
