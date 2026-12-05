"""The twelve Spotify-compatible features, estimated from the measurements.

Five are measurements and come straight from dsp.py: tempo, key, mode, loudness and
time_signature. The other seven (danceability, energy, valence, acousticness,
instrumentalness, liveness, speechiness) are Spotify's own model outputs, each a 0-1 score
with no public definition. They are produced here with fixed formulas built from published
descriptions of each feature: right in direction, approximate in scale.

(piano-radio can also fit these to Spotify's scale from its own library, a "calibration".
That is not part of this service yet; see the README.)
"""

from __future__ import annotations

import numpy as np

PERCEPTUAL = ["danceability", "energy", "valence", "acousticness", "instrumentalness",
              "liveness", "speechiness"]


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _clip(x: float, low: float = 0.0, high: float = 1.0) -> float:
    return float(min(high, max(low, x)))


def estimate(measurements: dict, summary: dict) -> dict:
    """Formula-based estimates of the seven perceptual features."""
    loudness = measurements["loudness"]
    brightness = (measurements["brightness_hz"] - 1500.0) / 1500.0
    density = (measurements["note_density"] - 2.5) / 2.5

    # Energy tracks loudness most of all, then brightness and how busy the playing is.
    energy = _sigmoid(0.24 * (loudness + 13.0) + 0.8 * brightness + 0.5 * density)

    # Danceability: a clear, steady pulse at a moderate tempo.
    tempo_fit = float(np.exp(-((measurements["tempo"] - 118.0) / 45.0) ** 2))
    danceability = _clip(0.14 + 0.55 * measurements["tempo_confidence"] + 0.20 * tempo_fit
                         + 0.03 * min(measurements["beat_strength"], 5.0))

    # Valence: major, faster and brighter read as more positive; the tagger's mood classes help.
    hints = summary["hints"]
    valence = _sigmoid(-1.3 + 0.8 * measurements["mode"]
                       + 0.010 * (measurements["tempo"] - 100.0)
                       + 0.9 * brightness + 1.5 * (energy - 0.3)
                       + 6.0 * (hints["happy"] - hints["sad"]) - 2.0 * hints["tender"])

    acousticness = _clip(0.995 - 1.4 * summary["electronic"], 0.0, 0.995)
    instrumentalness = _clip(0.95 - 2.5 * summary["vocals"] - 1.0 * summary["speech"], 0.0, 0.95)
    liveness = _clip(0.09 + 0.9 * summary["audience"])
    speechiness = _clip(0.035 + 0.9 * summary["speech"], 0.0, 0.96)

    values = {
        "danceability": danceability, "energy": energy, "valence": valence,
        "acousticness": acousticness, "instrumentalness": instrumentalness,
        "liveness": liveness, "speechiness": speechiness,
    }
    return {k: round(v, 4) for k, v in values.items()}


def build(measurements: dict, summary: dict) -> dict:
    """The twelve features, as {"features": {...}, "features_source": "estimated"}."""
    features = estimate(measurements, summary)
    features.update({
        "tempo": round(measurements["tempo"], 2),
        "key": measurements["key"],
        "mode": measurements["mode"],
        "time_signature": measurements["time_signature"],
        "loudness": measurements["loudness"],
    })
    return {"features": features, "features_source": "estimated"}
