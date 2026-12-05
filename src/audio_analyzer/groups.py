"""AudioSet class groups, and the per-window scores built from them.

The tagging model (see tagger.py) says, for each ten-second window of a track, how likely
each of AudioSet's 527 sound classes is. Everything the profiles decide is built from a
handful of *groups* of those classes: "is there singing", "is there a drum kit", and so on.

Class names must match AudioSet's exactly ("Singing bowl" and "Speech synthesizer" exist
too and are not what we mean). A name the model doesn't have is skipped quietly, so
`missing_labels` is checked by `doctor` and `/health`.
"""

from __future__ import annotations

import math

import numpy as np

GROUPS = {
    "vocals": [
        "Singing", "Male singing", "Female singing", "Child singing", "Synthetic singing",
        "Choir", "Chant", "Mantra", "Yodeling", "Humming", "Rapping", "Vocal music",
        "A capella", "Opera",
    ],
    "speech": [
        "Speech", "Male speech, man speaking", "Female speech, woman speaking",
        "Child speech, kid speaking", "Conversation", "Narration, monologue", "Whispering",
    ],
    # Digital pianos are sometimes heard as "Electric piano"; see PIANO_WEIGHTS.
    "piano": ["Piano", "Electric piano"],
    # Anything else carrying a part. Decides solo piano vs piano with other instruments.
    "other_instruments": [
        "Guitar", "Electric guitar", "Bass guitar", "Acoustic guitar", "Steel guitar, slide guitar",
        "Banjo", "Sitar", "Mandolin", "Zither", "Ukulele", "Organ", "Electronic organ",
        "Hammond organ", "Synthesizer", "Sampler", "Percussion", "Drum kit",
        "Drum machine", "Drum", "Snare drum", "Bass drum", "Timpani", "Tabla", "Cymbal",
        "Tambourine", "Mallet percussion", "Marimba, xylophone", "Glockenspiel", "Vibraphone",
        "Steelpan", "Orchestra", "Brass instrument", "French horn", "Trumpet", "Trombone",
        "Bowed string instrument", "String section", "Violin, fiddle", "Pizzicato", "Cello",
        "Double bass", "Wind instrument, woodwind instrument", "Flute", "Saxophone", "Clarinet",
        "Harp", "Harmonica", "Accordion", "Didgeridoo", "Theremin",
    ],
    "electronic": [
        "Synthesizer", "Sampler", "Drum machine", "Electric guitar", "Electronic music",
        "House music", "Techno", "Drum and bass", "Electronica", "Electronic dance music",
        "Trance music",
    ],
    "audience": ["Applause", "Cheering", "Crowd", "Clapping"],
    # Nature sounds laid over the music ("piano with rain").
    "ambience": [
        "Rain", "Raindrop", "Rain on surface", "Thunderstorm", "Thunder", "Stream", "Waterfall",
        "Ocean", "Waves, surf", "Fire", "Crackle", "Bird", "Bird vocalization, bird call, bird song",
        "Wind",
    ],
    # Drums and hit percussion: what makes a track feel driven.
    "percussion": [
        "Drum kit", "Drum", "Snare drum", "Bass drum", "Drum machine", "Cymbal", "Timpani",
        "Percussion", "Tabla", "Hi-hat",
    ],
    "music": ["Music"],
}

# Genre and mood classes, reported as hints. Weak evidence on their own.
HINTS = {
    "christmas": ["Christmas music"],
    "classical": ["Classical music"],
    "sacred": ["Christian music", "Gospel music"],
    "happy": ["Happy music"],
    "sad": ["Sad music"],
    "tender": ["Tender music"],
    "exciting": ["Exciting music"],
    "angry": ["Angry music"],
    "scary": ["Scary music"],
    "funny": ["Funny music"],
}

# How much each piano class counts towards the piano score.
PIANO_WEIGHTS = {"Piano": 1.0, "Electric piano": 0.75}

# Groups where several classes describe the same thing ("Singing", "Choir", "Opera" for one
# voice). The model splits its confidence between them, so they are combined as "at least
# one of these is present" rather than by taking the strongest.
COMBINED = {"vocals", "speech"}

# A window counts as containing a group when its score reaches this.
WINDOW_PRESENCE = 0.25


def _index(labels: list[str], names: list[str]) -> list[int]:
    return [labels.index(n) for n in names if n in labels]


def group_scores(probabilities: np.ndarray, labels: list[str], names: list[str],
                 combine: bool = False) -> np.ndarray:
    """Per-window score for a group: the strongest class, or with `combine` the
    probability that at least one class is present (noisy-OR)."""
    index = _index(labels, names)
    if not index:
        return np.zeros(len(probabilities))
    if combine:
        return 1.0 - np.prod(1.0 - probabilities[:, index], axis=1)
    return probabilities[:, index].max(axis=1)


def piano_scores(probabilities: np.ndarray, labels: list[str]) -> np.ndarray:
    scores = np.zeros(len(probabilities))
    for name, weight in PIANO_WEIGHTS.items():
        if name in labels:
            scores = np.maximum(scores, weight * probabilities[:, labels.index(name)])
    return scores


def window_scores(probabilities: np.ndarray, labels: list[str]) -> dict:
    """Every group's score per window, as plain lists: {"groups": {...}, "hints": {...}}."""
    groups = {name: group_scores(probabilities, labels, classes, combine=name in COMBINED)
              for name, classes in GROUPS.items()}
    groups["piano"] = piano_scores(probabilities, labels)
    hints = {name: group_scores(probabilities, labels, classes) for name, classes in HINTS.items()}
    return {
        "groups": {k: [round(float(x), 4) for x in v] for k, v in groups.items()},
        "hints": {k: [round(float(x), 4) for x in v] for k, v in hints.items()},
    }


def instrument_means(probabilities: np.ndarray, labels: list[str]) -> dict:
    """Mean probability of each 'other instrument' class, for the ones that are audible."""
    index = _index(labels, GROUPS["other_instruments"])
    means = probabilities[:, index].mean(axis=0)
    return {labels[i]: round(float(m), 4) for i, m in zip(index, means) if m >= 0.01}


def missing_labels(labels: list[str]) -> list[str]:
    """Class names used above that the loaded model doesn't have."""
    wanted = {n for names in list(GROUPS.values()) + list(HINTS.values()) for n in names}
    wanted |= set(PIANO_WEIGHTS)
    return sorted(n for n in wanted if n not in labels)


def sustained(scores: np.ndarray) -> float:
    """Track-level score that is sensitive to a short passage but not to a single blip.

    The mean of the strongest windows: the top 10%, and never fewer than two when the track
    has more than three windows. One sung chorus (two or three windows) scores as high as a
    fully sung track; one stray window is halved.
    """
    if len(scores) == 0:
        return 0.0
    count = max(2, math.ceil(0.10 * len(scores))) if len(scores) > 3 else 1
    return float(np.sort(scores)[-count:].mean())


def segments(scores: np.ndarray, times: list, threshold: float) -> list[dict]:
    """Merge consecutive windows at or above `threshold` into time ranges."""
    found: list[dict] = []
    for score, (start, end) in zip(scores, times):
        if score < threshold:
            continue
        if found and start <= found[-1]["end"] + 0.5:
            found[-1]["end"] = round(end, 2)
            found[-1]["peak"] = round(max(found[-1]["peak"], float(score)), 4)
        else:
            found.append({"start": round(start, 2), "end": round(end, 2), "peak": round(float(score), 4)})
    return found
