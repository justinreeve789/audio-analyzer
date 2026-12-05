import numpy as np
import pytest

from audio_analyzer import NUMBERS_SCHEMA, groups

SR = 22050


def note(frequency: float, seconds: float, level: float = 0.3) -> np.ndarray:
    """A plucked, piano-like tone: a few harmonics with a fast attack and a decay."""
    t = np.arange(int(seconds * SR)) / SR
    tone = sum(np.sin(2 * np.pi * frequency * h * t) / h for h in (1, 2, 3, 4))
    envelope = np.minimum(t / 0.005, 1.0) * np.exp(-3.0 * t)
    return (level * tone * envelope).astype(np.float32)


def midi_hz(midi: int) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def render(bpm: float, beats_per_bar: int, bars: int, tonic: int = 60, minor: bool = False) -> np.ndarray:
    """A bar-by-bar chord pattern in a key: accented bass on beat one, chords on the rest."""
    scale = [0, 2, 3, 5, 7, 8, 10] if minor else [0, 2, 4, 5, 7, 9, 11]
    beat = 60.0 / bpm
    out = np.zeros(int((bars * beats_per_bar + 2) * beat * SR), dtype=np.float32)

    def add(midi: int, at: float, seconds: float, level: float) -> None:
        start = int(at * SR)
        tone = note(midi_hz(midi), seconds, level)
        out[start:start + len(tone)] += tone[:len(out) - start]

    def degree(d: int, octave_shift: int = 0) -> int:
        return tonic + 12 * octave_shift + scale[d % 7] + 12 * (d // 7)

    for bar in range(bars):
        root = [0, 5, 3, 4][bar % 4]
        start = bar * beats_per_bar * beat
        add(degree(root, -1), start, beat * beats_per_bar, 0.5)
        for b in range(beats_per_bar):
            for d in (root, root + 2, root + 4):
                add(degree(d), start + b * beat, beat, 0.25 if b == 0 else 0.12)
    return out / max(1.0, np.abs(out).max())


def write_wav(path, mono: np.ndarray, sr: int = SR) -> None:
    import wave
    data = (np.clip(mono, -1, 1) * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sr)
        out.writeframes(data)


@pytest.fixture
def labels():
    names = []
    for group in list(groups.GROUPS.values()) + list(groups.HINTS.values()):
        for name in group:
            if name not in names:
                names.append(name)
    return names


@pytest.fixture
def make_tags(labels):
    """Build tagger output from {class name: per-window values or a constant}."""
    def build(windows: int, **classes):
        probabilities = np.full((windows, len(labels)), 0.001, dtype=np.float32)
        for name, values in classes.items():
            probabilities[:, labels.index(name.replace("_", " "))] = values
        times = [(i * 10.24, (i + 1) * 10.24) for i in range(windows)]
        return {"labels": labels, "probabilities": probabilities, "window_times": times}
    return build


def quiet_measurements(**override) -> dict:
    """Plausible measurements of a calm, slow, soft track."""
    m = {
        "tempo": 90.0, "tempo_confidence": 0.5, "tempo_stability": 0.8,
        "time_signature": 4, "time_signature_confidence": 0.5,
        "key": 0, "mode": 1, "key_name": "C major", "key_confidence": 0.5, "key_strength": 0.5,
        "loudness": -22.0, "dynamic_range_db": 6.0, "peak_db": -6.0, "tuning_cents": 0.0,
        "note_density": 2.0, "brightness_hz": 1500.0, "beat_strength": 1.0,
    }
    m.update(override)
    return m


@pytest.fixture
def make_numbers():
    """Numbers (what `listen` returns) built from fake tagger output and measurements."""
    def build(tags, **measurement_overrides):
        return {
            "schema": NUMBERS_SCHEMA,
            "analyzer_version": "test",
            "model": "test-model",
            "duration": round(len(tags["window_times"]) * 10.24, 3),
            "truncated": False,
            "measurements": quiet_measurements(**measurement_overrides),
            "window_times": [[a, b] for a, b in tags["window_times"]],
            "window_scores": groups.window_scores(tags["probabilities"], tags["labels"]),
            "instrument_means": groups.instrument_means(tags["probabilities"], tags["labels"]),
        }
    return build
