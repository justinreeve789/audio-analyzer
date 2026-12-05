"""Signal-processing measurements: tempo, key, loudness, metre and timbre statistics.

These are measured directly from the audio. They are the features that don't need a
trained model, and the raw material for the ones that do (see features.py).
"""

from __future__ import annotations

import warnings

import librosa
import numpy as np
import pyloudnorm

HOP = 512

# Conventional spellings: E-flat major rather than D-sharp major, and so on.
MAJOR_KEY_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MINOR_KEY_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]

# Key profiles: how strongly each pitch class is expected in a major / minor key, tonic first.
# The three sets disagree on hard cases, so the key is chosen by their summed correlation.
_KEY_PROFILES = {
    # Krumhansl & Kessler (1982), from probe-tone experiments.
    "krumhansl": (
        [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
        [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    ),
    # Temperley (1999), from the Kostka-Payne harmony corpus.
    "temperley": (
        [0.748, 0.060, 0.488, 0.082, 0.670, 0.460, 0.096, 0.715, 0.104, 0.366, 0.057, 0.400],
        [0.712, 0.084, 0.474, 0.618, 0.049, 0.460, 0.105, 0.747, 0.404, 0.067, 0.133, 0.330],
    ),
    # Albrecht & Shanahan (2013), from note counts in classical scores.
    "albrecht": (
        [0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081],
        [0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052],
    ),
}


def _zscore(values: np.ndarray) -> np.ndarray:
    std = values.std()
    return (values - values.mean()) / std if std > 0 else values * 0


def estimate_key(chroma: np.ndarray) -> dict:
    """Key and mode from a chromagram (12 x frames), Krumhansl-Schmuckler style.

    Returns Spotify's encoding: key 0-11 (C = 0), mode 1 = major / 0 = minor. `confidence`
    is the margin between the best and the second-best of the 24 keys, scaled to 0-1.
    """
    pitch_energy = _zscore(chroma.mean(axis=1))
    scores = np.zeros(24)
    for major, minor in _KEY_PROFILES.values():
        major, minor = _zscore(np.array(major)), _zscore(np.array(minor))
        for tonic in range(12):
            scores[tonic] += np.dot(pitch_energy, np.roll(major, tonic)) / 12
            scores[12 + tonic] += np.dot(pitch_energy, np.roll(minor, tonic)) / 12
    scores /= len(_KEY_PROFILES)

    order = np.argsort(-scores)
    best = int(order[0])
    key, mode = best % 12, 1 if best < 12 else 0
    confidence = float(np.clip((scores[order[0]] - scores[order[1]]) / 0.25, 0, 1))
    return {
        "key": key,
        "mode": mode,
        "key_name": f"{MAJOR_KEY_NAMES[key]} major" if mode else f"{MINOR_KEY_NAMES[key]} minor",
        "key_confidence": round(confidence, 4),
        "key_strength": round(float(scores[best]), 4),
    }


def estimate_tempo(onset_env: np.ndarray, sr: int) -> dict:
    """Tempo, beat positions and how much to trust them.

    `tempo_confidence` is how periodic the onsets are at the chosen tempo (0 = no pulse,
    1 = metronomic). `tempo_stability` is how even the detected beats are. Both are low for
    rubato playing, where a single BPM figure doesn't mean much.
    """
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=HOP)
    tempo = float(np.atleast_1d(tempo)[0])

    confidence = 0.0
    if tempo > 0 and onset_env.std() > 0:
        autocorr = librosa.autocorrelate(onset_env - onset_env.mean())
        lag = int(round(60.0 * sr / HOP / tempo))
        if autocorr[0] > 0 and 0 < lag < len(autocorr) - 1:
            # Allow a lag either side: the beat tracker's tempo is quantised.
            confidence = float(np.clip(autocorr[lag - 1:lag + 2].max() / autocorr[0], 0, 1))

    stability = 0.0
    if len(beats) > 3:
        intervals = np.diff(librosa.frames_to_time(beats, sr=sr, hop_length=HOP))
        stability = float(np.clip(1.0 - intervals.std() / intervals.mean(), 0, 1))
        # The tracker picks its tempo from a coarse grid (117.5 for a true 120). The average
        # spacing of the beats it then found is finer, so use that when the two agree.
        measured = 60.0 / float(intervals.mean())
        if abs(measured - tempo) / tempo < 0.06:
            tempo = measured

    return {
        "tempo": round(tempo, 3),
        "tempo_confidence": round(confidence, 4),
        "tempo_stability": round(stability, 4),
        "beats": beats,
    }


def estimate_time_signature(onset_env: np.ndarray, beats: np.ndarray) -> dict:
    """Beats per bar: 3 or 4, from how the accent pattern repeats across beats.

    This is the weakest measurement here (it was Spotify's too). Compound and irregular
    metres come out as 3 or 4, and the confidence says how clear the choice was.
    """
    if len(beats) < 16:
        return {"time_signature": 4, "time_signature_confidence": 0.0}

    # Accent of each beat: the strongest onset between it and the next beat.
    bounds = np.append(beats, len(onset_env))
    accents = np.array([onset_env[bounds[i]:max(bounds[i] + 1, bounds[i + 1])].max()
                        for i in range(len(beats))])
    accents = accents - accents.mean()
    if accents.std() == 0:
        return {"time_signature": 4, "time_signature_confidence": 0.0}

    autocorr = np.correlate(accents, accents, mode="full")[len(accents) - 1:]
    autocorr = autocorr / autocorr[0]
    triple = (autocorr[3] + autocorr[6]) / 2
    duple = (autocorr[4] + autocorr[8]) / 2
    signature = 3 if triple > duple + 0.02 else 4
    return {
        "time_signature": signature,
        "time_signature_confidence": round(float(np.clip(abs(triple - duple) / 0.3, 0, 1)), 4),
    }


def measure_loudness(stereo: np.ndarray, mono: np.ndarray, sr: int) -> dict:
    """Integrated loudness (ITU-R BS.1770, in LUFS) and how much the level moves.

    Spotify's `loudness` is the track's average level in dB; integrated LUFS is the
    standardised version of that and lands on the same scale.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lufs = float(pyloudnorm.Meter(sr).integrated_loudness(stereo.astype(np.float64)))
    if not np.isfinite(lufs):
        lufs = -70.0

    # Dynamic range: spread of the 3-second level, ignoring near-silence.
    frame, hop = 3 * sr, sr
    if len(mono) >= frame:
        rms = librosa.feature.rms(y=mono, frame_length=frame, hop_length=hop, center=False)[0]
        levels = 20 * np.log10(np.maximum(rms, 1e-7))
        levels = levels[levels > levels.max() - 40]
        dynamic_range = float(np.percentile(levels, 95) - np.percentile(levels, 10))
    else:
        dynamic_range = 0.0

    peak = float(20 * np.log10(max(np.abs(stereo).max(), 1e-7)))
    return {
        "loudness": round(lufs, 3),
        "dynamic_range_db": round(dynamic_range, 3),
        "peak_db": round(peak, 3),
    }


def analyze(stereo: np.ndarray, mono: np.ndarray, sr: int) -> dict:
    """All signal-processing measurements for one track.

    Returns {"measurements": {...}, "vector": {...}}. `measurements` holds the values that are
    reported; `vector` is a flat name -> number map of everything, used as model input.
    """
    duration = len(mono) / sr

    onset_env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=HOP)
    tempo = estimate_tempo(onset_env, sr)
    beats = tempo.pop("beats")
    metre = estimate_time_signature(onset_env, beats)

    tuning = float(librosa.estimate_tuning(y=mono, sr=sr))
    chroma = librosa.feature.chroma_cqt(y=mono, sr=sr, hop_length=HOP, tuning=tuning)
    key = estimate_key(chroma)

    loudness = measure_loudness(stereo, mono, sr)

    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=HOP)
    note_density = len(onsets) / duration

    spectrum = np.abs(librosa.stft(mono, n_fft=2048, hop_length=HOP))
    centroid = librosa.feature.spectral_centroid(S=spectrum, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(S=spectrum, sr=sr, roll_percent=0.85)[0]
    flatness = librosa.feature.spectral_flatness(S=spectrum)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=spectrum, sr=sr)[0]
    contrast = librosa.feature.spectral_contrast(S=spectrum, sr=sr)
    rms = librosa.feature.rms(S=spectrum)[0]
    zero_crossings = librosa.feature.zero_crossing_rate(mono, hop_length=HOP)[0]
    mel = librosa.feature.melspectrogram(S=spectrum ** 2, sr=sr, n_mels=64)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=13)

    # Weight the brightness measures by level so silence between notes doesn't count.
    weights = rms / rms.sum() if rms.sum() > 0 else np.full_like(rms, 1 / len(rms))
    beat_strength = float(onset_env[beats].mean() / (onset_env.mean() + 1e-9)) if len(beats) else 0.0

    measurements = {
        **{k: v for k, v in tempo.items()},
        **metre,
        **key,
        **loudness,
        "tuning_cents": round(tuning * 100, 2),
        "note_density": round(note_density, 4),
        "brightness_hz": round(float((centroid * weights).sum()), 2),
        "beat_strength": round(beat_strength, 4),
    }

    vector = {
        "tempo": tempo["tempo"],
        "tempo_confidence": tempo["tempo_confidence"],
        "tempo_stability": tempo["tempo_stability"],
        "time_signature": metre["time_signature"],
        "mode": key["mode"],
        "key_confidence": key["key_confidence"],
        "key_strength": key["key_strength"],
        "loudness": loudness["loudness"],
        "dynamic_range_db": loudness["dynamic_range_db"],
        "peak_db": loudness["peak_db"],
        "note_density": note_density,
        "beat_strength": beat_strength,
        "onset_mean": float(onset_env.mean()),
        "onset_std": float(onset_env.std()),
        "centroid_mean": float((centroid * weights).sum()),
        "centroid_std": float(centroid.std()),
        "rolloff_mean": float((rolloff * weights).sum()),
        "bandwidth_mean": float((bandwidth * weights).sum()),
        "flatness_mean": float(flatness.mean()),
        "zcr_mean": float(zero_crossings.mean()),
        "rms_mean": float(rms.mean()),
        "rms_std": float(rms.std()),
        "low_energy_ratio": float((rms < rms.mean()).mean()),
        "log_duration": float(np.log(duration)),
    }
    for i in range(contrast.shape[0]):
        vector[f"contrast_{i}"] = float(contrast[i].mean())
    for i in range(mfcc.shape[0]):
        vector[f"mfcc_{i}_mean"] = float(mfcc[i].mean())
        vector[f"mfcc_{i}_std"] = float(mfcc[i].std())
    # Chroma relative to the tonic, so the model sees "how major/minor" rather than "which key".
    relative = np.roll(chroma.mean(axis=1), -key["key"])
    relative = relative / (relative.sum() + 1e-9)
    for i in range(12):
        vector[f"chroma_rel_{i}"] = float(relative[i])

    return {"measurements": measurements, "vector": vector}
