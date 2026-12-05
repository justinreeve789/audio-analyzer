"""piano-radio's gate: is this piano music, without vocals, and is it solo piano?

This is the verdict logic of piano-radio's `classify.py`, unchanged, so the two give the
same answers for the same audio.

verdict: "accept"  piano music without vocals
         "review"  borderline; a person should listen
         "reject"  vocals, speech, or not piano
style:   "solo" | "instrumental" (piano with other instruments) | "other" (not piano)
"""

from __future__ import annotations

DEFAULTS = {
    # Vocals: at or above `vocals_reject` the track is rejected; between the two it is
    # held for review. The same pair applies to speech.
    # Instrumental music scores under 0.05 here; clearly sung music scores 0.2 and up.
    "vocals_review": 0.08,
    "vocals_reject": 0.15,
    "speech_review": 0.10,
    "speech_reject": 0.30,
    # Piano: below `piano_reject` it isn't piano music; between the two it is held for review.
    "piano_reject": 0.08,
    "piano_accept": 0.20,
    # Share of the track where another instrument is clearly present, above which the
    # track counts as piano + instruments rather than solo piano.
    "solo_max_other": 0.20,
}


def segment_threshold(t: dict) -> float:
    return t["vocals_review"]


def evaluate(summary: dict, measurements: dict, features: dict, t: dict) -> dict:
    reasons: list[str] = []
    verdict = "accept"

    def escalate(to: str, reason: str) -> None:
        nonlocal verdict
        reasons.append(reason)
        if to == "reject" or verdict == "accept":
            verdict = to

    vocals, vocals_peak = summary["vocals"], summary["vocals_peak"]
    speech, speech_peak = summary["speech"], summary["speech_peak"]
    piano = summary["piano"]

    if vocals >= t["vocals_reject"]:
        escalate("reject", f"vocals detected ({vocals:.2f})")
    elif vocals >= t["vocals_review"]:
        escalate("review", f"possible vocals ({vocals:.2f})")
    elif vocals_peak >= t["vocals_reject"]:
        # One window only: a single sung line, or a blip. Too short to call, too risky to pass.
        escalate("review", f"brief possible vocals (peak {vocals_peak:.2f})")

    if speech >= t["speech_reject"]:
        escalate("reject", f"speech detected ({speech:.2f})")
    elif speech >= t["speech_review"]:
        escalate("review", f"possible speech ({speech:.2f})")
    elif speech_peak >= t["speech_reject"]:
        escalate("review", f"brief possible speech (peak {speech_peak:.2f})")

    if piano < t["piano_reject"]:
        escalate("reject", f"not piano music (piano {piano:.2f})")
    elif piano < t["piano_accept"]:
        escalate("review", f"piano not clearly present ({piano:.2f})")

    if piano < t["piano_reject"]:
        style = "other"
    elif summary["other_instruments"] > t["solo_max_other"]:
        style = "instrumental"
    else:
        style = "solo"

    return {"verdict": verdict, "reasons": reasons, "classification": {"style": style}}
