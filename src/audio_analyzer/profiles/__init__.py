"""Profiles: what a caller wants to know about a track.

A profile has `DEFAULTS` (its thresholds, all overridable per request), a
`segment_threshold(t)` and an `evaluate(summary, measurements, features, t)` that returns
the verdict, the reasons for it and anything profile-specific.
"""

from __future__ import annotations


class UnknownProfile(ValueError):
    pass


def _registry() -> dict:
    from . import game_music, piano
    return {"piano": piano, "game_music": game_music}


def names() -> list[str]:
    return sorted(_registry())


def get(name: str):
    try:
        return _registry()[name]
    except KeyError:
        raise UnknownProfile(f"unknown profile '{name}' (have: {', '.join(names())})") from None
