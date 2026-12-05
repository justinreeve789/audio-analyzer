"""Ties fetching, listening and judging together. The API and the command line both use it."""

from __future__ import annotations

import time

from . import NUMBERS_SCHEMA, __version__, audio, groups, judge, listen, profiles, tagger
from .config import Settings


class Engine:
    def __init__(self, settings: Settings):
        self.settings = settings

    # --- analysing audio -------------------------------------------------------------

    def analyze_url(self, url: str, profile: str, thresholds: dict | None = None,
                    max_windows: int | None = None) -> dict:
        profiles.get(profile)  # fail on a bad profile before any download
        audio.check_url(url, self.settings, self._patterns(url))  # and on a bad host
        return self._finish(audio.load_url(url, self.settings), profile, thresholds, max_windows)

    def analyze_bytes(self, data: bytes, profile: str, thresholds: dict | None = None,
                      max_windows: int | None = None) -> dict:
        profiles.get(profile)
        return self._finish(audio.load_bytes(data, self.settings), profile, thresholds, max_windows)

    def analyze_file(self, path: str, profile: str, thresholds: dict | None = None,
                     max_windows: int | None = None) -> dict:
        profiles.get(profile)
        return self._finish(audio.load_file(path, self.settings), profile, thresholds, max_windows)

    def _patterns(self, url: str):
        from urllib.parse import urlsplit
        host = urlsplit(url).hostname or ""
        if self.settings.ytdlp_hosts and audio._host_matches(host, self.settings.ytdlp_hosts):
            return self.settings.ytdlp_hosts
        return None

    def _finish(self, sound, profile, thresholds, max_windows) -> dict:
        started = time.time()
        numbers = listen.listen(sound, max_windows=max_windows)
        result = judge.judge(numbers, profile, thresholds)
        result.update({
            "numbers": numbers,
            "analyzer_version": __version__,
            "model": numbers["model"],
            "duration_ms": int(round(sound.duration * 1000)),
            "truncated": sound.truncated,
            "elapsed_seconds": round(time.time() - started, 2),
        })
        return result

    # --- judging stored numbers ------------------------------------------------------

    def judge(self, numbers: dict, profile: str, thresholds: dict | None = None) -> dict:
        result = judge.judge(numbers, profile, thresholds)
        result.update({"analyzer_version": __version__, "numbers_version": numbers.get("analyzer_version"),
                       "model": numbers.get("model")})
        return result

    # --- status ----------------------------------------------------------------------

    def health(self) -> dict:
        loaded = tagger.is_loaded()
        return {
            "version": __version__,
            "numbers_schema": NUMBERS_SCHEMA,
            "profiles": profiles.names(),
            "model": tagger.model_id(),
            "model_loaded": loaded,
            "missing_labels": groups.missing_labels(tagger.labels()) if loaded else None,
        }
