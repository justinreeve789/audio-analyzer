"""Settings, read from the environment. Every variable starts with AUDIO_ANALYZER_."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

PREFIX = "AUDIO_ANALYZER_"


def env(name: str, default: str | None = None) -> str | None:
    """`AUDIO_ANALYZER_<name>`, falling back to piano-radio's old `PIANO_ANALYZER_<name>`."""
    for prefix in (PREFIX, "PIANO_ANALYZER_"):
        value = os.environ.get(prefix + name)
        if value not in (None, ""):
            return value
    return default


def _flag(name: str, default: bool = False) -> bool:
    value = env(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    value = env(name)
    if value is None:
        return default
    return tuple(part.strip().lower() for part in value.split(",") if part.strip())


@dataclass
class Settings:
    # Who may call the service. Required unless ALLOW_NO_AUTH is on (development only).
    token: str | None = None
    allow_no_auth: bool = False

    host: str = "127.0.0.1"
    port: int = 8765

    # Hosts the service will fetch audio from. "example.com" matches only that host;
    # "*.example.com" matches its subdomains. Anything else is refused, and so is any
    # host that resolves to a private, loopback or link-local address.
    allowed_hosts: tuple[str, ...] = ("freesound.org", "*.freesound.org")
    # Hosts fetched with yt-dlp instead of a plain download (YouTube, SoundCloud...).
    # Off by default: QuestLab only needs direct file URLs.
    ytdlp_hosts: tuple[str, ...] = ()
    ytdlp: str = "yt-dlp"
    cookies: str | None = None

    max_download_mb: int = 60
    download_timeout: int = 60
    max_seconds: float = 900.0  # analyse at most this much of a track
    max_queue: int = 20  # requests running or waiting; more get a 503

    preload: bool = True  # load the model at startup instead of on the first request
    allow_http: bool = False  # tests only: plain http
    allow_private: bool = False  # tests only: loopback and private addresses

    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            token=env("TOKEN"),
            allow_no_auth=_flag("ALLOW_NO_AUTH"),
            host=env("HOST", "127.0.0.1"),
            port=int(env("PORT", "8765")),
            allowed_hosts=_list("ALLOWED_HOSTS", cls.allowed_hosts),
            ytdlp_hosts=_list("YTDLP_HOSTS", cls.ytdlp_hosts),
            ytdlp=env("YTDLP_BIN", "yt-dlp"),
            cookies=env("YTDLP_COOKIES"),
            max_download_mb=int(env("MAX_DOWNLOAD_MB", "60")),
            download_timeout=int(env("DOWNLOAD_TIMEOUT", "60")),
            max_seconds=float(env("MAX_SECONDS", "900")),
            max_queue=int(env("MAX_QUEUE", "20")),
            preload=_flag("PRELOAD", True),
        )

    def problems(self) -> list[str]:
        """Things that make it unsafe to start."""
        found = []
        if not self.token and not self.allow_no_auth:
            found.append("AUDIO_ANALYZER_TOKEN is not set. Set it, or set "
                         "AUDIO_ANALYZER_ALLOW_NO_AUTH=1 for local development only.")
        if self.token and len(self.token) < 16:
            found.append("AUDIO_ANALYZER_TOKEN is shorter than 16 characters.")
        return found
