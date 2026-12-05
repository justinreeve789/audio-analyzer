"""Getting audio into memory: fetch and decode.

Nothing is kept. A remote source is downloaded to a temporary directory, decoded, and the
file is deleted before the analysis starts.

A URL is fetched only if its host is on the allow-list (`Settings.allowed_hosts`), every
redirect is checked the same way, and a host that resolves to a private, loopback or
link-local address is refused. The caller never chooses where the service connects to.
"""

from __future__ import annotations

import fnmatch
import ipaddress
import os
import shutil
import socket
import subprocess
import tempfile
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx
import numpy as np

from .config import Settings

# Rate used for the signal-processing features. 22.05 kHz keeps everything up to 11 kHz
# at half the cost of 44.1 kHz.
ANALYSIS_SR = 22050

MAX_REDIRECTS = 4


class AudioError(RuntimeError):
    """The source couldn't be fetched or decoded."""


class HostNotAllowed(AudioError):
    """The URL points somewhere the service is not allowed to fetch from."""


@dataclass
class Audio:
    stereo: np.ndarray  # shape (samples, channels), float32, ANALYSIS_SR
    mono: np.ndarray  # shape (samples,), float32, ANALYSIS_SR
    sr: int
    duration: float  # seconds analysed
    truncated: bool  # True when the source was longer than max_seconds


def is_url(source: str) -> bool:
    return source.lower().startswith(("http://", "https://"))


def _host_matches(host: str, patterns: tuple[str, ...]) -> bool:
    host = host.lower().rstrip(".")
    for pattern in patterns:
        if pattern.startswith("*."):
            if host.endswith(pattern[1:]) and host != pattern[2:]:
                return True
        elif fnmatch.fnmatchcase(host, pattern):
            return True
    return False


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
                or ip.is_reserved or ip.is_unspecified)


def check_url(url: str, settings: Settings, patterns: tuple[str, ...] | None = None) -> str:
    """Raise HostNotAllowed unless `url` may be fetched. Returns the host."""
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme != "https" and not (scheme == "http" and settings.allow_http):
        raise HostNotAllowed("Only https URLs are accepted.")
    host = (parts.hostname or "").lower()
    if not host or parts.username or parts.password:
        raise HostNotAllowed("The URL has no usable host.")
    if not _host_matches(host, patterns if patterns is not None else settings.allowed_hosts):
        raise HostNotAllowed(f"Host '{host}' is not on the allow-list.")
    if not settings.allow_private:
        try:
            addresses = {info[4][0] for info in socket.getaddrinfo(host, parts.port or 443, type=socket.SOCK_STREAM)}
        except socket.gaierror as exc:
            raise AudioError(f"Could not resolve '{host}'.") from exc
        if not addresses or not all(_is_public(a) for a in addresses):
            raise HostNotAllowed(f"Host '{host}' resolves to a non-public address.")
    return host


def download(url: str, dest: str, settings: Settings) -> None:
    """Fetch `url` into the file `dest`, following redirects only to allowed hosts."""
    limit = settings.max_download_mb * 1024 * 1024
    timeout = httpx.Timeout(settings.download_timeout, connect=15)
    headers = {"User-Agent": "audio-analyzer/1 (+internal service)"}
    with httpx.Client(follow_redirects=False, timeout=timeout, headers=headers) as client:
        for _ in range(MAX_REDIRECTS + 1):
            check_url(url, settings)
            try:
                with client.stream("GET", url) as response:
                    if response.is_redirect:
                        location = response.headers.get("location")
                        if not location:
                            raise AudioError("Redirect without a location.")
                        url = urljoin(url, location)
                        continue
                    if response.status_code != 200:
                        raise AudioError(f"Download failed: HTTP {response.status_code}")
                    declared = response.headers.get("content-length")
                    if declared and declared.isdigit() and int(declared) > limit:
                        raise AudioError(f"File is larger than {settings.max_download_mb} MB.")
                    total = 0
                    with open(dest, "wb") as out:
                        for chunk in response.iter_bytes(65536):
                            total += len(chunk)
                            if total > limit:
                                raise AudioError(f"File is larger than {settings.max_download_mb} MB.")
                            out.write(chunk)
                    return
            except httpx.HTTPError as exc:
                raise AudioError(f"Download failed: {exc.__class__.__name__}") from exc
    raise AudioError("Too many redirects.")


def _ytdlp(url: str, workdir: str, settings: Settings) -> str:
    """Fetch with yt-dlp (YouTube, SoundCloud). Only for hosts in `ytdlp_hosts`."""
    if shutil.which(settings.ytdlp) is None and not os.path.isfile(settings.ytdlp):
        raise AudioError(f"yt-dlp not found (looked for '{settings.ytdlp}').")
    cmd = [
        settings.ytdlp, "--quiet", "--no-warnings", "--no-playlist", "--no-progress",
        "--format", "bestaudio[abr<=160]/bestaudio/best",
        "--match-filter", "!is_live",
        "--max-filesize", f"{settings.max_download_mb}M",
        "--socket-timeout", "30",
        "--output", os.path.join(workdir, "%(id)s.%(ext)s"),
        "--print", "after_move:filepath",
    ]
    if settings.cookies:
        cmd += ["--cookies", settings.cookies]
    cmd += ["--", url]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=settings.download_timeout * 10)
    except subprocess.TimeoutExpired as exc:
        raise AudioError("Download timed out.") from exc
    path = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    if result.returncode != 0 or not os.path.isfile(path):
        message = (result.stderr or result.stdout).strip().splitlines()
        raise AudioError("Download failed: " + (message[-1] if message else "no output from yt-dlp"))
    return path


def fetch(url: str, workdir: str, settings: Settings) -> str:
    """Return a local path for `url`, downloading it into `workdir`."""
    host = urlsplit(url).hostname or ""
    if settings.ytdlp_hosts and _host_matches(host, settings.ytdlp_hosts):
        check_url(url, settings, patterns=settings.ytdlp_hosts)
        return _ytdlp(url, workdir, settings)
    dest = os.path.join(workdir, "download")
    download(url, dest, settings)
    return dest


def decode(path: str, sr: int = ANALYSIS_SR, max_seconds: float = 900.0) -> Audio:
    """Decode any format ffmpeg understands to float32 stereo at `sr`."""
    # Ask for a little more than the limit so we can tell whether the source was longer.
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", path,
        "-t", str(max_seconds + 1), "-vn", "-f", "f32le", "-ac", "2", "-ar", str(sr), "-",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=300)
    except FileNotFoundError as exc:
        raise AudioError("ffmpeg not found. Install ffmpeg.") from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioError("ffmpeg timed out while decoding") from exc

    if result.returncode != 0 or not result.stdout:
        message = result.stderr.decode("utf-8", "replace").strip().splitlines()
        raise AudioError("Could not decode audio: " + (message[-1] if message else "no audio stream"))

    stereo = np.frombuffer(result.stdout, dtype=np.float32).reshape(-1, 2)
    limit = int(max_seconds * sr)
    truncated = len(stereo) > limit
    if truncated:
        stereo = stereo[:limit]
    if len(stereo) < sr:
        raise AudioError("Audio is shorter than one second")

    mono = stereo.mean(axis=1)
    return Audio(stereo=stereo, mono=mono, sr=sr, duration=len(mono) / sr, truncated=truncated)


def load_url(url: str, settings: Settings) -> Audio:
    """Fetch and decode `url`. The downloaded file is removed before returning."""
    with tempfile.TemporaryDirectory(prefix="audio-analyzer-") as workdir:
        return decode(fetch(url, workdir, settings), max_seconds=settings.max_seconds)


def load_bytes(data: bytes, settings: Settings) -> Audio:
    """Decode audio the caller sent us."""
    with tempfile.TemporaryDirectory(prefix="audio-analyzer-") as workdir:
        path = os.path.join(workdir, "upload")
        with open(path, "wb") as out:
            out.write(data)
        return decode(path, max_seconds=settings.max_seconds)


def load_file(path: str, settings: Settings) -> Audio:
    """Decode a local file (command line use)."""
    if not os.path.isfile(path):
        raise AudioError(f"File not found: {path}")
    return decode(path, max_seconds=settings.max_seconds)
