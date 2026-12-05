"""Fetching: which hosts are allowed, and what happens to redirects, big files and bad audio."""

import http.server
import threading

import numpy as np
import pytest

from audio_analyzer import audio
from audio_analyzer.config import Settings
from conftest import SR, render, write_wav


# --- which hosts -----------------------------------------------------------------------

@pytest.mark.parametrize("host, patterns, expected", [
    ("freesound.org", ("freesound.org", "*.freesound.org"), True),
    ("cdn.freesound.org", ("freesound.org", "*.freesound.org"), True),
    ("a.b.freesound.org", ("*.freesound.org",), True),
    ("freesound.org", ("*.freesound.org",), False),            # a wildcard needs a subdomain
    ("evilfreesound.org", ("freesound.org", "*.freesound.org"), False),
    ("freesound.org.evil.com", ("freesound.org", "*.freesound.org"), False),
    ("CDN.Freesound.ORG.", ("*.freesound.org",), True),         # case and a trailing dot
    ("example.com", (), False),
])
def test_host_matching(host, patterns, expected):
    assert audio._host_matches(host, patterns) is expected


@pytest.mark.parametrize("url", [
    "http://cdn.freesound.org/a.mp3",                  # not https
    "ftp://cdn.freesound.org/a.mp3",
    "file:///etc/passwd",
    "https://example.com/a.mp3",                       # not on the list
    "https://user:pw@cdn.freesound.org/a.mp3",         # credentials in the URL
    "https:///a.mp3",
])
def test_urls_that_must_be_refused(url):
    with pytest.raises(audio.HostNotAllowed):
        audio.check_url(url, Settings(allow_private=True))


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "10.0.0.5", "169.254.169.254", "[::1]"])
def test_allow_listed_names_that_resolve_to_private_addresses_are_refused(host):
    settings = Settings(allowed_hosts=(host.strip("[]"),))
    with pytest.raises(audio.HostNotAllowed, match="non-public"):
        audio.check_url(f"https://{host}/a.mp3", settings)


# --- downloading from a local server -----------------------------------------------------

class Handler(http.server.BaseHTTPRequestHandler):
    wav = b""

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/ok.wav":
            self.send_response(200)
            self.send_header("Content-Length", str(len(self.wav)))
            self.end_headers()
            self.wfile.write(self.wav)
        elif self.path == "/big":
            self.send_response(200)  # no Content-Length: only counting the bytes can stop it
            self.end_headers()
            for _ in range(40):
                self.wfile.write(b"x" * 65536)
        elif self.path == "/declared-big":
            self.send_response(200)
            self.send_header("Content-Length", str(500 * 1024 * 1024))
            self.end_headers()
        elif self.path == "/to-ok":
            self.send_response(302)
            self.send_header("Location", "/ok.wav")
            self.end_headers()
        elif self.path == "/to-elsewhere":
            self.send_response(302)
            self.send_header("Location", "http://evil.example/a.mp3")
            self.end_headers()
        elif self.path == "/loop":
            self.send_response(302)
            self.send_header("Location", "/loop")
            self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    path = tmp_path_factory.mktemp("wav") / "a.wav"
    write_wav(path, render(100, 4, 4))
    Handler.wav = path.read_bytes()
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


@pytest.fixture
def local():
    return Settings(allowed_hosts=("127.0.0.1",), allow_http=True, allow_private=True, max_download_mb=1)


def test_a_file_is_fetched_and_decoded(server, local):
    sound = audio.load_url(server + "/ok.wav", local)
    assert sound.sr == audio.ANALYSIS_SR
    assert sound.duration == pytest.approx(len(render(100, 4, 4)) / SR, abs=0.1)
    assert not sound.truncated


def test_a_redirect_within_the_allowed_host_is_followed(server, local):
    assert audio.load_url(server + "/to-ok", local).duration > 1


def test_a_redirect_to_another_host_is_refused(server, local):
    with pytest.raises(audio.HostNotAllowed, match="evil.example"):
        audio.load_url(server + "/to-elsewhere", local)


def test_a_redirect_loop_ends(server, local):
    with pytest.raises(audio.AudioError, match="Too many redirects"):
        audio.load_url(server + "/loop", local)


def test_a_missing_file_is_reported(server, local):
    with pytest.raises(audio.AudioError, match="404"):
        audio.load_url(server + "/nope", local)


def test_a_file_that_is_too_big_is_stopped_with_or_without_a_declared_size(server, local):
    for path in ("/big", "/declared-big"):
        with pytest.raises(audio.AudioError, match="larger than 1 MB"):
            audio.load_url(server + path, local)


def test_nothing_is_left_in_the_temp_directory(server, local, tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    audio.load_url(server + "/ok.wav", local)
    assert list(tmp_path.iterdir()) == []


# --- decoding ------------------------------------------------------------------------------

def test_garbage_is_not_audio(tmp_path):
    path = tmp_path / "x.mp3"
    path.write_bytes(b"this is not audio at all" * 100)
    with pytest.raises(audio.AudioError, match="decode"):
        audio.decode(str(path))


def test_under_a_second_is_refused(tmp_path):
    path = tmp_path / "short.wav"
    write_wav(path, np.zeros(SR // 2, dtype=np.float32))
    with pytest.raises(audio.AudioError, match="shorter than one second"):
        audio.decode(str(path))


def test_long_audio_is_cut_and_says_so(tmp_path):
    path = tmp_path / "long.wav"
    write_wav(path, np.zeros(SR * 12, dtype=np.float32))
    sound = audio.decode(str(path), max_seconds=5)
    assert sound.truncated
    assert sound.duration == pytest.approx(5, abs=0.01)


def test_bytes_are_decoded_and_cleaned_up(tmp_path):
    path = tmp_path / "a.wav"
    write_wav(path, render(100, 4, 4))
    assert audio.load_bytes(path.read_bytes(), Settings()).duration > 1
