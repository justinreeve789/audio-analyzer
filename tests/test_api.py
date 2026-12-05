"""The HTTP layer, with a stand-in engine so no model is needed."""

import threading
import time

import pytest
from fastapi.testclient import TestClient

from audio_analyzer import audio, judge, profiles
from audio_analyzer.api import create_app
from audio_analyzer.config import Settings

TOKEN = "t" * 32
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class FakeEngine:
    def __init__(self):
        self.calls = []
        self.delay = 0.0
        self.loaded = True

    def _work(self, kind, *args):
        self.calls.append((kind, *args))
        time.sleep(self.delay)
        return {"verdict": "accept", "kind": kind}

    def analyze_url(self, url, profile, thresholds, max_windows):
        if profile == "karaoke":
            raise profiles.UnknownProfile("unknown profile 'karaoke'")
        if "elsewhere" in url:
            raise audio.HostNotAllowed("Host 'elsewhere' is not on the allow-list.")
        if "broken" in url:
            raise audio.AudioError("Could not decode audio: no audio stream")
        return self._work("url", url, profile, thresholds, max_windows)

    def analyze_bytes(self, data, profile, thresholds, max_windows):
        return self._work("bytes", len(data), profile, max_windows)

    def judge(self, numbers, profile, thresholds):
        if numbers.get("schema") != 1:
            raise judge.NumbersError("wrong schema")
        return self._work("judge", profile, thresholds)

    def health(self):
        return {"version": "t", "numbers_schema": 1, "profiles": ["game_music", "piano"],
                "model": "m", "model_loaded": self.loaded, "missing_labels": []}


@pytest.fixture
def engine():
    return FakeEngine()


def make_client(engine, **settings):
    base = dict(token=TOKEN, preload=False, max_queue=5)
    base.update(settings)
    return TestClient(create_app(Settings(**base), engine=engine))


@pytest.fixture
def client(engine):
    with make_client(engine) as c:
        yield c


# --- who may call --------------------------------------------------------------------

@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer nope"}, {"Authorization": TOKEN},
                                     {"Authorization": "Basic " + TOKEN}])
def test_the_v1_routes_need_the_token(client, engine, headers):
    for response in (client.post("/v1/analyze", json={"url": "https://cdn.freesound.org/a.mp3"}, headers=headers),
                     client.post("/v1/analyze/upload", content=b"abc", headers=headers),
                     client.post("/v1/judge", json={"numbers": {"schema": 1}}, headers=headers)):
        assert response.status_code == 401
    assert engine.calls == []


def test_health_needs_no_token_and_says_whether_the_model_is_loaded(client, engine):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["queue"] == 0
    engine.loaded = False
    assert client.get("/health").json()["status"] == "loading"


def test_with_no_token_set_the_service_is_open(engine):
    with make_client(engine, token=None) as c:
        assert c.post("/v1/judge", json={"numbers": {"schema": 1}}).status_code == 200
    assert not Settings(token=None).problems() and not Settings(token=TOKEN).problems()


def test_a_token_that_is_set_must_be_long_enough_and_is_then_required(engine):
    assert Settings(token="short").problems()
    with make_client(engine) as c:
        assert c.post("/v1/judge", json={"numbers": {"schema": 1}}).status_code == 401


def test_the_docs_pages_are_not_served(client):
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


# --- the routes ----------------------------------------------------------------------

def test_analyze_passes_the_request_to_the_engine(client, engine):
    response = client.post("/v1/analyze", headers=AUTH, json={
        "url": "https://cdn.freesound.org/a.mp3", "profile": "game_music",
        "thresholds": {"band_calm": 0.3}, "max_windows": 6})
    assert response.status_code == 200
    assert engine.calls == [("url", "https://cdn.freesound.org/a.mp3", "game_music", {"band_calm": 0.3}, 6)]


def test_the_default_profile_is_game_music(client, engine):
    client.post("/v1/analyze", headers=AUTH, json={"url": "https://cdn.freesound.org/a.mp3"})
    assert engine.calls[0][2] == "game_music"


def test_upload_reads_the_body(client, engine):
    response = client.post("/v1/analyze/upload?profile=piano", headers=AUTH, content=b"x" * 1000)
    assert response.status_code == 200
    assert engine.calls == [("bytes", 1000, "piano", None)]


def test_an_oversize_upload_is_refused_without_reading_it_all(engine):
    with make_client(engine, max_download_mb=1) as c:
        response = c.post("/v1/analyze/upload", headers=AUTH, content=b"x" * (2 * 1024 * 1024))
    assert response.status_code == 413 and response.json()["code"] == "too_large"
    assert engine.calls == []


def test_an_empty_upload_is_refused(client):
    assert client.post("/v1/analyze/upload", headers=AUTH, content=b"").status_code == 422


def test_judge_takes_stored_numbers(client, engine):
    response = client.post("/v1/judge", headers=AUTH, json={"numbers": {"schema": 1}, "profile": "piano"})
    assert response.status_code == 200
    assert engine.calls == [("judge", "piano", None)]


@pytest.mark.parametrize("path, body, status, code", [
    ("/v1/analyze", {"url": "https://cdn.freesound.org/a.mp3", "profile": "karaoke"}, 422, "unknown_profile"),
    ("/v1/analyze", {"url": "https://elsewhere.example/a.mp3"}, 422, "host_not_allowed"),
    ("/v1/analyze", {"url": "https://cdn.freesound.org/broken.mp3"}, 422, "audio_error"),
    ("/v1/judge", {"numbers": {"schema": 99}}, 422, "bad_numbers"),
])
def test_the_services_own_errors_are_json_with_a_code(client, path, body, status, code):
    response = client.post(path, headers=AUTH, json=body)
    assert response.status_code == status
    assert response.json()["code"] == code and response.json()["error"]


def test_a_malformed_request_is_a_422(client):
    assert client.post("/v1/analyze", headers=AUTH, json={"profile": "piano"}).status_code == 422
    assert client.post("/v1/analyze", headers=AUTH, json={"url": "https://x", "max_windows": 0}).status_code == 422


# --- one at a time, and a bounded line ------------------------------------------------

def test_a_full_queue_gets_a_503_with_retry_after(engine):
    engine.delay = 0.6
    with make_client(engine, max_queue=1) as c:
        first = {}

        def slow():
            first["response"] = c.post("/v1/analyze", headers=AUTH, json={"url": "https://cdn.freesound.org/a.mp3"})

        worker = threading.Thread(target=slow)
        worker.start()
        time.sleep(0.2)
        assert c.get("/health").json()["queue"] == 1
        busy = c.post("/v1/analyze", headers=AUTH, json={"url": "https://cdn.freesound.org/b.mp3"})
        worker.join()
        assert busy.status_code == 503
        assert busy.headers["retry-after"] == "30" and busy.json()["code"] == "busy"
        assert first["response"].status_code == 200
        assert c.get("/health").json()["queue"] == 0  # and the line empties


def test_jobs_run_one_at_a_time(engine):
    running, peak = [0], [0]
    lock = threading.Lock()
    original = engine._work

    def tracked(*args):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        try:
            return original(*args)
        finally:
            with lock:
                running[0] -= 1

    engine._work = tracked
    engine.delay = 0.15
    with make_client(engine, max_queue=10) as c:
        threads = [threading.Thread(target=lambda: c.post("/v1/analyze", headers=AUTH,
                                                          json={"url": "https://cdn.freesound.org/a.mp3"}))
                   for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert len(engine.calls) == 4 and peak[0] == 1
