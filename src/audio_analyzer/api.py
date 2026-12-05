"""The HTTP service.

    GET  /health                 status, versions, queue length (no token needed)
    POST /v1/analyze             {url, profile, thresholds?}: fetch, listen, judge
    POST /v1/analyze/upload      raw audio in the body; ?profile=...: listen, judge
    POST /v1/judge               {numbers, profile, thresholds?}: judge stored numbers, no audio

Everything under /v1 needs `Authorization: Bearer <token>`. One analysis runs at a time
(it is CPU-bound); others wait their turn, and when too many are waiting the service answers
503 with a Retry-After so the caller can try again later.
"""

from __future__ import annotations

import asyncio
import hmac
import threading
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import audio, judge, profiles
from .config import Settings
from .engine import Engine


class Busy(Exception):
    pass


class Gate:
    """One job at a time, with a bounded line."""

    def __init__(self, max_waiting: int):
        self.max_waiting = max_waiting
        self.waiting = 0  # running + queued
        self._turn = asyncio.Semaphore(1)

    async def run(self, fn, *args):
        if self.waiting >= self.max_waiting:
            raise Busy()
        self.waiting += 1
        try:
            async with self._turn:
                return await run_in_threadpool(fn, *args)
        finally:
            self.waiting -= 1


class AnalyzeRequest(BaseModel):
    url: str
    profile: str = "game_music"
    thresholds: dict[str, Any] | None = None
    max_windows: int | None = Field(default=None, ge=1, le=200)


class JudgeRequest(BaseModel):
    numbers: dict[str, Any]
    profile: str = "game_music"
    thresholds: dict[str, Any] | None = None


def create_app(settings: Settings | None = None, engine=None) -> FastAPI:
    settings = settings or Settings.from_env()
    real_engine = engine is None
    engine = engine or Engine(settings)
    gate = Gate(settings.max_queue)

    @asynccontextmanager
    async def lifespan(app):
        if real_engine and settings.preload:
            from . import tagger
            threading.Thread(target=tagger.load, name="model-preload", daemon=True).start()
        yield

    app = FastAPI(title="audio-analyzer", version=__import__("audio_analyzer").__version__,
                  lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def require_token(request: Request) -> None:
        if not settings.token:
            return  # no token set: open (the command line and a service on a private network need none)
        header = request.headers.get("authorization", "")
        supplied = header[7:] if header.lower().startswith("bearer ") else ""
        if not settings.token or not hmac.compare_digest(supplied.encode(), settings.token.encode()):
            raise HTTPException(status_code=401, detail="missing or wrong token",
                                headers={"WWW-Authenticate": "Bearer"})

    def fail(status: int, code: str, message: str) -> JSONResponse:
        return JSONResponse(status_code=status, content={"error": message, "code": code})

    async def guarded(fn, *args):
        """Run `fn` in the line and turn the service's own errors into JSON answers."""
        try:
            return await gate.run(fn, *args)
        except Busy:
            response = fail(503, "busy", "The analyzer has a full queue; try again shortly.")
            response.headers["Retry-After"] = "30"
            return response
        except profiles.UnknownProfile as exc:
            return fail(422, "unknown_profile", str(exc))
        except judge.NumbersError as exc:
            return fail(422, "bad_numbers", str(exc))
        except audio.HostNotAllowed as exc:
            return fail(422, "host_not_allowed", str(exc))
        except audio.AudioError as exc:
            return fail(422, "audio_error", str(exc))

    @app.get("/health")
    async def health():
        info = engine.health()
        info["status"] = "ok" if info["model_loaded"] else "loading"
        info["queue"] = gate.waiting
        return info

    @app.post("/v1/analyze", dependencies=[Depends(require_token)])
    async def analyze(body: AnalyzeRequest):
        return await guarded(engine.analyze_url, body.url, body.profile, body.thresholds, body.max_windows)

    @app.post("/v1/analyze/upload", dependencies=[Depends(require_token)])
    async def analyze_upload(request: Request, profile: str = "game_music",
                             max_windows: int | None = Query(default=None, ge=1, le=200)):
        limit = settings.max_download_mb * 1024 * 1024
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            return fail(413, "too_large", f"Upload is larger than {settings.max_download_mb} MB.")
        data = bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data) > limit:
                return fail(413, "too_large", f"Upload is larger than {settings.max_download_mb} MB.")
        if not data:
            return fail(422, "audio_error", "The request body is empty.")
        return await guarded(engine.analyze_bytes, bytes(data), profile, None, max_windows)

    @app.post("/v1/judge", dependencies=[Depends(require_token)])
    async def judge_numbers(body: JudgeRequest):
        return await guarded(engine.judge, body.numbers, body.profile, body.thresholds)

    app.state.gate = gate
    app.state.settings = settings
    return app
