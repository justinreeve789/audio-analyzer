"""Listening to many tracks from the command line.

What makes a batch cheap:

  * The model is loaded once, and only if something needs it.
  * What the model measures (the *numbers*) is kept on disk, keyed by the file's content and by everything that
    changes it (model, analyzer version, windows, length limit). A track heard before costs a hash and a file read;
    judging it again with another profile or other cutoffs is free.
  * While one track is being listened to (the CPU-bound part), the next is decoded or downloaded by another thread.

What makes it robust: one bad file is an error record, not the end of the run; output is written as each track
finishes (a long run that is stopped keeps what it did, and the next run takes up where it was); Ctrl-C ends it
cleanly with a summary; an unreadable cache entry is ignored.

Nothing here needs the model itself: `run` talks to an engine (engine.py) and tests give it a stand-in.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, TextIO

from . import NUMBERS_SCHEMA, __version__, audio, judge, profiles, tagger

# What a folder is searched for. A file named on the command line is tried whatever it is called.
AUDIO_EXTENSIONS = frozenset({
    ".mp3", ".wav", ".flac", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".wma", ".aif", ".aiff", ".aifc", ".mp4", ".webm", ".mka", ".caf",
})


@dataclass
class Item:
    """One thing to listen to: a file, a URL, or something that was asked for and cannot be had (`error`)."""

    source: str
    error: str | None = None
    code: str | None = None


# ---------------------------------------------------------------------------------------------------------
# what to listen to
# ---------------------------------------------------------------------------------------------------------

def read_list(handle: Iterable[str]) -> list[str]:
    """A list of sources, one a line. Blank lines and lines starting with # are skipped."""
    return [line.strip() for line in handle if line.strip() and not line.lstrip().startswith("#")]


def expand(sources: Iterable[str]) -> list[Item]:
    """Files, folders (searched, in name order, for audio files) and URLs, in the order given, each once."""
    items: list[Item] = []
    seen: set[str] = set()

    def add(item: Item, identity: str) -> None:
        if identity not in seen:
            seen.add(identity)
            items.append(item)

    for source in sources:
        if audio.is_url(source):
            add(Item(source), source)
        elif os.path.isdir(source):
            found = False
            for root, dirs, files in os.walk(source):
                dirs.sort()
                for name in sorted(files):
                    if Path(name).suffix.lower() in AUDIO_EXTENSIONS:
                        path = os.path.join(root, name)
                        found = True
                        add(Item(path), os.path.realpath(path))
            if not found:
                add(Item(source, f"No audio files in {source}", "not_found"), source)
        elif os.path.isfile(source):
            add(Item(source), os.path.realpath(source))
        else:
            add(Item(source, f"File not found: {source}", "not_found"), source)
    return items


# ---------------------------------------------------------------------------------------------------------
# remembering what was heard
# ---------------------------------------------------------------------------------------------------------

def default_cache_dir() -> str:
    explicit = os.environ.get("AUDIO_ANALYZER_CACHE_DIR")
    if explicit:
        return explicit
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "audio-analyzer")


class Cache:
    """The numbers of tracks already listened to. A file is identified by its content (so a renamed or moved file is
    still known), a URL by its address (the address is not fetched to find out)."""

    def __init__(self, directory: str, max_windows: int | None, max_seconds: float):
        self.directory = directory
        self.fingerprint = f"{NUMBERS_SCHEMA}|{__version__}|{tagger.model_id()}|{max_windows}|{max_seconds}"

    def key(self, source: str) -> str | None:
        try:
            if audio.is_url(source):
                what = hashlib.sha1(source.encode()).hexdigest()
            else:
                digest = hashlib.sha1()
                with open(source, "rb") as handle:
                    for chunk in iter(lambda: handle.read(1 << 20), b""):
                        digest.update(chunk)
                what = digest.hexdigest()
        except OSError:
            return None
        return hashlib.sha1(f"{self.fingerprint}|{what}".encode()).hexdigest()

    def _path(self, key: str) -> str:
        return os.path.join(self.directory, key[:2], key + ".json")

    def get(self, key: str | None) -> dict | None:
        if key is None:
            return None
        try:
            with open(self._path(key), encoding="utf-8") as handle:
                numbers = json.load(handle)
        except (OSError, ValueError):
            return None  # not there, or half written by something that was killed: listen again
        return numbers if isinstance(numbers, dict) and numbers.get("schema") == NUMBERS_SCHEMA else None

    def put(self, key: str | None, numbers: dict) -> None:
        if key is None:
            return
        path = self._path(key)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fd, temporary = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(numbers, handle, separators=(",", ":"))
            os.replace(temporary, path)  # whole or not at all
        except OSError:
            pass  # a cache that cannot be written is only slower


# ---------------------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------------------

@dataclass
class Summary:
    total: int = 0
    accepted: int = 0
    rejected: int = 0
    failed: int = 0
    cached: int = 0
    seconds: float = 0.0
    interrupted: bool = False
    skipped: int = 0  # not reached (a run stopped early)
    errors: list[str] = field(default_factory=list)

    @property
    def done(self) -> int:
        return self.accepted + self.rejected + self.failed

    def line(self) -> str:
        parts = [f"{self.done} of {self.total} listened to" if self.skipped else f"{self.total} tracks"]
        parts += [f"{self.accepted} accepted", f"{self.rejected} rejected"]
        if self.failed:
            parts.append(f"{self.failed} failed")
        if self.cached:
            parts.append(f"{self.cached} from the cache")
        text = ", ".join(parts) + f" in {self.seconds:.1f} s"
        return text + (" (stopped early)" if self.interrupted else "")


def failure(source: str, code: str, message: str) -> dict:
    return {"source": source, "error": message, "code": code, "analyzer_version": __version__}


def classify(exc: BaseException) -> tuple[str, str]:
    if isinstance(exc, audio.HostNotAllowed):
        return "host_not_allowed", str(exc)
    if isinstance(exc, audio.AudioError):
        return "audio_error", str(exc)
    if isinstance(exc, MemoryError):
        return "too_large", "Not enough memory to listen to this track."
    return "internal", f"{exc.__class__.__name__}: {exc}"


def run(engine, items: list[Item], emit: Callable[[dict], None], *, profile: str, thresholds: dict | None = None,
        max_windows: int | None = None, cache: Cache | None = None, prefetch: int = 1, fail_fast: bool = False,
        progress: Callable[[int, int, str], None] | None = None) -> Summary:
    """Listen to `items` in order, handing each answer to `emit` as soon as it is ready."""
    summary = Summary(total=len(items))
    started = time.time()
    profiles.get(profile)  # a bad profile fails before anything is read

    # Which tracks are already known, and which have to be listened to (those are loaded ahead, by another thread).
    keys: dict[int, str | None] = {}
    known: dict[int, dict] = {}
    for n, item in enumerate(items):
        if item.error or cache is None:
            continue
        keys[n] = cache.key(item.source)
        numbers = cache.get(keys[n])
        if numbers is not None:
            known[n] = numbers
    to_load = [n for n, item in enumerate(items) if not item.error and n not in known]

    loader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="load")
    futures: dict[int, object] = {}
    queue = list(to_load)

    def keep_ahead() -> None:
        while queue and len(futures) < max(1, prefetch):
            n = queue.pop(0)
            futures[n] = loader.submit(engine.load, items[n].source)

    try:
        keep_ahead()
        for n, item in enumerate(items):
            if progress:
                progress(n, len(items), item.source)
            began = time.time()
            if item.error:
                record = failure(item.source, item.code or "not_found", item.error)
            else:
                try:
                    if n in known:
                        numbers, was_cached = known[n], True
                    else:
                        sound = futures.pop(n).result()
                        keep_ahead()  # the next track is loaded while this one is listened to
                        numbers, was_cached = engine.numbers(sound, max_windows), False
                        del sound
                        if cache is not None:
                            cache.put(keys.get(n), numbers)
                    record = engine.result(numbers, profile, thresholds, time.time() - began)
                    record["cached"] = was_cached
                    record = {"source": item.source, **record}
                except (KeyboardInterrupt, SystemExit):
                    raise
                except Exception as exc:  # one bad track is one error record
                    record = failure(item.source, *classify(exc))
                    if n not in known and n in futures:
                        futures.pop(n, None)
                    keep_ahead()
            if "error" in record:
                summary.failed += 1
                summary.errors.append(f"{item.source}: {record['error']}")
            elif record.get("verdict") == "accept":
                summary.accepted += 1
            else:
                summary.rejected += 1
            summary.cached += 1 if record.get("cached") else 0
            emit(record)
            if fail_fast and "error" in record:
                summary.skipped = len(items) - n - 1
                break
    except KeyboardInterrupt:
        summary.interrupted = True
        summary.skipped = len(items) - summary.done
    finally:
        for future in futures.values():
            future.cancel()  # type: ignore[attr-defined]
        loader.shutdown(wait=False, cancel_futures=True)
        summary.seconds = time.time() - started
    return summary


# ---------------------------------------------------------------------------------------------------------
# writing answers
# ---------------------------------------------------------------------------------------------------------

def seconds_text(value: float | None) -> str:
    if value is None:
        return "-"
    total = int(round(value))
    return f"{total // 60}:{total % 60:02d}"


def row(record: dict) -> dict:
    """What a table or a spreadsheet shows of an answer."""
    intensity = record.get("intensity") or {}
    classification = record.get("classification") or {}
    return {
        "source": record["source"],
        "result": "error" if "error" in record else record.get("verdict", ""),
        "band": intensity.get("band"),
        "mood": intensity.get("mood"),
        "intensity": intensity.get("score"),
        "vocals": classification.get("vocals"),
        "instrumental": classification.get("instrumental"),
        "seconds": None if record.get("duration_ms") is None else round(record["duration_ms"] / 1000, 1),
        "cached": bool(record.get("cached")),
        "why": record.get("error") or "; ".join(str(r) for r in record.get("reasons") or []),
    }


class Writer:
    def __init__(self, out: TextIO, with_numbers: bool = False, pretty: bool = False):
        self.out, self.with_numbers, self.pretty = out, with_numbers, pretty

    def write(self, record: dict) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def close(self) -> None:
        self.out.flush()

    def _plain(self, record: dict) -> dict:
        return record if self.with_numbers else {k: v for k, v in record.items() if k != "numbers"}


class JsonLines(Writer):
    def write(self, record: dict) -> None:
        self.out.write(json.dumps(self._plain(record), indent=2 if self.pretty else None, ensure_ascii=False) + "\n")
        self.out.flush()


class JsonArray(Writer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records: list[dict] = []

    def write(self, record: dict) -> None:
        self.records.append(self._plain(record))

    def close(self) -> None:
        self.out.write(json.dumps(self.records, indent=2 if self.pretty else None, ensure_ascii=False) + "\n")
        self.out.flush()


class Csv(Writer):
    COLUMNS = ["source", "result", "band", "mood", "intensity", "vocals", "instrumental", "seconds", "cached", "why"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.writer = csv.DictWriter(self.out, fieldnames=self.COLUMNS, lineterminator="\n")
        self.writer.writeheader()

    def write(self, record: dict) -> None:
        self.writer.writerow({k: "" if v is None else v for k, v in row(record).items()})
        self.out.flush()


class Table(Writer):
    """Columns for people. The long part (the name, why it was turned away) comes last so it never pushes the rest about."""

    HEAD = f"{'':<7}{'band':<10}{'mood':<12}{'score':>5}  {'vocals':>6}  {'length':>6}   track"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.out.write(self.HEAD + "\n")

    def write(self, record: dict) -> None:
        r = row(record)

        def num(value, places=2):
            return "-" if value is None else f"{value:.{places}f}"

        name = r["source"] if len(r["source"]) <= 60 else "…" + r["source"][-59:]
        line = (f"{r['result']:<7}{(r['band'] or '-'):<10}{(r['mood'] or '-'):<12}{num(r['intensity']):>5}  {num(r['vocals']):>6}  "
                f"{seconds_text(r['seconds']):>6}   {name}{' (cached)' if r['cached'] else ''}")
        if r["why"] and r["result"] != "accept":
            line += f"\n{'':<7}{r['why']}"
        self.out.write(line + "\n")
        self.out.flush()


FORMATS = {"table": Table, "jsonl": JsonLines, "json": JsonArray, "csv": Csv}


def writer_for(name: str, out: TextIO, **kwargs) -> Writer:
    return FORMATS[name](out, **kwargs)


def only(kind: str | None, record: dict) -> bool:
    """Whether `--only accept|reject|error` lets an answer through."""
    if kind is None:
        return True
    return ("error" if "error" in record else record.get("verdict")) == kind


class Progress:
    """`[3/12] 1:20 left  name` on one line of the terminal's error output, for runs whose answers go elsewhere."""

    def __init__(self, stream: TextIO):
        self.stream, self.started, self.shown = stream, time.time(), False

    def __call__(self, n: int, total: int, source: str) -> None:
        elapsed = time.time() - self.started
        left = f" {seconds_text(elapsed / n * (total - n))} left" if n >= 2 else ""
        name = os.path.basename(source) if not audio.is_url(source) else source
        text = f"[{n + 1}/{total}]{left}  {name}"
        self.stream.write("\r\033[K" + text[:100])
        self.stream.flush()
        self.shown = True

    def clear(self) -> None:
        if self.shown:
            self.stream.write("\r\033[K")
            self.stream.flush()
