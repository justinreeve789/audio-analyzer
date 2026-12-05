"""Listening to many tracks from the command line: what is found, what is remembered, what survives a bad file.
The engine is a stand-in (no model), except in the last tests, which run the real command with a fake tagger."""

import json
import threading
import time

import numpy as np
import pytest

from audio_analyzer import NUMBERS_SCHEMA, audio, batch, cli, tagger
from conftest import render, write_wav


def numbers_for(name):
    return {"schema": NUMBERS_SCHEMA, "model": "fake", "duration": 62.0, "truncated": False, "name": name}


class FakeEngine:
    """Listening takes a moment; "bad" files cannot be decoded; "loud" ones are rejected."""

    def __init__(self):
        self.loaded, self.heard, self.judged = [], [], []
        self.on_numbers = None

    def load(self, source):
        self.loaded.append(source)
        if "bad" in source:
            raise audio.AudioError(f"Could not decode audio: {source}")
        return source

    def numbers(self, sound, max_windows=None):
        self.heard.append(sound)
        if self.on_numbers:
            self.on_numbers(sound)
        return numbers_for(sound)

    def result(self, numbers, profile, thresholds=None, elapsed=0.0):
        self.judged.append((numbers["name"], profile, thresholds))
        loud = "loud" in numbers["name"]
        return {"verdict": "reject" if loud else "accept", "reasons": ["vocals (0.6)"] if loud else [],
                "intensity": {"score": 0.2, "band": "calm", "mood": "calm"}, "classification": {"vocals": 0.6 if loud else 0.0, "instrumental": not loud},
                "numbers": numbers, "duration_ms": 62000, "analyzer_version": "t"}


@pytest.fixture
def folder(tmp_path):
    for name in ["b.mp3", "a.wav", "notes.txt", "sub/c.flac", "sub/deeper/d.ogg", "sub/readme.md"]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    return tmp_path


@pytest.fixture(autouse=True)
def model_name(monkeypatch):
    monkeypatch.setattr(tagger, "model_id", lambda: "fake-model")


def run(engine, items, **kwargs):
    seen = []
    summary = batch.run(engine, items, seen.append, profile="game_music", **kwargs)
    return summary, seen


# --- what to listen to ---------------------------------------------------------------------

def test_a_folder_is_searched_in_name_order_for_audio_only(folder):
    items = batch.expand([str(folder)])
    assert [i.source.removeprefix(str(folder) + "/") for i in items] == ["a.wav", "b.mp3", "sub/c.flac", "sub/deeper/d.ogg"]
    assert not any(i.error for i in items)


def test_files_urls_and_missing_things_are_kept_in_order_and_each_once(folder):
    items = batch.expand([str(folder / "b.mp3"), "https://x/y.mp3", str(folder / "b.mp3"), str(folder / "nope.mp3"), str(folder / "notes.txt"), "https://x/y.mp3"])
    assert [i.source for i in items] == [str(folder / "b.mp3"), "https://x/y.mp3", str(folder / "nope.mp3"), str(folder / "notes.txt")]
    assert items[2].code == "not_found" and "not found" in items[2].error
    assert items[3].error is None, "a file named outright is tried whatever it is called"


def test_a_folder_with_no_audio_is_an_error_not_silence(tmp_path):
    (tmp_path / "x.txt").write_text("hi")
    [item] = batch.expand([str(tmp_path)])
    assert item.code == "not_found" and "No audio files" in item.error


def test_a_list_skips_blank_lines_and_comments():
    assert batch.read_list(["a.mp3\n", "\n", "  # no\n", " b.mp3 \n"]) == ["a.mp3", "b.mp3"]


# --- the run -------------------------------------------------------------------------------

def test_every_track_is_answered_in_order_and_a_bad_one_does_not_stop_the_rest(folder):
    items = [batch.Item(s) for s in ["a.mp3", "bad.mp3", "loud.mp3", "z.mp3"]] + [batch.Item("gone.mp3", "File not found: gone.mp3", "not_found")]
    summary, seen = run(FakeEngine(), items, cache=None)
    assert [r["source"] for r in seen] == ["a.mp3", "bad.mp3", "loud.mp3", "z.mp3", "gone.mp3"]
    assert [r.get("verdict") or r["code"] for r in seen] == ["accept", "audio_error", "reject", "accept", "not_found"]
    assert (summary.accepted, summary.rejected, summary.failed, summary.total) == (2, 1, 2, 5)
    assert "Could not decode" in seen[1]["error"]


def test_an_unexpected_failure_is_one_error_record(folder):
    engine = FakeEngine()
    engine.on_numbers = lambda s: (_ for _ in ()).throw(RuntimeError("boom")) if s == "x.mp3" else None
    summary, seen = run(engine, [batch.Item("x.mp3"), batch.Item("y.mp3")], cache=None)
    assert seen[0]["code"] == "internal" and "boom" in seen[0]["error"]
    assert seen[1]["verdict"] == "accept" and summary.failed == 1


def test_the_next_track_is_loaded_while_this_one_is_listened_to():
    engine = FakeEngine()
    overlapped = []

    def while_listening(sound):
        if sound == "one.mp3":
            deadline = time.time() + 5
            while "two.mp3" not in engine.loaded and time.time() < deadline:
                time.sleep(0.01)
            overlapped.append("two.mp3" in engine.loaded)

    engine.on_numbers = while_listening
    run(engine, [batch.Item("one.mp3"), batch.Item("two.mp3")], cache=None, prefetch=1)
    assert overlapped == [True]


def test_only_so_many_tracks_are_loaded_ahead():
    engine = FakeEngine()
    ahead = []
    engine.on_numbers = lambda s: (time.sleep(0.05), ahead.append(len(engine.loaded) - len(engine.heard)))
    run(engine, [batch.Item(f"{n}.mp3") for n in range(5)], cache=None, prefetch=1)
    assert max(ahead) <= 2  # the one being listened to, and one ahead


def test_fail_fast_stops_at_the_first_failure():
    summary, seen = run(FakeEngine(), [batch.Item(s) for s in ["a.mp3", "bad.mp3", "c.mp3"]], cache=None, fail_fast=True)
    assert [r["source"] for r in seen] == ["a.mp3", "bad.mp3"] and summary.skipped == 1


def test_ctrl_c_keeps_what_was_done_and_says_it_stopped():
    engine = FakeEngine()

    def interrupt(sound):
        if sound == "b.mp3":
            raise KeyboardInterrupt

    engine.on_numbers = interrupt
    summary, seen = run(engine, [batch.Item(s) for s in ["a.mp3", "b.mp3", "c.mp3"]], cache=None)
    assert [r["source"] for r in seen] == ["a.mp3"]
    assert summary.interrupted and summary.skipped == 2 and "stopped early" in summary.line()


def test_a_bad_profile_fails_before_anything_is_read():
    engine = FakeEngine()
    with pytest.raises(Exception):
        batch.run(engine, [batch.Item("a.mp3")], lambda r: None, profile="karaoke")
    assert engine.loaded == []


# --- remembering ---------------------------------------------------------------------------

def test_a_track_heard_before_is_not_listened_to_again(folder, tmp_path):
    cache = batch.Cache(str(tmp_path / "cache"), None, 900.0)
    items = batch.expand([str(folder / "a.wav"), str(folder / "b.mp3")])
    first = FakeEngine()
    run(first, items, cache=cache)
    assert len(first.heard) == 2
    second = FakeEngine()
    summary, seen = run(second, items, cache=cache)
    assert second.loaded == [] and second.heard == [] and summary.cached == 2
    assert all(r["cached"] for r in seen)


def test_judging_again_with_another_profile_or_cutoffs_costs_no_listening(folder, tmp_path):
    cache = batch.Cache(str(tmp_path / "cache"), None, 900.0)
    items = batch.expand([str(folder / "a.wav")])
    run(FakeEngine(), items, cache=cache)
    engine = FakeEngine()
    seen = []
    batch.run(engine, items, seen.append, profile="piano", thresholds={"band_calm": 0.3}, cache=cache)
    assert engine.heard == [] and engine.judged == [(numbers_for(str(folder / "a.wav"))["name"], "piano", {"band_calm": 0.3})]


def test_a_renamed_file_is_still_known_but_other_settings_are_not(folder, tmp_path):
    cache = batch.Cache(str(tmp_path / "cache"), None, 900.0)
    run(FakeEngine(), batch.expand([str(folder / "a.wav")]), cache=cache)
    (folder / "a.wav").rename(folder / "renamed.wav")
    again = FakeEngine()
    run(again, batch.expand([str(folder / "renamed.wav")]), cache=cache)
    assert again.heard == []
    windows = FakeEngine()
    run(windows, batch.expand([str(folder / "renamed.wav")]), cache=batch.Cache(str(tmp_path / "cache"), 3, 900.0))
    assert len(windows.heard) == 1, "listening to fewer windows is another answer"
    (folder / "renamed.wav").write_bytes(b"changed")
    changed = FakeEngine()
    run(changed, batch.expand([str(folder / "renamed.wav")]), cache=cache)
    assert len(changed.heard) == 1, "a file whose content changed is listened to again"


def test_a_damaged_cache_entry_is_listened_to_again(folder, tmp_path):
    cache = batch.Cache(str(tmp_path / "cache"), None, 900.0)
    items = batch.expand([str(folder / "a.wav")])
    run(FakeEngine(), items, cache=cache)
    for entry in (tmp_path / "cache").rglob("*.json"):
        entry.write_text("{ half a file")
    engine = FakeEngine()
    run(engine, items, cache=cache)
    assert len(engine.heard) == 1


def test_a_cache_that_cannot_be_written_only_costs_time(folder, tmp_path):
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the folder should be")
    summary, _ = run(FakeEngine(), batch.expand([str(folder / "a.wav")]), cache=batch.Cache(str(blocked), None, 900.0))
    assert summary.accepted == 1


# --- how answers are written ---------------------------------------------------------------

RECORDS = [
    {"source": "/music/calm.mp3", "verdict": "accept", "reasons": [], "intensity": {"score": 0.21, "band": "calm", "mood": "tender"},
     "classification": {"vocals": 0.01, "instrumental": True}, "duration_ms": 64000, "numbers": {"schema": 1}, "cached": True},
    {"source": "/music/song.mp3", "verdict": "reject", "reasons": ["vocals (0.59)", "speech"], "intensity": None, "classification": {"vocals": 0.59, "instrumental": False}, "duration_ms": 200000},
    {"source": "/music/broken.mp3", "error": "Could not decode audio", "code": "audio_error"},
]


def written(kind, **kwargs):
    import io
    out = io.StringIO()
    writer = batch.writer_for(kind, out, **kwargs)
    for record in RECORDS:
        writer.write(record)
    writer.close()
    return out.getvalue()


def test_jsonl_is_one_object_a_line_without_the_numbers_unless_asked():
    lines = [json.loads(line) for line in written("jsonl").splitlines()]
    assert len(lines) == 3 and "numbers" not in lines[0] and lines[2]["code"] == "audio_error"
    assert "numbers" in json.loads(written("jsonl", with_numbers=True).splitlines()[0])


def test_json_is_one_array():
    assert [r["source"] for r in json.loads(written("json"))] == ["/music/calm.mp3", "/music/song.mp3", "/music/broken.mp3"]


def test_csv_opens_in_a_spreadsheet():
    import csv
    import io
    rows = list(csv.DictReader(io.StringIO(written("csv"))))
    assert rows[0]["result"] == "accept" and rows[0]["band"] == "calm" and rows[0]["seconds"] == "64.0" and rows[0]["cached"] == "True"
    assert rows[1]["why"] == "vocals (0.59); speech" and rows[2]["result"] == "error" and rows[2]["why"] == "Could not decode audio"


def test_the_table_has_a_line_a_track_and_says_why_one_was_turned_away():
    text = written("table")
    assert text.splitlines()[0].startswith("       band")
    assert "accept " in text and "calm" in text and "1:04" in text and "(cached)" in text
    assert "vocals (0.59); speech" in text and "Could not decode audio" in text


def test_only_filters_by_outcome():
    assert [batch.only("reject", r) for r in RECORDS] == [False, True, False]
    assert [batch.only("error", r) for r in RECORDS] == [False, False, True]
    assert all(batch.only(None, r) for r in RECORDS)


# --- the command, with the real engine and a stand-in for the tagging model -----------------

@pytest.fixture
def fake_tagger(monkeypatch, labels):
    def tag(mono, sr, max_windows=None, batch_size=4):
        windows = len(tagger.window_starts(int(len(mono) * tagger.MODEL_SR / sr), max_windows))
        probabilities = np.full((windows, len(labels)), 0.001, dtype=np.float32)
        probabilities[:, labels.index("Piano")] = 0.6
        probabilities[:, labels.index("Music")] = 0.85
        return {"labels": labels, "probabilities": probabilities, "window_times": [(i * 10.24, (i + 1) * 10.24) for i in range(windows)]}

    monkeypatch.setattr(tagger, "tag", tag)
    monkeypatch.setattr(tagger, "labels", lambda: labels)
    monkeypatch.setattr(tagger, "model_id", lambda: "fake-model")


@pytest.fixture
def music(tmp_path):
    folder = tmp_path / "music"
    folder.mkdir()
    write_wav(folder / "one.wav", render(100, 4, 12))
    write_wav(folder / "two.wav", render(90, 4, 12, minor=True))
    (folder / "broken.mp3").write_bytes(b"this is not audio at all")
    return folder


def command(capsys, *argv):
    code = cli.main(["analyze", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_the_command_lists_a_folder_and_says_some_could_not_be_heard(fake_tagger, music, tmp_path, capsys):
    code, out, err = command(capsys, str(music), "--cache-dir", str(tmp_path / "c"), "--format", "jsonl")
    records = [json.loads(line) for line in out.splitlines()]
    assert [r["source"].rsplit("/", 1)[1] for r in records] == ["broken.mp3", "one.wav", "two.wav"]
    assert [r.get("verdict") or r["code"] for r in records] == ["audio_error", "accept", "accept"]
    assert code == 1, "a track that could not be heard is a partial failure"
    assert "2 accepted" in err and "1 failed" in err


def test_a_second_run_comes_from_the_cache_and_can_be_judged_another_way(fake_tagger, music, tmp_path, capsys):
    cache = str(tmp_path / "c")
    command(capsys, str(music / "one.wav"), "--cache-dir", cache)
    code, out, _ = command(capsys, str(music / "one.wav"), "--cache-dir", cache, "--thresholds", '{"band_calm": 0.0}')
    record = json.loads(out)
    assert code == 0 and record["cached"] is True and record["intensity"]["band"] != "calm"


def test_output_to_a_file_in_csv_with_only(fake_tagger, music, tmp_path, capsys):
    target = tmp_path / "out.csv"
    code, out, _ = command(capsys, str(music), "--no-cache", "--format", "csv", "-o", str(target), "--only", "accept", "-q")
    lines = target.read_text().splitlines()
    assert out == "" and lines[0].startswith("source,result") and len(lines) == 3 and code == 1


def test_a_list_from_a_file(fake_tagger, music, tmp_path, capsys):
    listing = tmp_path / "list.txt"
    listing.write_text(f"# my tracks\n{music / 'one.wav'}\n\n{music / 'two.wav'}\n")
    code, out, _ = command(capsys, "--list", str(listing), "--no-cache", "-q")
    assert code == 0 and len(out.splitlines()) == 2


def test_mistakes_in_the_command_exit_with_2(fake_tagger, capsys, tmp_path):
    assert command(capsys)[0] == 2
    assert command(capsys, "x.mp3", "--thresholds", "not json")[0] == 2
    assert command(capsys, "x.mp3", "--thresholds", "[1]")[0] == 2
    assert command(capsys, "--list", str(tmp_path / "missing.txt"))[0] == 2


def test_a_missing_file_is_an_error_record_and_exit_1(fake_tagger, capsys, tmp_path):
    code, out, err = command(capsys, str(tmp_path / "nope.mp3"), "--no-cache", "-q")
    assert code == 1 and json.loads(out)["code"] == "not_found"


def test_the_model_is_not_needed_when_everything_is_remembered(fake_tagger, music, tmp_path, capsys, monkeypatch):
    cache = str(tmp_path / "c")
    command(capsys, str(music / "one.wav"), "--cache-dir", cache)

    def never(*a, **k):
        raise AssertionError("the model was used")

    monkeypatch.setattr(tagger, "tag", never)
    code, out, _ = command(capsys, str(music / "one.wav"), "--cache-dir", cache)
    assert code == 0 and json.loads(out)["cached"] is True
