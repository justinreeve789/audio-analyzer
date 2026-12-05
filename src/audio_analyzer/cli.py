"""Command line.

    python -m audio_analyzer serve                         run the HTTP service
    python -m audio_analyzer analyze SOURCE [...]          files, folders, URLs: a table, or one JSON object a line
    python -m audio_analyzer judge NUMBERS.json            re-judge stored numbers
    python -m audio_analyzer doctor                        check the installation
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys

from . import NUMBERS_SCHEMA, __version__, batch, profiles
from .config import Settings


def cmd_serve(args) -> int:
    import uvicorn

    from .api import create_app

    settings = Settings.from_env()
    problems = settings.problems()
    if problems:
        for problem in problems:
            print("error:", problem, file=sys.stderr)
        return 2
    uvicorn.run(create_app(settings), host=args.host or settings.host, port=args.port or settings.port,
                log_level="info")
    return 0


def cmd_analyze(args) -> int:
    """Listen to files, folders and URLs. See batch.py for what makes a long run cheap and safe."""
    import os

    from . import batch, tagger
    from .engine import Engine

    # Exit codes: 0 every track was listened to (a rejection is an answer, not a failure), 1 some could not be,
    # 2 nothing could be started (a mistake in the command), 130 stopped with Ctrl-C.
    try:
        thresholds = json.loads(args.thresholds) if args.thresholds else None
        if thresholds is not None and not isinstance(thresholds, dict):
            raise ValueError("not an object")
    except ValueError as exc:
        print(f"error: --thresholds must be a JSON object ({exc}).", file=sys.stderr)
        return 2

    sources = list(args.sources)
    for listed in args.list or []:
        try:
            if listed == "-":
                sources += batch.read_list(sys.stdin)
            else:
                with open(listed, encoding="utf-8") as handle:
                    sources += batch.read_list(handle)
        except OSError as exc:
            print(f"error: cannot read the list {listed}: {exc.strerror or exc}.", file=sys.stderr)
            return 2
    if not sources:
        print("error: nothing to listen to. Give files, folders or URLs, or a list with --list FILE.", file=sys.stderr)
        return 2

    # Settings that have to be known before the model is loaded.
    if args.fast:
        os.environ["AUDIO_ANALYZER_QUANTIZE"] = "1"
    if args.threads:
        os.environ["AUDIO_ANALYZER_THREADS"] = str(args.threads)

    settings = Settings.from_env()
    # On the command line you are the caller: URLs are fetched from any public host.
    settings.allowed_hosts = ("*",) if args.any_host else settings.allowed_hosts
    engine = Engine(settings)
    items = batch.expand(sources)
    cache = None if args.no_cache else batch.Cache(args.cache_dir or batch.default_cache_dir(), args.max_windows, settings.max_seconds)

    # Answers: to a file, or to the terminal (a table, when a person is reading; one JSON object a line, when a program is).
    to_terminal = not args.output and sys.stdout.isatty()
    fmt = args.format or ("table" if to_terminal else "jsonl")
    out = open(args.output, "w", encoding="utf-8", newline="") if args.output else sys.stdout
    writer = batch.writer_for(fmt, out, with_numbers=args.with_numbers, pretty=args.pretty)
    progress = batch.Progress(sys.stderr) if (sys.stderr.isatty() and not args.quiet and not (to_terminal and fmt == "table")) else None

    def emit(record: dict) -> None:
        if batch.only(args.only, record):
            writer.write(record)
        if progress is None and not args.quiet and "error" in record and not to_terminal:
            print(f"error: {record['source']}: {record['error']}", file=sys.stderr)

    try:
        summary = batch.run(engine, items, emit, profile=args.profile, thresholds=thresholds, max_windows=args.max_windows,
                            cache=cache, prefetch=args.prefetch, fail_fast=args.fail_fast, progress=progress)
        writer.close()
    except BrokenPipeError:
        # `| head`: the reader has had enough.
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())  # so exiting does not complain again
        except Exception:
            pass
        return 0
    finally:
        if progress:
            progress.clear()
        if args.output:
            out.close()
    if not args.quiet:
        print(summary.line(), file=sys.stderr)
    if summary.interrupted:
        return 130
    return 1 if summary.failed else 0


def cmd_judge(args) -> int:
    from .engine import Engine

    with open(args.numbers) as handle:
        numbers = json.load(handle)
    thresholds = json.loads(args.thresholds) if args.thresholds else None
    print(json.dumps(Engine(Settings.from_env()).judge(numbers, args.profile, thresholds),
                     indent=2 if args.pretty else None))
    return 0


def cmd_doctor(args) -> int:
    from . import groups, tagger

    checks = {"analyzer_version": __version__, "numbers_schema": NUMBERS_SCHEMA,
              "profiles": ", ".join(profiles.names())}
    checks["ffmpeg"] = shutil.which("ffmpeg") or "MISSING"
    checks["yt-dlp"] = shutil.which(Settings.from_env().ytdlp) or "not installed (only needed for ytdlp hosts)"
    try:
        names = tagger.labels()
        checks["model"] = f"{tagger.model_id()} ({len(names)} classes)"
        missing = groups.missing_labels(names)
        checks["missing_labels"] = ", ".join(missing) if missing else "none"
    except Exception as exc:
        checks["model"] = f"FAILED: {exc}"
    problems = Settings.from_env().problems()
    checks["service_settings"] = "; ".join(problems) if problems else "ok"
    print(json.dumps(checks, indent=2))
    return 1 if any("MISSING" in str(v) or "FAILED" in str(v) for v in checks.values()) else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="audio_analyzer", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="Run the HTTP service.")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    serve.set_defaults(run=cmd_serve)

    analyze = commands.add_parser(
        "analyze", help="Listen to files, folders and URLs.",
        description="Listen to audio files (any format ffmpeg reads), folders of them (searched for audio) and URLs, and say for "
                    "each whether it is instrumental music and how intense it is. What was heard is remembered, so running the "
                    "same folder again, or with another profile or cutoffs, is nearly instant. Exit status: 0 all listened to, "
                    "1 some could not be, 2 a mistake in the command, 130 stopped with Ctrl-C.",
        epilog="examples:\n  analyze song.mp3\n  analyze ~/Music --format csv -o music.csv\n  analyze ~/Music --only accept --fast\n"
               "  find . -name '*.mp3' | analyze --list - --format jsonl",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    analyze.add_argument("sources", nargs="*", metavar="SOURCE", help="Files, folders (searched for audio) and URLs.")
    analyze.add_argument("-l", "--list", action="append", metavar="FILE", help="A file with one source a line (# for comments); - reads them from standard input.")
    analyze.add_argument("--profile", default="game_music", choices=profiles.names())
    analyze.add_argument("--thresholds", help="JSON object overriding the profile's thresholds.")
    analyze.add_argument("--format", choices=sorted(batch.FORMATS), help="table (the default at a terminal), jsonl (the default otherwise), json or csv.")
    analyze.add_argument("-o", "--output", metavar="FILE", help="Write the answers to FILE instead of the terminal.")
    analyze.add_argument("--only", choices=["accept", "reject", "error"], help="Show only these answers.")
    analyze.add_argument("--max-windows", type=int, help="Listen to at most this many 10 second windows of each track: faster, but may miss a short vocal.")
    analyze.add_argument("--fast", action="store_true", help="Run the model with 8-bit weights: nearly twice as fast, scores move a little (kept apart in the cache).")
    analyze.add_argument("--threads", type=int, metavar="N", help="CPU threads for the model (default: torch's choice).")
    analyze.add_argument("--prefetch", type=int, default=1, metavar="N", help="Tracks decoded ahead while one is listened to (default 1; each holds up to 160 MB).")
    analyze.add_argument("--cache-dir", metavar="DIR", help="Where heard tracks are remembered (default ~/.cache/audio-analyzer, or AUDIO_ANALYZER_CACHE_DIR).")
    analyze.add_argument("--no-cache", action="store_true", help="Neither read nor write the cache.")
    analyze.add_argument("--fail-fast", action="store_true", help="Stop at the first track that cannot be listened to.")
    analyze.add_argument("-q", "--quiet", action="store_true", help="No progress and no summary.")
    analyze.add_argument("--with-numbers", action="store_true", help="Include the numbers block (what a caller stores to judge again later).")
    analyze.add_argument("--any-host", action="store_true", help="Fetch URLs from any public host.")
    analyze.add_argument("--pretty", action="store_true", help="Indent JSON.")
    analyze.set_defaults(run=cmd_analyze)

    judge = commands.add_parser("judge", help="Judge numbers saved from an earlier analysis.")
    judge.add_argument("numbers", help="JSON file holding the numbers block.")
    judge.add_argument("--profile", default="game_music", choices=profiles.names())
    judge.add_argument("--thresholds")
    judge.add_argument("--pretty", action="store_true")
    judge.set_defaults(run=cmd_judge)

    doctor = commands.add_parser("doctor", help="Check that everything needed is installed.")
    doctor.set_defaults(run=cmd_doctor)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
