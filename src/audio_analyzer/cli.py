"""Command line.

    python -m audio_analyzer serve                         run the HTTP service
    python -m audio_analyzer analyze FILE_OR_URL [...]     one JSON object per line
    python -m audio_analyzer judge NUMBERS.json            re-judge stored numbers
    python -m audio_analyzer doctor                        check the installation
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys

from . import NUMBERS_SCHEMA, __version__, profiles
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
    from . import audio
    from .engine import Engine

    settings = Settings.from_env()
    # On the command line you are the caller: URLs are fetched from any public host.
    settings.allowed_hosts = ("*",) if args.any_host else settings.allowed_hosts
    engine = Engine(settings)
    thresholds = json.loads(args.thresholds) if args.thresholds else None

    failures = 0
    for source in args.sources:
        try:
            if audio.is_url(source):
                result = engine.analyze_url(source, args.profile, thresholds, args.max_windows)
            else:
                result = engine.analyze_file(source, args.profile, thresholds, args.max_windows)
            if not args.with_numbers:
                result.pop("numbers", None)
        except Exception as exc:
            failures += 1
            result = {"source": source, "error": str(exc), "analyzer_version": __version__}
        print(json.dumps(result, indent=2 if args.pretty else None), flush=True)
    return 1 if failures == len(args.sources) and args.sources else 0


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

    analyze = commands.add_parser("analyze", help="Analyse files or URLs.")
    analyze.add_argument("sources", nargs="+")
    analyze.add_argument("--profile", default="game_music", choices=profiles.names())
    analyze.add_argument("--thresholds", help="JSON object overriding the profile's thresholds.")
    analyze.add_argument("--max-windows", type=int)
    analyze.add_argument("--with-numbers", action="store_true", help="Include the numbers block.")
    analyze.add_argument("--any-host", action="store_true", help="Fetch URLs from any public host.")
    analyze.add_argument("--pretty", action="store_true")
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
