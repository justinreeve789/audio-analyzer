# audio-analyzer

Listens to a track and says what is in it: is there a voice, is it music, how intense is it,
what is the mood. A small internal HTTP service, extracted from
[piano-radio](https://github.com/justinreeve789/piano-radio)'s analyzer so that QuestLab and
piano-radio can share one copy of the model.

It does one thing: **one track in, one answer out.** It has no database, no schedule and no
knowledge of where tracks come from. The caller (QuestLab's nightly sync, piano-radio's
crawler) decides what to send and keeps what comes back.

```
QuestLab ──POST /v1/analyze {url, profile}──▶  audio-analyzer
         ◀── verdict, reasons, intensity, numbers ──
         (stores the numbers; later, to change a cutoff:)
         ──POST /v1/judge {numbers, profile, thresholds}──▶  (no audio, instant)
```

## Profiles

A profile is a question. The same audio can be asked more than one.

| Profile | Asks | Verdicts |
|---|---|---|
| `game_music` (QuestLab) | Is this instrumental music, and how intense is it? | `accept` / `reject` |
| `piano` (piano-radio) | Is this piano music without vocals, and is it solo? | `accept` / `review` / `reject` |

### `game_music`

- **Instrumental only.** Any voice rejects the track: singing, choir, humming, chant, opera,
  rap, speech. There is no "review" band; a borderline track is left out. The cutoff is 0.08
  on the sustained vocals score (piano-radio rejects at 0.15 and holds 0.08 to 0.15 for a
  person to check). A single sung window of 0.15 or more also rejects.
- **Not music** (a sound effect, a recording of rain) rejects.
- **Intensity** is reported for every accepted track as `intensity.score` (0 to 1),
  `intensity.band` (`calm` under 0.35, `moderate` under 0.48, `intense` above), `mood`
  (`calm`, `neutral`, `tender`, `sad`, `joyful`, `mysterious`, `tense`) and the seven readings
  it was built from (`parts`). Only the extreme (0.80 and up) is rejected; the caller picks
  the band it wants for each use.

The score is a weighted sum of: integrated loudness, how far the level swings, tempo (only
when the pulse is clear), brightness, notes per second, the share of the track with drums or
hit percussion, and the tagging model's *Scary / Angry / Exciting music* classes. The weights
and ramps are in `profiles/game_music.py`.

**These are a starting point, not a fit.** See [Tuning the intensity bands](#tuning-the-intensity-bands).

### `piano`

piano-radio's `classify.py` verdict logic, unchanged and with its tests ported, so the two
give the same answers for the same audio.

## API

Everything under `/v1` needs `Authorization: Bearer <token>`. `/health` does not.

### `POST /v1/analyze`

```json
{ "url": "https://cdn.freesound.org/previews/746/746329_1234-hq.mp3",
  "profile": "game_music",
  "thresholds": { "band_calm": 0.3 },
  "max_windows": null }
```

`thresholds` and `max_windows` are optional. The service fetches the file itself, listens,
deletes it, and returns:

```jsonc
{
  "profile": "game_music",
  "verdict": "accept",                      // or "reject"
  "reasons": [],                            // why it was rejected
  "intensity": { "score": 0.30, "band": "calm", "mood": "calm", "parts": { "loudness": 0.22, ... } },
  "classification": { "vocals": 0.0, "speech": 0.0, "music": 0.86, "instrumental": true, ... },
  "features": { "energy": 0.21, "valence": 0.4, "tempo": 128.0, "loudness": -26.1, ... },
  "extended": { "dynamic_range_db": ..., "brightness_hz": ..., ... },
  "numbers": { "schema": 1, ... },          // keep this: it is what /v1/judge takes
  "analyzer_version": "0.1.0", "model": "MIT/ast-finetuned-audioset-10-10-0.4593",
  "duration_ms": 60075, "truncated": false, "elapsed_seconds": 9.4
}
```

### `POST /v1/analyze/upload?profile=game_music`

The same, with the audio file as the raw request body, for files that are not at an allowed URL.

### `POST /v1/judge`

```json
{ "numbers": { "...": "the numbers block saved from an earlier /v1/analyze" },
  "profile": "game_music", "thresholds": { "vocals_reject": 0.06 } }
```

Re-judges stored numbers. No audio, no download, milliseconds. Use it to apply new cutoffs to a
whole catalogue without listening to a single track again. Numbers are a few kilobytes of
plain JSON (about 2 KB for a one-minute track, 6 KB for five minutes); store them in a JSON column. Numbers made
under an older `schema` are refused with `bad_numbers`: analyse that track again.

### `GET /health`

`status` (`ok`, or `loading` while the model loads at startup), versions, the model, the queue
length, and `missing_labels` (class names the profiles use that the model lacks; should be
empty).

### Errors

JSON, `{"error": "...", "code": "..."}`: `401`; `422` with `unknown_profile`,
`host_not_allowed`, `audio_error` (could not fetch or decode), `bad_numbers`; `413`
`too_large`; `503` `busy` with `Retry-After: 30`.

### One at a time

An analysis is CPU-bound (roughly 5 to 25 seconds), so requests run one at a time. Up to
`AUDIO_ANALYZER_MAX_QUEUE` wait their turn (default 20); beyond that the service answers 503
and the caller should try again later. A caller that is down or busy at night simply leaves
the track pending for the next run.

## Security

- Listens on loopback, or on an internal Docker network. Never publish it on a public address.
- A shared bearer token is optional (`AUDIO_ANALYZER_TOKEN`, 16+ characters, compared in constant time).
  With none set, anyone who can reach the port can use the service: set one wherever the port is not private.
- The caller never chooses where the service connects to. A URL must be https, its host must be
  on `AUDIO_ANALYZER_ALLOWED_HOSTS` (default: Freesound), and a host that resolves to a
  private, loopback or link-local address is refused even if listed. Every redirect is checked
  the same way. Size and time are capped.
- Downloaded audio lives in a temporary directory and is deleted before the analysis starts;
  nothing is kept.
- Not defended: DNS rebinding between the address check and the connection. Acceptable for an
  internal service that only fetches from a short allow-list; keep the list short.
- No `/docs` or OpenAPI page is served.

## Running it

### Docker

```
cp .env.example .env            # optional: set AUDIO_ANALYZER_TOKEN
docker compose -f docker-compose.example.yml up --build
curl http://127.0.0.1:8765/health
```

The first start downloads the tagging model (about 350 MB) into the `/models` volume. About
1 to 2 GB of RAM while running. `AUDIO_ANALYZER_QUANTIZE=1` (set in the image) makes it nearly
twice as fast; scores move by a few hundredths. Build with `--build-arg WITH_YTDLP=1` to fetch
YouTube and SoundCloud (piano-radio).

**Reaching it from the app's container:** `localhost` inside a container is that container, so
a service bound to the *host's* `127.0.0.1` cannot be reached from it. Put both on one Docker
network and use `http://audio-analyzer:8765` (see `docker-compose.example.yml`).

### Without Docker

Python 3.10+ and `ffmpeg`.

```
python3 -m venv venv
venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
venv/bin/pip install -e '.[test]'
venv/bin/python -m audio_analyzer serve
```

### Command line

```
python -m audio_analyzer analyze song.mp3                      # a table, at a terminal
python -m audio_analyzer analyze ~/Music                       # a folder, searched for audio
python -m audio_analyzer analyze ~/Music --format csv -o music.csv --only accept
find . -name '*.mp3' | python -m audio_analyzer analyze --list - --fast
python -m audio_analyzer analyze URL --any-host --profile piano
python -m audio_analyzer judge numbers.json --thresholds '{"band_calm": 0.3}'
python -m audio_analyzer doctor                                # checks ffmpeg, the model, the class names
```

`analyze` takes files, folders, URLs and `--list FILE` (one a line; `-` is standard input). It needs no service,
no token and no network (except for URLs); the model is loaded once, and only if something needs it. Answers are
written as each track finishes, as a **table** (the default at a terminal), **jsonl** (one object a line: the
default when piped), **json** or **csv**; `-o FILE` writes them to a file, `--only accept|reject|error` filters.

```
       band      mood        score  vocals  length   track
accept calm      tender       0.21    0.01    1:04   Slow Morning.mp3
reject -         -               -    0.59    3:20   Song.mp3
       vocals (0.59); speech
error  -         -               -       -       -   broken.mp3
       Could not decode audio: no audio stream
```

- **Remembered.** What the model hears (the *numbers*) is kept in `~/.cache/audio-analyzer` (`AUDIO_ANALYZER_CACHE_DIR`
  or `--cache-dir`), keyed by the file's content, so a renamed file is still known. Running a folder again, or with
  another `--profile` or `--thresholds`, only judges the stored numbers: about a second for any number of tracks.
  `--no-cache` turns it off. A different model, `--fast`, `--max-windows` or analyzer version is a different entry.
- **Fast.** The next track is decoded or downloaded while the current one is listened to (`--prefetch`).
  `--fast` runs the model with 8-bit weights, nearly twice as fast. `--max-windows N` listens to at most N ten
  second windows of each track. `--threads N` sets the model's CPU threads.
- **Robust.** A track that cannot be decoded is an error line, not the end of the run. Ctrl-C stops cleanly with
  what was done written and a summary; run it again and everything done is remembered. `--fail-fast` stops at the
  first failure. `| head` ends quietly.
- **Exit status:** 0 every track was listened to (a rejection is an answer, not a failure), 1 some could not be,
  2 a mistake in the command, 130 stopped with Ctrl-C.

## Configuration

See `.env.example`. All variables start with `AUDIO_ANALYZER_`; piano-radio's old
`PIANO_ANALYZER_*` names for the model settings are still read.

## How it did on real tracks

The 19 Freesound previews below (CC0 / CC-BY, 30 to 180 s) were the first real audio it was
run on, picked by searching for words like "calm ambient pad", "dubstep drop" and "choir".
Intensity is the 0-1 score for accepted tracks.

| Track | Verdict | Intensity | Band |
|---|---|---|---|
| [Live] Temperament (Piano) | accept | 0.11 | calm |
| Ambient, Pad - Ionosphere | accept | 0.15 | calm |
| Sad heaven piano #3 | accept | 0.17 | calm |
| Concert Hall Tension Ambience | accept | 0.28 | calm |
| Rainy days (Acoustic) | accept | 0.29 | calm |
| Ambient, Pad Piano - Event Horizon | accept | 0.30 | calm |
| Epic Movie Ending (BBC Symphony) | accept | 0.30 | calm |
| hi8mm analog recording of music box | accept | 0.31 | calm |
| April Showers: Sweet Lo-Fi Piano | accept | 0.32 | calm |
| Dancing Ducks Music Box | accept | 0.38 | moderate |
| cinematic_drum_loop_paradoxical | accept | 0.42 | moderate |
| Sahara - 1 Min. Dubstep Loop | accept | 0.51 | intense |
| more Suspense | accept | 0.52 | intense |
| I Miss Robots Tuned Vox | **reject**: vocals (0.59), speech, not music | | |
| CHOIR Serbian Orthodox Ambience (x2) | **reject**: vocals (0.86, 0.78), speech | | |
| PulseFuel Gummies (narration) | **reject**: speech (0.87), not music | | |
| Maggie's Diner Documentary Narration | **reject**: speech (0.80), not music | | |
| [SFX Hit] drop/bomb effect | **reject**: not clearly music (0.18) | | |

What this shows, and does not:

- **The voice gate behaves.** Every voice, choir and spoken track was rejected, and the sound
  effect was rejected as "not music". The 6 voiced tracks scored 0.59 to 0.87 against the 0.08
  cutoff, so there is a wide gap; the risk is the other way, instrumentals that get rejected,
  which this sample was too small to measure.
- **The ends separate, the middle does not.** Quiet piano and pads sit at 0.11 to 0.17 and the
  dubstep and suspense tracks at 0.5 and up. Between 0.28 and 0.42 the score cannot tell a
  soft lo-fi piano from the orchestral "Epic Movie Ending" (scored calm, and it is not).
  Loudness and tempo are the readings that move most; the model's mood classes only fired for
  the suspense cue.
- **Weak readings.** Notes per second reads high on ambient pads (onset detection finds
  "notes" in a swell), and tempo reports 100 to 130 BPM on beatless pads. Both are discounted
  only when the pulse confidence is low.
- The cutoffs `band_moderate` 0.48 and `intensity_reject` 0.80 were set from this table.
  That is 19 tracks chosen by one person: treat the bands as provisional.

## Tuning the intensity bands

Nobody has labelled any tracks yet, so the cutoffs (0.35 and 0.48) and the weights are guesses
that look sensible on the few tracks they have been tried on (see below). To tune them:

1. Analyse 50 to 100 tracks and keep each one's `numbers`.
2. Listen, and label each `calm`, `moderate` or `intense`.
3. For each label, look at the `intensity.score` distribution. Move `band_calm` and
   `band_moderate` to where the labels separate, using `/v1/judge` with `thresholds`: instant,
   and no re-listening.
4. If one reading misleads (for example brightness marking every bell as intense), lower its
   weight with `thresholds: {"weights": {"brightness": 0.05}}`.
5. Make the new values the defaults in `profiles/game_music.py` and bump nothing: defaults live
   in code, numbers do not change.

## Not here yet

- **Calibration** of the perceptual features to Spotify's scale (piano-radio's
  `music:calibrate`). `features` here are the formula estimates, which is all QuestLab uses.
  piano-radio keeps its own analyzer until this is ported.
- **Result cache** on disk. The service is stateless on purpose; callers store `numbers`.

## Tests

```
pip install -e '.[test]' && pytest
AUDIO_ANALYZER_RUN_MODEL=1 pytest tests/test_model.py   # with the real model (downloads it once)
```

The suite needs no model or network: the signal processing is real, the tagging model is
replaced by a stand-in, and downloads come from a local server.

## Licence

[MIT](LICENSE). The libraries it uses are under their own permissive licences (torch: BSD;
transformers, FastAPI's dependencies: Apache-2.0 or MIT; librosa: ISC; pyloudnorm: MIT). The
tagging model is downloaded from Hugging Face on first start, not included in this repository,
and is published under the BSD-3-Clause licence. Check the model's page if that matters to you.

## Credits

The analyzer (`dsp.py`, `tagger.py`, the class groups and the piano verdict) was written for
piano-radio. The tagging model is
[MIT/ast-finetuned-audioset-10-10-0.4593](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593)
(Audio Spectrogram Transformer, trained on AudioSet).
