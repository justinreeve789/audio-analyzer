"""Audio analyzer.

Listens to a track and reports what is in it: vocals, speech, instruments, mood, loudness,
tempo, key, and an intensity score. Each use is a *profile* (see `profiles/`): piano-radio
asks "is this piano music?", QuestLab asks "is this calm, instrumental background music?".

The service is stateless. `listen` turns audio into a small block of numbers; `judge` turns
those numbers into a verdict under a profile, with no audio involved. A caller can keep the
numbers and judge them again whenever the thresholds change.
"""

# Bump this when a change alters the numbers the analyzer produces. It is returned with
# every result, so a caller can find tracks measured by an older version and re-run them.
__version__ = "0.1.0"

# Bump this when the *shape* of the numbers block changes. `judge` refuses numbers made
# under another schema and says to analyse the track again.
NUMBERS_SCHEMA = 1
