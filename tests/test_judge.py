"""Judging stored numbers: validation, repeatability, and thresholds that change the answer
without any audio being heard again."""

import copy
import json

import pytest

from audio_analyzer import NUMBERS_SCHEMA, judge, profiles


def test_judging_is_repeatable_and_does_not_change_the_numbers(make_tags, make_numbers):
    numbers = make_numbers(make_tags(12, Piano=0.5, Music=0.8))
    before = copy.deepcopy(numbers)
    assert judge.judge(numbers, "game_music") == judge.judge(numbers, "game_music")
    assert numbers == before


def test_numbers_survive_a_trip_through_json(make_tags, make_numbers):
    numbers = make_numbers(make_tags(12, Piano=0.5, Music=0.8))
    stored = json.loads(json.dumps(numbers))  # what QuestLab keeps in its database
    assert judge.judge(stored, "game_music") == judge.judge(numbers, "game_music")


def test_new_cutoffs_apply_to_old_numbers(make_tags, make_numbers):
    numbers = make_numbers(make_tags(12, Piano=0.5, Music=0.8, Singing=0.1))
    assert judge.judge(numbers, "game_music")["verdict"] == "reject"
    assert judge.judge(numbers, "game_music", {"vocals_reject": 0.2})["verdict"] == "accept"


def test_the_same_numbers_can_be_judged_under_either_profile(make_tags, make_numbers):
    numbers = make_numbers(make_tags(12, Piano=0.5, Music=0.8))
    assert judge.judge(numbers, "piano")["profile"] == "piano"
    assert judge.judge(numbers, "game_music")["profile"] == "game_music"
    assert "intensity" not in judge.judge(numbers, "piano")


def test_an_unknown_profile_is_refused():
    with pytest.raises(profiles.UnknownProfile):
        judge.judge({}, "karaoke")


def test_an_unknown_threshold_is_refused_not_ignored(make_tags, make_numbers):
    numbers = make_numbers(make_tags(12, Music=0.8))
    with pytest.raises(judge.NumbersError, match="vocals_rejects"):
        judge.judge(numbers, "game_music", {"vocals_rejects": 0.2})


def test_numbers_from_another_schema_are_refused(make_tags, make_numbers):
    numbers = make_numbers(make_tags(12, Music=0.8))
    numbers["schema"] = NUMBERS_SCHEMA + 1
    with pytest.raises(judge.NumbersError, match="analyse the track again"):
        judge.judge(numbers, "game_music")


def test_incomplete_numbers_are_refused(make_tags, make_numbers):
    numbers = make_numbers(make_tags(12, Music=0.8))
    del numbers["measurements"]
    with pytest.raises(judge.NumbersError, match="measurements"):
        judge.judge(numbers, "game_music")


def test_scores_of_the_wrong_length_are_refused(make_tags, make_numbers):
    numbers = make_numbers(make_tags(12, Music=0.8))
    numbers["window_scores"]["groups"]["vocals"] = [0.0, 0.0]
    with pytest.raises(judge.NumbersError, match="vocals"):
        judge.judge(numbers, "game_music")


def test_a_numbers_block_is_small(make_tags, make_numbers):
    """It is stored for every track in the catalogue, so keep an eye on its size."""
    numbers = make_numbers(make_tags(30, Piano=0.5, Music=0.8))  # a five-minute track
    assert len(json.dumps(numbers)) < 12_000
