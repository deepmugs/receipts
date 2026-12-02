"""The nightly fact sheet's own number rule, and coverage against kept facts."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import facts as factscoring
from bench.facts import (
    REASON_BAD_FACT,
    REASON_COVERAGE,
    REASON_EMPTY,
    REASON_NOT_JSON,
    REASON_NOT_OBJECT,
    REASON_NUMBER,
    REASON_OK,
    REASON_UNKNOWN_SOURCE,
    coverage,
    numbers_in,
    parse_answer,
    score_answer,
    score_task,
    split_sources,
)
from bench.taskset import load_task_set

FIXTURES = ROOT / "tests" / "fixtures" / "tasks"


def fact_task():
    return load_task_set(FIXTURES).task("t02")


def answer(*entries):
    return json.dumps({"facts": [{"source": s, "fact": f, "kind": k} for s, f, k in entries]})


def keep_fact(task, index):
    return task.spec["real"]["facts"][index]


# --- the number rule ----------------------------------------------------------


def test_numbers_are_found_with_commas_removed():
    assert numbers_in("served 1,250 in 45s at 1,204.5 ms") == ["1250", "45", "1204.5"]
    assert numbers_in("no digits here") == []
    # The rule is greedy, so one run of digits, commas and dots is one number.
    assert numbers_in("a..b 7, 7.1,2") == ["7", "7.12"]


def test_a_comma_number_matches_a_source_written_with_a_comma():
    material = ["[S1] note\nThe box served 1,250 requests.\n"]
    result = score_answer(answer(("S1", "The box served 1,250 requests.", "count")), material, [
        {"source": "S1", "fact": "The box served 1,250 requests.", "kind": "count"}
    ])
    assert result["score"] == 1 and result["reason"] == REASON_OK


def test_a_comma_number_matches_a_source_written_without_a_comma():
    material = ["[S1] note\nThe box served 1250 requests.\n"]
    result = score_answer(answer(("S1", "The box served 1,250 requests.", "count")), material, [
        {"source": "S1", "fact": "served 1,250", "kind": "count"}
    ])
    assert result["score"] == 1


def test_a_made_up_number_fails_the_whole_task():
    task = fact_task()
    good = answer(
        ("S1", "The alpha box served 1,250 requests.", "count"),
        ("S1", "The slowest reply on alpha took 812 milliseconds.", "timing"),
        ("S2", "The beta box served 9,040 requests over 60 seconds.", "count"),
    )
    assert score_answer(good, task.spec["material"], task.spec["real"]["facts"])["score"] == 1
    bad = answer(
        ("S1", "The alpha box served 1,251 requests.", "count"),
        ("S1", "The slowest reply on alpha took 812 milliseconds.", "timing"),
        ("S2", "The beta box served 9,040 requests over 60 seconds.", "count"),
    )
    result = score_answer(bad, task.spec["material"], task.spec["real"]["facts"])
    assert result["score"] == 0 and result["reason"] == REASON_NUMBER


def test_a_number_in_the_wrong_source_fails():
    task = fact_task()
    # 1,204 belongs to S2, not S1.
    result = score_answer(
        answer(("S1", "The slowest reply took 1,204 milliseconds.", "timing")),
        task.spec["material"],
        task.spec["real"]["facts"],
    )
    assert result["score"] == 0 and result["reason"] == REASON_NUMBER


def test_citing_a_source_the_material_lacks_fails():
    task = fact_task()
    result = score_answer(
        answer(("S9", "The box served 7 requests.", "count")),
        task.spec["material"],
        task.spec["real"]["facts"],
    )
    assert result["score"] == 0 and result["reason"] == REASON_UNKNOWN_SOURCE


def test_sources_are_split_at_the_marker_line():
    task = fact_task()
    sources = split_sources(task.spec["material"])
    assert sorted(sources) == ["S1", "S2"]
    assert "nightly note alpha" not in sources["S1"]
    assert "1,250" in sources["S1"] and "9,040" in sources["S2"]


# --- shape of an answer -------------------------------------------------------


@pytest.mark.parametrize(
    "raw,reason",
    [
        ("not json at all", REASON_NOT_JSON),
        ("", REASON_NOT_JSON),
        ("[]", REASON_NOT_OBJECT),
        ('{"facts": {}}', REASON_NOT_OBJECT),
        ('{"answer": []}', REASON_NOT_OBJECT),
        ('{"facts": ["one fact"]}', REASON_BAD_FACT),
        ('{"facts": [{"source": "S1", "fact": "took 3 ms"}]}', REASON_BAD_FACT),
        ('{"facts": [{"source": "", "fact": "took 3 ms", "kind": "t"}]}', REASON_BAD_FACT),
    ],
)
def test_an_answer_that_is_not_the_stated_json_scores_zero(raw, reason):
    task = fact_task()
    result = score_answer(raw, task.spec["material"], task.spec["real"]["facts"])
    assert result["score"] == 0
    assert result["reason"] == reason
    facts, parse_reason = parse_answer(raw)
    assert facts is None and parse_reason == reason


def test_an_already_parsed_answer_is_accepted():
    task = fact_task()
    data = {
        "facts": [
            {"source": "S1", "fact": "The alpha box served 1,250 requests.", "kind": "count"},
            {"source": "S2", "fact": "The beta box served 9,040 requests over 60 seconds.", "kind": "count"},
        ]
    }
    result = score_answer(data, task.spec["material"], task.spec["real"]["facts"])
    assert result["score"] == 1 and result["covered"] == 2


def test_an_empty_facts_list_scores_zero():
    task = fact_task()
    result = score_answer('{"facts": []}', task.spec["material"], task.spec["real"]["facts"])
    assert result["score"] == 0 and result["reason"] == REASON_EMPTY


# --- coverage -----------------------------------------------------------------


def test_all_four_kept_facts_of_the_fixture_have_numbers():
    task = fact_task()
    numbered = [f for f in task.spec["real"]["facts"] if numbers_in(f["fact"])]
    assert len(numbered) == len(task.spec["real"]["facts"]) == 4


def test_coverage_below_half_scores_zero():
    task = fact_task()
    one = answer(("S1", "The alpha box served 1,250 requests.", "count"))
    result = score_answer(one, task.spec["material"], task.spec["real"]["facts"])
    assert result["covered"] == 1 and result["numbered"] == 4
    assert result["score"] == 0 and result["reason"] == REASON_COVERAGE


def test_coverage_at_exactly_half_scores_one():
    task = fact_task()
    half = answer(
        ("S1", "The alpha box served 1,250 requests.", "count"),
        ("S2", "The beta box served 9,040 requests over 60 seconds.", "count"),
    )
    result = score_answer(half, task.spec["material"], task.spec["real"]["facts"])
    assert result["covered"] == 2 and result["numbered"] == 4
    assert result["score"] == 1 and result["reason"] == REASON_OK


def test_all_kept_facts_covered_scores_one():
    task = fact_task()
    full = answer(
        ("S1", "The alpha box served 1,250 requests.", "count"),
        ("S1", "The slowest reply on alpha took 812 milliseconds.", "timing"),
        ("S2", "The beta box served 9,040 requests over 60 seconds.", "count"),
        ("S2", "The beta box kept 5 workers warm.", "count"),
    )
    result = score_answer(full, task.spec["material"], task.spec["real"]["facts"])
    assert result == {"score": 1, "reason": REASON_OK, "covered": 4, "numbered": 4}


def test_a_fact_citing_another_source_does_not_cover_a_kept_fact():
    # Both sources really hold the number 7, so the number rule passes and only
    # the cited source can tell coverage apart.
    material = ["[S1] note\nThe alpha box served 7 requests.\n", "[S2] note\nThe beta box served 7 requests.\n"]
    kept = [{"source": "S1", "fact": "The alpha box served 7 requests.", "kind": "count"}]
    shifted = answer(("S2", "The beta box served 7 requests.", "count"))
    result = score_answer(shifted, material, kept)
    assert result["covered"] == 0 and result["numbered"] == 1
    assert result["score"] == 0 and result["reason"] == REASON_COVERAGE
    same = answer(("S1", "The alpha box served 7 requests.", "count"))
    assert score_answer(same, material, kept)["score"] == 1


def test_coverage_uses_the_substring_rule_not_exact_tokens():
    # A kept fact's number 5 is covered by a returned fact whose token is 51:
    # the same comparison the number check uses, commas removed, as a substring.
    material = ["[S1] note\nThe box ran 51 jobs and kept 5 workers warm.\n"]
    kept = [{"source": "S1", "fact": "The box kept 5 workers warm.", "kind": "count"}]
    assert numbers_in(kept[0]["fact"]) == ["5"]
    assert numbers_in("The box kept 51 workers warm.") == ["51"]
    near = answer(("S1", "The box kept 51 workers warm.", "count"))
    result = score_answer(near, material, kept)
    assert result["covered"] == 1 and result["numbered"] == 1 and result["score"] == 1
    # The two rules disagree only here: no returned token equals 5, yet the
    # digits of 5 occur in the returned text. A fact with no such digits
    # covers nothing, which is what the substring rule still refuses.
    sources = split_sources(material)
    none = [{"source": "S1", "fact": "The box was healthy all night.", "kind": "note"}]
    assert coverage(none, kept, sources)[0] == 0
    assert coverage([{"source": "S2", "fact": "kept 5 workers warm", "kind": "c"}], kept, sources)[0] == 0


def test_coverage_needs_every_number_of_the_kept_fact():
    task = fact_task()
    kept = keep_fact(task, 2)
    sources = split_sources(task.spec["material"])
    partial = [{"source": "S2", "fact": "served 9,040 requests", "kind": "count"}]
    covered, numbered, met = coverage(partial, [kept], sources)
    assert (covered, numbered, met) == (0, 1, False)
    full = [{"source": "S2", "fact": "served 9,040 requests over 60 seconds", "kind": "count"}]
    assert coverage(full, [kept], sources) == (1, 1, True)


def test_real_facts_without_a_number_are_not_counted():
    material = ["[S1] note\nThe box served 1,250 requests.\n"]
    kept = [
        {"source": "S1", "fact": "The box served 1,250 requests.", "kind": "count"},
        {"source": "S1", "fact": "The box was healthy all night.", "kind": "note"},
    ]
    sources = split_sources(material)
    returned = [{"source": "S1", "fact": "served 1,250 requests", "kind": "count"}]
    covered, numbered, met = coverage(returned, kept, sources)
    assert (covered, numbered, met) == (1, 1, True)


def test_when_no_kept_fact_has_a_number_one_returned_fact_is_enough():
    material = ["[S1] note\nThe box was healthy all night.\n"]
    kept = [{"source": "S1", "fact": "The box was healthy all night.", "kind": "note"}]
    result = score_answer(answer(("S1", "The box was healthy all night.", "note")), material, kept)
    assert result["score"] == 1 and result["covered"] == 0 and result["numbered"] == 0
    empty = score_answer('{"facts": []}', material, kept)
    assert empty["score"] == 0 and empty["reason"] == REASON_EMPTY


def test_a_returned_fact_without_a_number_cannot_cover_a_numbered_kept_fact():
    material = ["[S1] note\nThe box served 1,250 requests.\n"]
    kept = [{"source": "S1", "fact": "The box served 1,250 requests.", "kind": "count"}]
    result = score_answer(answer(("S1", "The box was healthy all night.", "note")), material, kept)
    assert result["covered"] == 0 and result["numbered"] == 1
    assert result["score"] == 0 and result["reason"] == REASON_COVERAGE


# --- scoring a task from the set ---------------------------------------------


def test_score_task_names_the_task_by_id_and_kind_only():
    task = fact_task()
    full = answer(
        ("S1", "The alpha box served 1,250 requests.", "count"),
        ("S1", "The slowest reply on alpha took 812 milliseconds.", "timing"),
        ("S2", "The beta box served 9,040 requests over 60 seconds.", "count"),
        ("S2", "The beta box kept 5 workers warm.", "count"),
    )
    result = score_task(task, full)
    assert result["id"] == "t02" and result["kind"] == "fact" and result["score"] == 1
    assert set(result) == {"id", "kind", "score", "reason", "covered", "numbered"}
    assert task.spec["title"] not in json.dumps(result)
    bad = score_task(task, "garbage")
    assert bad["score"] == 0
    assert task.spec["title"] not in json.dumps(bad)
    assert task.spec["material"][0] not in json.dumps(bad)
