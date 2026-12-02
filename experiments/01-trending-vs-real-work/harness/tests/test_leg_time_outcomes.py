"""What a leg says about time and about why each attempt ended.

A leg's `active_seconds` is the wall-clock time it really ran, added up over every
run of it: a resume adds its own running time and the gap between the runs stays
out. Each task record keeps its `seconds` and gains `attempt_outcomes`, one entry
per attempt with its fixed outcome word and its request seconds, and for a build
attempt also whether that attempt's edits touched one of the task's given tests.

Build attempts are `request_failed`, `unusable_answer`, `edit_not_applied`,
`checks_failed` or `passed`. A fact attempt is `request_failed`, `passed`, or, when
it scores 0, the fixed word for the fact scorer's reason: `number_not_in_source`,
`unknown_source`, `too_few_facts`, `no_facts` or `unusable_answer`. Only those words
and numbers go into the file, so a leg file stays publishable without quoting the
task set: no file name, check command, check output or model text.
"""

from __future__ import annotations

import io
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.facts import (  # noqa: E402
    REASON_BAD_FACT,
    REASON_COVERAGE,
    REASON_EMPTY,
    REASON_NOT_JSON,
    REASON_NOT_OBJECT,
    REASON_NUMBER,
    REASON_UNKNOWN_SOURCE,
    outcome_for_reason,
)
from bench.leg import (  # noqa: E402
    LegSettings,
    parse_clock_time,
    run_leg,
)
from bench.rank import leg_measures  # noqa: E402
from bench.replay_model import TASK_HEAD_RE  # noqa: E402
from bench.runners import LocalRunner  # noqa: E402
from bench.taskset import load_task_set  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "tasks"

GOOD_CODE = (
    '"""Fixture helper, as the change was accepted.\"\"\"\n\n\ndef total(values):\n'
    '    """Return the sum of values, or 0 for an empty list.\"\"\"\n    result = 0\n'
    "    for value in values:\n        result += value\n    return result\n"
)
GOOD_BUILD = json.dumps({"edits": [{"path": "src/widget.py", "content": GOOD_CODE}]})
WRONG_BUILD = json.dumps(
    {"edits": [{"path": "src/widget.py", "content": "def total(values):\n    return 0\n"}]}
)
NOT_JSON_BUILD = "the answer is a poem, not JSON"
EDIT_NOT_APPLIED_BUILD = json.dumps(
    {
        "edits": [
            {
                "path": "src/widget.py",
                "replacements": [{"old": "this text is nowhere in the file", "new": "x"}],
            }
        ]
    }
)
TEST_EDIT_BUILD = json.dumps(
    {
        "edits": [
            {
                "path": "tests/test_widget.py",
                "content": "import unittest\n\n\nclass Nothing(unittest.TestCase):\n"
                "    def test_true(self):\n        self.assertTrue(True)\n",
            }
        ]
    }
)

GOOD_FACT = json.dumps(
    {
        "facts": [
            {"source": "S1", "fact": "The alpha box served 1,250 requests over 45 seconds.", "kind": "count"},
            {"source": "S1", "fact": "The slowest reply on alpha took 812 milliseconds.", "kind": "timing"},
            {"source": "S2", "fact": "The beta box served 9,040 requests over 60 seconds.", "kind": "count"},
            {"source": "S2", "fact": "The beta box kept 5 workers warm.", "kind": "count"},
        ]
    }
)
FACT_INVENTED_NUMBER = json.dumps(
    {"facts": [{"source": "S1", "fact": "The alpha box served 7,777 requests.", "kind": "count"}]}
)
FACT_UNKNOWN_SOURCE = json.dumps(
    {"facts": [{"source": "S9", "fact": "The gamma box served 1 requests.", "kind": "count"}]}
)
FACT_TOO_FEW = json.dumps(
    {"facts": [{"source": "S1", "fact": "The alpha box served 1,250 requests.", "kind": "count"}]}
)
FACT_NONE = json.dumps({"facts": []})
FACT_NOT_JSON = "nine hundred requests, plain words"
FACT_NOT_OBJECT = json.dumps([{"source": "S1", "fact": "1,250 requests", "kind": "count"}])
FACT_BAD_FACT = json.dumps({"facts": [{"source": "S1"}]})


class FakeTime:
    """A wall clock a test moves by hand, so a leg's running time is exactly what
    the test said it was and never a timing margin.
    """

    def __init__(self, start=100.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class SteadyClock:
    """The leg's datetime clock, which a test can push past NO_NEW_AFTER."""

    def __init__(self):
        self.moment = datetime(2025, 12, 1, 9, 0, 0)

    def __call__(self):
        return self.moment

    def push(self, hour):
        self.moment = datetime(2025, 12, 1, hour, 0, 0)


class ScriptedModel:
    """Answers per task by attempt number, and moves the fake clocks as it answers.

    An answer that is an exception instance is raised instead of returned, which is
    how a test makes a failed request.
    """

    def __init__(self, answers, advance=None, timer=None, on_ask=None, served="scripted-1"):
        self.answers = answers
        self.advance = advance or {}
        self.timer = timer
        self.on_ask = on_ask
        self.served = served
        self.reasoning_effort_rejected = False
        self.requests = []

    def ask(self, prompt, attempt_number=1):
        match = TASK_HEAD_RE.match(prompt or "")
        tid = match.group(1)
        answers = self.answers[tid]
        index = min(attempt_number, len(answers)) - 1
        answer = answers[index]
        self.requests.append((tid, attempt_number))
        step = self.advance.get(tid, 0)
        if step and self.timer is not None:
            self.timer.advance(step)
        if self.on_ask is not None:
            self.on_ask(tid)
        if isinstance(answer, Exception):
            raise answer
        return answer, {"completion_tokens": 20}

    def served_model(self):
        return self.served


def local_runner(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    return LocalRunner(scratch_dir=str(scratch))


def settings_for(tmp_path, label="scripted", legs_dir=None, no_new_after=None):
    return LegSettings(
        tasks_dir=str(FIXTURES),
        label=label,
        legs_dir=str(Path(legs_dir) if legs_dir is not None else tmp_path / "legs"),
        note="vllm 0.6.3",
        no_new_after=parse_clock_time(no_new_after),
    )


def run(tmp_path, model, **kwargs):
    out = io.StringIO()
    options = {key: kwargs[key] for key in ("timer",) if kwargs.get(key) is not None}
    document = run_leg(
        settings_for(
            tmp_path,
            **{k: kwargs[k] for k in ("legs_dir", "no_new_after") if k in kwargs},
        ),
        model,
        local_runner(tmp_path),
        clock=kwargs.get("clock") or SteadyClock(),
        out=out,
        timeout=60,
        **options,
    )
    return document, out.getvalue()


def record(document, tid):
    for entry in document["tasks"]:
        if entry["id"] == tid:
            return entry
    raise AssertionError(f"no record for {tid}")


def leg_on_disk(tmp_path, label="scripted", legs_dir=None):
    legs_dir = Path(legs_dir) if legs_dir is not None else tmp_path / "legs"
    return json.loads((legs_dir / f"{label}.json").read_text(encoding="utf-8"))


# -- active_seconds: the seconds the leg really ran -----------------------


def test_active_seconds_adds_the_two_runs_and_leaves_out_the_gap(tmp_path):
    """A leg stopped after one task and resumed later says how long it actually ran:
    the two runs' seconds, and nothing for the hours in between."""
    timer = FakeTime()
    clock = SteadyClock()
    first = ScriptedModel(
        {"t01": [GOOD_BUILD], "t02": [GOOD_FACT]},
        advance={"t01": 30, "t02": 99},
        timer=timer,
        # t01's request is where the leg hits the clock limit, so t02 never starts
        on_ask=lambda tid: clock.push(10) if tid == "t01" else None,
    )
    document, _out = run(
        tmp_path,
        first,
        timer=timer,
        clock=clock,
        no_new_after="09:30",
    )
    assert document["finished"] is False
    assert [entry["id"] for entry in document["tasks"]] == ["t01"]
    assert document["active_seconds"] == pytest.approx(30.0)
    assert leg_on_disk(tmp_path)["active_seconds"] == pytest.approx(30.0)

    timer.advance(4 * 3600)  # the leg sits stopped for four hours
    second = ScriptedModel(
        {"t01": [GOOD_BUILD], "t02": [GOOD_FACT]},
        advance={"t01": 77, "t02": 12},
        timer=timer,
    )
    resumed, _out2 = run(tmp_path, second, timer=timer)
    assert resumed["finished"] is True
    assert resumed["active_seconds"] == pytest.approx(42.0), "run1 (30) plus run2 (12)"
    assert leg_on_disk(tmp_path)["active_seconds"] == pytest.approx(42.0)
    assert second.requests == [("t02", 1)], "the finished task was not run again"


def test_a_leg_that_never_ran_records_zero_active_seconds(tmp_path):
    """A leg stopped before its first task ran has not run at all, so it says 0."""
    timer = FakeTime()
    document, _out = run(
        tmp_path,
        ScriptedModel({"t01": [GOOD_BUILD], "t02": [GOOD_FACT]}, timer=timer),
        timer=timer,
        no_new_after="08:00",
    )
    assert document["active_seconds"] == 0


def test_each_task_record_keeps_its_seconds(tmp_path):
    document, _out = run(tmp_path, ScriptedModel({"t01": [GOOD_BUILD], "t02": [GOOD_FACT]}))
    for tid in ("t01", "t02"):
        entry = record(document, tid)
        assert isinstance(entry["seconds"], float) and entry["seconds"] >= 0


# -- attempt_outcomes for a build task ------------------------------------

BUILD_CASES = [
    ("request_failed", TimeoutError("the request took too long")),
    ("unusable_answer", NOT_JSON_BUILD),
    ("edit_not_applied", EDIT_NOT_APPLIED_BUILD),
    ("checks_failed", WRONG_BUILD),
    ("passed", GOOD_BUILD),
]


@pytest.mark.parametrize("word,answer", BUILD_CASES)
def test_each_build_failure_kind_gives_its_own_word(tmp_path, word, answer):
    document, _out = run(
        tmp_path,
        ScriptedModel({"t01": [answer], "t02": [GOOD_FACT]}),
    )
    entry = record(document, "t01")
    outcomes = entry["attempt_outcomes"]
    assert outcomes, "every attempt is named"
    assert len(outcomes) == entry["attempts"]
    assert [row["outcome"] for row in outcomes] == [word] * len(outcomes)
    for row in outcomes:
        assert isinstance(row["request_seconds"], float) and row["request_seconds"] >= 0
        assert row["tests_edited"] is False


def test_an_answer_that_edits_a_given_test_says_so_and_keeps_the_path_out(tmp_path):
    """The flag is the point: the owner wants to know an answer worked on the tests,
    and the leg file must still say nothing that quotes the task."""
    document, _out = run(
        tmp_path,
        ScriptedModel({"t01": [TEST_EDIT_BUILD], "t02": [GOOD_FACT]}),
    )
    entry = record(document, "t01")
    assert entry["score"] == 0
    outcomes = entry["attempt_outcomes"]
    assert [row["outcome"] for row in outcomes] == ["checks_failed"] * 3
    assert all(row["tests_edited"] is True for row in outcomes)
    on_disk = json.dumps(leg_on_disk(tmp_path))
    assert "tests_edited" in on_disk
    for text in ("tests/test_widget.py", "src/widget.py", "run_widget.sh", "tests/"):
        assert text not in on_disk, text
    assert "Nothing" not in on_disk and "assertTrue" not in on_disk


def test_a_build_record_holds_only_words_and_numbers(tmp_path):
    document, _out = run(
        tmp_path,
        ScriptedModel({"t01": [WRONG_BUILD], "t02": [GOOD_FACT]}),
    )
    for row in record(document, "t01")["attempt_outcomes"]:
        assert sorted(row) == ["outcome", "request_seconds", "tests_edited"]


def test_the_leg_log_line_names_the_outcome(tmp_path, capsys):
    """Not `attempt 1 failed`: the word the result counts."""
    _document, _out = run(tmp_path, ScriptedModel({"t01": [WRONG_BUILD], "t02": [GOOD_FACT]}))
    logged = capsys.readouterr().err
    assert "task t01: attempt 1 checks_failed" in logged
    assert "attempt 1 failed" not in logged
    assert NOT_JSON_BUILD not in logged and "return 0" not in logged


# -- attempt_outcomes for a fact task -------------------------------------

FACT_CASES = [
    ("passed", GOOD_FACT),
    ("number_not_in_source", FACT_INVENTED_NUMBER),
    ("unknown_source", FACT_UNKNOWN_SOURCE),
    ("too_few_facts", FACT_TOO_FEW),
    ("no_facts", FACT_NONE),
    ("unusable_answer", FACT_NOT_JSON),
    ("unusable_answer", FACT_NOT_OBJECT),
    ("unusable_answer", FACT_BAD_FACT),
]


@pytest.mark.parametrize("word,answer", FACT_CASES)
def test_one_fake_fact_answer_per_reason_gives_the_matching_word(tmp_path, word, answer):
    document, _out = run(
        tmp_path,
        ScriptedModel({"t01": [GOOD_BUILD], "t02": [answer]}),
    )
    entry = record(document, "t02")
    assert entry["kind"] == "fact"
    assert entry["attempts"] == 1
    outcomes = entry["attempt_outcomes"]
    assert [row["outcome"] for row in outcomes] == [word]
    assert sorted(outcomes[0]) == ["outcome", "request_seconds"]
    assert outcomes[0]["request_seconds"] >= 0
    assert entry["score"] == (1 if word == "passed" else 0)


def test_a_failed_fact_request_is_request_failed(tmp_path):
    document, _out = run(
        tmp_path,
        ScriptedModel({"t01": [GOOD_BUILD], "t02": [ConnectionError("no server")]}),
    )
    entry = record(document, "t02")
    assert [row["outcome"] for row in entry["attempt_outcomes"]] == ["request_failed"]
    assert entry["score"] == 0


@pytest.mark.parametrize(
    "reason,word",
    [
        (REASON_NUMBER, "number_not_in_source"),
        (REASON_UNKNOWN_SOURCE, "unknown_source"),
        (REASON_COVERAGE, "too_few_facts"),
        (REASON_EMPTY, "no_facts"),
        (REASON_NOT_JSON, "unusable_answer"),
        (REASON_NOT_OBJECT, "unusable_answer"),
        (REASON_BAD_FACT, "unusable_answer"),
        ("ok", "passed"),
    ],
)
def test_the_scorer_reason_maps_to_the_fixed_word(reason, word):
    assert outcome_for_reason(reason) == word


def test_an_unknown_reason_still_gives_a_fixed_word():
    assert outcome_for_reason("the request failed: TimeoutError") == "unusable_answer"


# -- the leg file stays publishable ---------------------------------------


def protected_texts():
    texts = []
    for tid in ("t01", "t02"):
        spec = load_task_set(FIXTURES).task(tid).spec
        texts.append(spec["title"])
        texts += list(spec.get("acceptance", []))
        texts += list(spec.get("checks", []))
        texts += list(spec.get("code_files", []))
        texts += list(spec.get("tests_given", []))
        texts += [block.splitlines()[0] for block in spec.get("material", [])]
        texts += [fact["fact"] for fact in spec.get("real", {}).get("facts", [])]
    for path in (
        FIXTURES / "t01" / "real" / "src" / "widget.py",
        FIXTURES / "t01" / "real" / "tests" / "test_widget.py",
        FIXTURES / "t01" / "base" / "checks" / "run_widget.sh",
    ):
        texts += [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [text for text in texts if len(text) >= 12 and not text.startswith("#")]


PROTECTED = protected_texts()
assert len(PROTECTED) > 20


@pytest.mark.parametrize("label,answer", [
    ("checks_failed", WRONG_BUILD),
    ("test_edit", TEST_EDIT_BUILD),
    ("unusable_answer", NOT_JSON_BUILD),
])
def test_the_leg_file_names_no_path_check_command_check_output_or_model_text(
    tmp_path, label, answer
):
    document, out = run(
        tmp_path,
        ScriptedModel({"t01": [answer], "t02": [GOOD_FACT]}),
        legs_dir=tmp_path / "legs",
    )
    on_disk = json.dumps(leg_on_disk(tmp_path, legs_dir=tmp_path / "legs"))
    for text in PROTECTED:
        assert text not in on_disk, text
        assert text not in out, text
    # the attempt record itself holds only the words and numbers
    for row in record(document, "t01")["attempt_outcomes"]:
        assert sorted(row) in (["outcome", "request_seconds", "tests_edited"],)


def test_an_entry_whose_outcome_is_a_test_path_never_survives_a_resume(tmp_path):
    """A leg file that names a test path, a check command or anything that is not one
    of the fixed outcome words is cleaned on resume, and the path stays out of the
    rewritten file and of what `rank` would put in the result.

    The words an attempt may carry are fixed, so a value outside them is dropped
    whole, whether it is a sentence, a path or something that is not a word at all.
    """
    legs_dir = tmp_path / "legs"
    legs_dir.mkdir(parents=True)
    partial = {
        "set_sha256": load_task_set(FIXTURES).set_sha256,
        "label": "scripted",
        "note": "vllm 0.6.3",
        "check_parallel": 2,
        "task_parallel": 1,
        "served_model": "scripted-1",
        "request_settings": {},
        "started_at": "2025-11-30T22:00:00",
        "finished_at": None,
        "finished": False,
        "active_seconds": 5.5,
        "tasks": [
            {
                "id": "t01",
                "kind": "build",
                "score": 0,
                "attempts": 4,
                "seconds": 5.5,
                "output_tokens": 20,
                "attempt_outcomes": [
                    {"outcome": "tests/test_widget.py", "request_seconds": 1.0},
                    {"outcome": ["src/widget.py"], "request_seconds": 2.0},
                    {
                        "outcome": "sh checks/run_widget.sh",
                        "request_seconds": 3.0,
                        "output": "FAILED tests/test_widget.py::Nothing::test_true",
                    },
                    {"outcome": "checks_failed", "request_seconds": 4.0},
                ],
            },
            {
                "id": "t02",
                "kind": "fact",
                "score": 0,
                "attempts": 1,
                "seconds": 2.0,
                "output_tokens": 5,
                "attempt_outcomes": [
                    {"outcome": {"fact": "The alpha box served 1,250 requests."}},
                    {"outcome": "the answer was a poem, not JSON", "request_seconds": 1.0},
                ],
            },
        ],
    }
    (legs_dir / "scripted.json").write_text(json.dumps(partial), encoding="utf-8")
    document, _out = run(
        tmp_path,
        ScriptedModel({"t01": [GOOD_BUILD], "t02": [GOOD_FACT]}, timer=FakeTime()),
        legs_dir=legs_dir,
        timer=FakeTime(),
    )
    # the one real word is kept, every other entry is dropped whole
    assert record(document, "t01")["attempt_outcomes"] == [
        {"outcome": "checks_failed", "request_seconds": 4.0}
    ]
    assert record(document, "t02")["attempt_outcomes"] == []
    on_disk = leg_on_disk(tmp_path, legs_dir=legs_dir)
    kept_t01 = next(entry for entry in on_disk["tasks"] if entry["id"] == "t01")
    assert kept_t01 == {
        "id": "t01",
        "kind": "build",
        "score": 0,
        "attempts": 4,
        "seconds": 5.5,
        "output_tokens": 20,
        "attempt_outcomes": [{"outcome": "checks_failed", "request_seconds": 4.0}],
    }, "the kept build record carries its one word and nothing else"
    assert kept_t01["attempt_outcomes"][0]["outcome"] == "checks_failed"
    text = json.dumps(on_disk)
    for forbidden in (
        "tests/test_widget.py",
        "src/widget.py",
        "run_widget.sh",
        "FAILED",
        "1,250",
        "poem",
    ):
        assert forbidden not in text, forbidden
    # and what rank would count for this leg holds only the fixed word
    measures = leg_measures(on_disk)
    assert measures["outcomes"] == {"checks_failed": 1}
    assert "test_widget" not in json.dumps(measures)


def test_a_hand_edited_attempt_entry_cannot_put_a_path_back_in(tmp_path):
    """A resume must clean the outcomes it keeps, the same way it drops a stray
    `prompt` key: what reaches the published file is only words and numbers."""
    legs_dir = tmp_path / "legs"
    legs_dir.mkdir(parents=True)
    partial = {
        "set_sha256": load_task_set(FIXTURES).set_sha256,
        "label": "scripted",
        "note": "vllm 0.6.3",
        "check_parallel": 2,
        "task_parallel": 1,
        "served_model": "scripted-1",
        "request_settings": {},
        "started_at": "2025-11-30T22:00:00",
        "finished_at": None,
        "finished": False,
        "active_seconds": 5.5,
        "tasks": [
            {
                "id": "t01",
                "kind": "build",
                "score": 0,
                "attempts": 1,
                "seconds": 5.5,
                "output_tokens": 20,
                "attempt_outcomes": [
                    {
                        "outcome": "checks_failed",
                        "request_seconds": 5.5,
                        "tests_edited": True,
                        "path": "tests/test_widget.py",
                        "output": "FAILED tests/test_widget.py::Nothing::test_true",
                    }
                ],
            }
        ],
    }
    (legs_dir / "scripted.json").write_text(json.dumps(partial), encoding="utf-8")
    document, _out = run(
        tmp_path,
        ScriptedModel({"t01": [GOOD_BUILD], "t02": [GOOD_FACT]}, timer=FakeTime()),
        legs_dir=legs_dir,
        timer=FakeTime(),
    )
    kept = record(document, "t01")["attempt_outcomes"][0]
    assert sorted(kept) == ["outcome", "request_seconds", "tests_edited"]
    on_disk = json.dumps(leg_on_disk(tmp_path, legs_dir=legs_dir))
    assert "tests/test_widget.py" not in on_disk
    assert "FAILED" not in on_disk
    assert document["active_seconds"] == pytest.approx(5.5)
