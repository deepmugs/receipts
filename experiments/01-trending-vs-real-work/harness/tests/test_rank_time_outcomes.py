"""`rank`, the shared TASK_PARALLEL, the leg's cost and why its attempts ended.

Tasks that run at once share one check limit and their requests overlap, so a leg
that ran 4 tasks at a time is not the same measurement as one that ran them one
after another: ranking refuses, writing nothing, when the legs do not all name the
same `task_parallel`, and names each label with the value it holds. The result
carries the number they agree on, and beside every leg's score it says what the leg
cost (`active_hours`, `solved_per_hour`, `output_tokens`), how often each fixed
outcome word happened over all its attempts, and how often an answer worked on one
of a task's given tests (`tests_edited_attempts`) and how many of those tasks were
then lost (`test_edit_tasks_lost`). The table prints the hours, the per-hour rate and
the tokens as rows under the scores, and the README tells the owner about all of it.

Every hand-written leg here goes into a temporary folder, so no server, task set or
results folder is needed. The one test that ranks the fixture legs runs them with
the recorded fake model first, the way `sh scripts/measure.sh` does.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.cli import main  # noqa: E402
from bench.facts import FACT_OUTCOMES  # noqa: E402
from bench.rank import RankError, rank  # noqa: E402
from bench.runners import TASK_PARALLEL_ENV  # noqa: E402
from bench.taskset import load_task_set  # noqa: E402
from bench.build import BUILD_OUTCOMES  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "tasks"
SET_SHA = load_task_set(FIXTURES).set_sha256
REQUIRED = ("qwen3.8-27b", "qwen3.6-35b-a3b", "inkling-2-mini")
TASKS = [("t01", "build"), ("t02", "fact")]
# kept beats both rejected, so the bar is reproduced in every leg set here
SCORES = {"qwen3.8-27b": (1, 1), "qwen3.6-35b-a3b": (0, 0), "inkling-2-mini": (0, 1)}
DEFAULT_SCORES = (0, 0)


def attempt(outcome, request_seconds=1.0, tests_edited=None):
    row = {"outcome": outcome, "request_seconds": request_seconds}
    if tests_edited is not None:
        row["tests_edited"] = tests_edited
    return row


def leg_document(label, task_parallel=2, active_seconds=7200.0, attempts=None):
    """One finished leg file, as bench.leg writes it.

    `attempts` maps a task id to the `attempt_outcomes` rows its record holds; the
    default gives the kept leg a passing build and fact attempt and a rejected leg
    three failed build attempts, one of which edited a given test.
    """
    scores = SCORES.get(label, DEFAULT_SCORES)
    rows = attempts or {}
    tasks = []
    for (tid, kind), score in zip(TASKS, scores):
        if tid in rows:
            outcome_rows = rows[tid]
        elif kind == "build":
            outcome_rows = (
                [attempt("passed")] if score else [attempt("checks_failed")] * 3
            )
        else:
            outcome_rows = (
                [attempt("passed")] if score else [attempt("number_not_in_source")]
            )
        tasks.append(
            {
                "id": tid,
                "kind": kind,
                "score": score,
                "attempts": len(outcome_rows),
                "seconds": 300.0,
                "output_tokens": 100,
                "attempt_outcomes": outcome_rows,
            }
        )
    document = {
        "set_sha256": SET_SHA,
        "label": label,
        "note": "runtime 1.0",
        "check_parallel": 2,
        "served_model": f"{label}-served",
        "request_settings": {},
        "started_at": "2025-12-01T09:00:00",
        "finished_at": "2025-12-01T11:00:00",
        "finished": True,
        "active_seconds": active_seconds,
        "tasks": tasks,
    }
    if task_parallel is not None:
        document["task_parallel"] = task_parallel
    return document


def write_legs(tmp_path, documents):
    folder = tmp_path / "legs"
    folder.mkdir(parents=True, exist_ok=True)
    for document in documents:
        (folder / f"{document['label']}.json").write_text(
            json.dumps(document, indent=2), encoding="utf-8"
        )
    return folder


def rank_folder(tmp_path, documents):
    """Rank hand-written legs into a result file in the temporary folder."""
    legs_dir = write_legs(tmp_path, documents)
    result = tmp_path / "out" / "result.json"
    out = io.StringIO()
    document = rank(
        legs_dir=str(legs_dir),
        result_out=str(result),
        out=out,
        ran_at="2025-12-01T12:00:00",
    )
    return document, json.loads(result.read_text(encoding="utf-8")), out.getvalue()


def refuse(tmp_path, documents):
    """The message rank gave, after checking nothing was written anywhere."""
    legs_dir = write_legs(tmp_path, documents)
    result = tmp_path / "out" / "result.json"
    with pytest.raises(RankError) as caught:
        rank(
            legs_dir=str(legs_dir),
            result_out=str(result),
            out=io.StringIO(),
            ran_at="2025-12-01T12:00:00",
        )
    assert not result.exists()
    assert not (tmp_path / "out").exists(), "rank writes nothing when it refuses"
    return str(caught.value)


def entry_of(document, label):
    for entry in document["ranking"]:
        if entry["label"] == label:
            return entry
    raise AssertionError(f"no ranking entry for {label}")


# -- legs that do not all agree on TASK_PARALLEL --------------------------


@pytest.mark.parametrize("odd", [1, 3, 8])
def test_rank_refuses_legs_at_different_numbers_and_names_each_with_its_value(
    tmp_path, odd
):
    documents = [
        leg_document(REQUIRED[0], task_parallel=2),
        leg_document(REQUIRED[1], task_parallel=odd),
        leg_document(REQUIRED[2], task_parallel=2),
    ]
    message = refuse(tmp_path, documents)
    assert TASK_PARALLEL_ENV in message
    assert f"{REQUIRED[0]} ran 2" in message
    assert f"{REQUIRED[1]} ran {odd}" in message
    assert f"{REQUIRED[2]} ran 2" in message


def test_rank_refuses_a_leg_at_a_different_number_and_one_that_names_none(tmp_path):
    """A leg file written before the setting existed is shown as `none`, so the
    owner sees what the file really holds, and it cannot rank beside numbered legs."""
    documents = [
        leg_document(REQUIRED[0], task_parallel=4),
        leg_document(REQUIRED[1], task_parallel=4),
        leg_document(REQUIRED[2], task_parallel=None),
    ]
    message = refuse(tmp_path, documents)
    assert f"{REQUIRED[2]} ran none" in message
    assert "new label" in message
    assert f"{REQUIRED[0]} ran 4" in message


@pytest.mark.parametrize("bad", ["2", True, 1.5, [], {}, 0, 9])
def test_a_leg_that_does_not_name_a_plain_number_refuses_the_ranking(tmp_path, bad):
    """A value that is not a whole number a leg could have started with is no number
    at all: it refuses on its own, beside three legs at 2. A whole number outside
    the range is shown as it stands."""
    documents = [
        leg_document(REQUIRED[0], task_parallel=2),
        leg_document(REQUIRED[1], task_parallel=2),
        leg_document(REQUIRED[2], task_parallel=2),
    ]
    documents[2]["task_parallel"] = bad
    message = refuse(tmp_path, documents)
    assert TASK_PARALLEL_ENV in message
    if isinstance(bad, int) and not isinstance(bad, bool):
        assert f"{REQUIRED[2]} ran {bad}" in message
    else:
        assert f"{REQUIRED[2]} ran none" in message


def test_rank_refuses_three_different_numbers(tmp_path):
    documents = [
        leg_document(REQUIRED[0], task_parallel=1),
        leg_document(REQUIRED[1], task_parallel=4),
        leg_document(REQUIRED[2], task_parallel=6),
    ]
    message = refuse(tmp_path, documents)
    assert f"{REQUIRED[0]} ran 1" in message
    assert f"{REQUIRED[1]} ran 4" in message
    assert f"{REQUIRED[2]} ran 6" in message


def test_an_extra_leg_at_another_number_is_refused_too(tmp_path):
    documents = [leg_document(label, task_parallel=2) for label in REQUIRED]
    documents.append(leg_document("qwen3.8-flash-next", task_parallel=5))
    message = refuse(tmp_path, documents)
    assert "qwen3.8-flash-next ran 5" in message


def test_the_measure_rank_command_refuses_mixed_numbers_and_writes_nothing(tmp_path):
    """The owner's own command on legs that disagree: a non-zero exit, every label
    with its value, and no result file anywhere."""
    import os
    import subprocess

    documents = [
        leg_document(REQUIRED[0], task_parallel=2),
        leg_document(REQUIRED[1], task_parallel=7),
        leg_document(REQUIRED[2], task_parallel=2),
    ]
    legs_dir = write_legs(tmp_path, documents)
    result = tmp_path / "out" / "result.json"
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LANG": "C.UTF-8",
        "MEASURE_FIXTURES": "1",
        "LEGS_DIR": str(legs_dir),
        "RESULT_OUT": str(result),
    }
    proc = subprocess.run(
        ["sh", "scripts/measure.sh", "rank"],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.returncode != 0
    printed = proc.stdout + proc.stderr
    assert f"{REQUIRED[0]} ran 2" in printed
    assert f"{REQUIRED[1]} ran 7" in printed
    assert f"{REQUIRED[2]} ran 2" in printed
    assert TASK_PARALLEL_ENV in printed
    assert not result.exists()
    assert not result.parent.exists()


# -- legs that agree: the result's new fields -----------------------------


def test_matching_legs_carry_the_shared_number_at_the_top_level(tmp_path):
    document, on_disk, _out = rank_folder(
        tmp_path, [leg_document(label, task_parallel=3) for label in REQUIRED]
    )
    assert document["task_parallel"] == 3
    assert on_disk["task_parallel"] == 3


@pytest.mark.parametrize("value", [1, 2, 8])
def test_the_shared_number_is_written_whatever_it_is(tmp_path, value):
    _document, on_disk, _out = rank_folder(
        tmp_path, [leg_document(label, task_parallel=value) for label in REQUIRED]
    )
    assert on_disk["task_parallel"] == value


def test_each_leg_gets_its_hours_and_rate_to_two_decimals(tmp_path):
    """A leg that ran 2 hours and scored 2 is 2.0 hours and 1.0 solved per hour."""
    _document, on_disk, _out = rank_folder(
        tmp_path,
        [
            leg_document(REQUIRED[0], active_seconds=2 * 3600),
            leg_document(REQUIRED[1], active_seconds=4 * 3600),
            leg_document(REQUIRED[2], active_seconds=7200),
        ],
    )
    kept = entry_of(on_disk, REQUIRED[0])
    assert kept["active_hours"] == 2.0
    assert kept["solved_per_hour"] == 1.0
    slow = entry_of(on_disk, REQUIRED[1])
    assert slow["active_hours"] == 4.0
    assert slow["solved_per_hour"] == 0.0, "nothing solved in four hours"
    # the third leg scored 1 (build 0, fact 1) in 2 hours
    assert entry_of(on_disk, REQUIRED[2])["solved_per_hour"] == 0.5


def test_the_rate_and_hours_are_two_decimals_of_the_recorded_seconds(tmp_path):
    """5400 seconds is 1.5 hours; 2 solved in it is 1.33 per hour, not 1.3333."""
    _document, on_disk, _out = rank_folder(
        tmp_path,
        [
            leg_document(REQUIRED[0], active_seconds=5400),
            leg_document(REQUIRED[1], active_seconds=5400),
            leg_document(REQUIRED[2], active_seconds=5400),
        ],
    )
    kept = entry_of(on_disk, REQUIRED[0])
    assert kept["active_hours"] == 1.5
    assert kept["solved_per_hour"] == round(2 / 1.5, 2)
    assert kept["solved_per_hour"] == 1.33


def test_a_leg_that_recorded_no_running_time_says_null_and_not_a_made_up_zero(
    tmp_path,
):
    """A leg file from before `active_seconds` exists has no hours to report."""
    documents = [leg_document(label) for label in REQUIRED]
    for document in documents:
        document.pop("active_seconds")
    _document, on_disk, _out = rank_folder(tmp_path, documents)
    for label in REQUIRED:
        entry = entry_of(on_disk, label)
        assert entry["active_hours"] is None
        assert entry["solved_per_hour"] is None


def test_each_leg_gets_its_total_output_tokens(tmp_path):
    """Two tasks of 100 tokens each: 200 for the leg."""
    _document, on_disk, _out = rank_folder(
        tmp_path, [leg_document(label) for label in REQUIRED]
    )
    assert entry_of(on_disk, REQUIRED[0])["output_tokens"] == 200
    assert entry_of(on_disk, REQUIRED[1])["output_tokens"] == 200


def test_a_leg_without_tokens_reports_zero_not_nothing(tmp_path):
    documents = [leg_document(label) for label in REQUIRED]
    for task in documents[0]["tasks"]:
        task.pop("output_tokens")
    _document, on_disk, _out = rank_folder(tmp_path, documents)
    assert entry_of(on_disk, REQUIRED[0])["output_tokens"] == 0


def test_the_result_counts_every_outcome_word_over_all_attempts(tmp_path):
    """Why the attempts failed, in the fixed words only, the fine fact ones too."""
    documents = [
        leg_document(
            REQUIRED[0],
            attempts={
                "t01": [
                    attempt("request_failed", tests_edited=False),
                    attempt("edit_not_applied", tests_edited=False),
                    attempt("passed", tests_edited=False),
                ],
                "t02": [attempt("unknown_source")],
            },
        ),
        leg_document(
            REQUIRED[1],
            attempts={
                "t01": [attempt("checks_failed", tests_edited=True)] * 3,
                "t02": [attempt("too_few_facts")],
            },
        ),
        leg_document(REQUIRED[2]),
    ]
    _document, on_disk, _out = rank_folder(tmp_path, documents)
    kept = entry_of(on_disk, REQUIRED[0])["outcomes"]
    assert kept == {
        "request_failed": 1,
        "edit_not_applied": 1,
        "passed": 1,
        "unknown_source": 1,
    }
    rejected = entry_of(on_disk, REQUIRED[1])["outcomes"]
    assert rejected == {"checks_failed": 3, "too_few_facts": 1}


@pytest.mark.parametrize(
    "word",
    sorted(set(BUILD_OUTCOMES) | set(FACT_OUTCOMES)),
)
def test_every_fixed_outcome_word_can_be_counted(tmp_path, word):
    """No word a leg may record is dropped by the counts, so nothing in the
    published result is missing its reason."""
    documents = [leg_document(label) for label in REQUIRED]
    for task in documents[0]["tasks"]:
        task["attempt_outcomes"] = [attempt(word, tests_edited=False)]
        task["attempts"] = 1
    _document, on_disk, _out = rank_folder(tmp_path, documents)
    assert entry_of(on_disk, REQUIRED[0])["outcomes"] == {word: 2}


def test_a_stray_outcome_value_never_reaches_the_result(tmp_path):
    """The result is published: only this project's fixed words are counted, so a
    hand-edited leg file cannot put a path or a sentence into it."""
    documents = [leg_document(label) for label in REQUIRED]
    for task in documents[0]["tasks"]:
        task["attempt_outcomes"] = [{"outcome": "tests/test_widget.py"}]
    _document, on_disk, out = rank_folder(tmp_path, documents)
    assert entry_of(on_disk, REQUIRED[0])["outcomes"] == {}
    assert "test_widget" not in json.dumps(on_disk) + out


# -- test edits -----------------------------------------------------------


def test_the_result_counts_attempts_that_edited_a_given_test(tmp_path):
    documents = [
        leg_document(REQUIRED[0]),
        leg_document(
            REQUIRED[1],
            attempts={
                # two attempts worked on the given tests and the task was lost
                "t01": [
                    attempt("checks_failed", tests_edited=True),
                    attempt("checks_failed", tests_edited=True),
                    attempt("checks_failed", tests_edited=False),
                ],
                "t02": [attempt("no_facts")],
            },
        ),
        leg_document(REQUIRED[2]),
    ]
    _document, on_disk, _out = rank_folder(tmp_path, documents)
    rejected = entry_of(on_disk, REQUIRED[1])
    assert rejected["tests_edited_attempts"] == 2
    assert rejected["test_edit_tasks_lost"] == 1
    assert entry_of(on_disk, REQUIRED[0])["tests_edited_attempts"] == 0
    assert entry_of(on_disk, REQUIRED[0])["test_edit_tasks_lost"] == 0


def test_a_build_task_that_edited_a_test_and_passed_is_not_counted_as_lost(tmp_path):
    documents = [
        leg_document(
            REQUIRED[0],
            attempts={
                "t01": [attempt("passed", tests_edited=True)],
                "t02": [attempt("passed")],
            },
        ),
        leg_document(REQUIRED[1]),
        leg_document(REQUIRED[2]),
    ]
    _document, on_disk, _out = rank_folder(tmp_path, documents)
    kept = entry_of(on_disk, REQUIRED[0])
    assert kept["tests_edited_attempts"] == 1
    assert kept["test_edit_tasks_lost"] == 0


def test_a_fact_task_never_counts_as_a_lost_test_edit_task(tmp_path):
    """Only a build attempt reports a test edit, and only a build task can be lost
    by one: a fact task has no given tests."""
    documents = [
        leg_document(REQUIRED[0]),
        leg_document(REQUIRED[1]),
        leg_document(
            REQUIRED[2],
            attempts={
                "t01": [attempt("checks_failed", tests_edited=True)],
                # a fact attempt carrying the flag is not a build task losing it
                "t02": [attempt("unusable_answer", tests_edited=True)],
            },
        ),
    ]
    _document, on_disk, _out = rank_folder(tmp_path, documents)
    extra = entry_of(on_disk, REQUIRED[2])
    assert extra["tests_edited_attempts"] == 2
    assert extra["test_edit_tasks_lost"] == 1


# -- the recorded fixture legs -------------------------------------------


@pytest.fixture
def fixture_legs(tmp_path):
    """The three required legs, replayed on the made-up fixture set by the recorded
    model, as fixture mode leaves them."""
    legs_dir = tmp_path / "legs"
    environ = {
        "TASKS_DIR": str(FIXTURES),
        "LEGS_DIR": str(legs_dir),
        "MODEL_URL": "http://localhost:9/v1",
        "MODEL_KEY": "x",
        "MODEL_NAME": "x",
        "MEASURE_FIXTURES": "1",
        "MEASURE_RUNNER": "local",
        "MEASURE_MODEL": "recorded",
    }
    for label in REQUIRED:
        assert main(["leg"], environ={**environ, "MODEL_LABEL": label}) == 0
    return legs_dir


def test_rank_of_the_fixture_legs_reports_the_test_edit_counts(tmp_path, fixture_legs):
    """The numbers the recorded answers really give: the inkling leg edited the
    given test on all three attempts of the build task and lost it, the others never
    touched a test."""
    result = tmp_path / "out" / "result.json"
    out = io.StringIO()
    document = rank(
        legs_dir=str(fixture_legs),
        result_out=str(result),
        out=out,
        ran_at="2025-12-01T12:00:00",
        manifest_ids=[tid for tid, _kind in TASKS],
    )
    assert document["task_parallel"] == 1, "fixture legs run one task at a time"
    by_label = {entry["label"]: entry for entry in document["ranking"]}
    assert by_label["inkling-2-mini"]["tests_edited_attempts"] == 3
    assert by_label["inkling-2-mini"]["test_edit_tasks_lost"] == 1
    assert by_label["qwen3.8-27b"]["tests_edited_attempts"] == 0
    assert by_label["qwen3.8-27b"]["test_edit_tasks_lost"] == 0
    assert by_label["qwen3.6-35b-a3b"]["tests_edited_attempts"] == 0
    assert by_label["qwen3.6-35b-a3b"]["test_edit_tasks_lost"] == 0
    # the outcome words the same legs really recorded
    assert by_label["qwen3.8-27b"]["outcomes"] == {"checks_failed": 1, "passed": 2}
    assert by_label["qwen3.6-35b-a3b"]["outcomes"] == {
        "edit_not_applied": 3,
        "number_not_in_source": 1,
    }
    assert by_label["inkling-2-mini"]["outcomes"] == {
        "checks_failed": 3,
        "unusable_answer": 1,
    }
    for label in REQUIRED:
        entry = by_label[label]
        assert entry["output_tokens"] == sum(
            task["output_tokens"]
            for task in json.loads((fixture_legs / f"{label}.json").read_text())["tasks"]
        )
        assert entry["active_hours"] is None or isinstance(entry["active_hours"], float)


# -- the table ------------------------------------------------------------


def test_the_table_prints_hours_rate_and_tokens_under_the_scores(tmp_path):
    _document, _on_disk, out = rank_folder(
        tmp_path, [leg_document(label, task_parallel=3) for label in REQUIRED]
    )
    lines = [line for line in out.splitlines() if not line.startswith("measured ")]
    # best leg first: the kept leg at 2, the fact-only leg at 1, the zero at 0
    assert lines[0].split() == [
        "qwen3.8-27b",
        "inkling-2-mini",
        "qwen3.6-35b-a3b",
    ], lines[0]
    names = [line.split()[0] for line in lines[1:]]
    assert names[:6] == [
        "total",
        "build",
        "fact",
        "active_hours",
        "solved_per_hour",
        "output_tokens",
    ], names[:6]
    rows = {line.split()[0]: line.split()[1:] for line in lines[1:]}
    assert rows["active_hours"] == ["2.0", "2.0", "2.0"]
    assert rows["output_tokens"] == ["200", "200", "200"]


def test_the_hours_rows_hold_a_value_for_every_leg(tmp_path):
    """A leg that recorded nothing shows `-`, and still has one word per column."""
    documents = [leg_document(label) for label in REQUIRED]
    documents[1].pop("active_seconds")
    _document, _on_disk, out = rank_folder(tmp_path, documents)
    lines = [line for line in out.splitlines() if not line.startswith("measured ")]
    width = len(lines[0].split())
    rows = {}
    for line in lines[1:]:
        words = line.split()
        # one name ("total", or "tNN build") plus one value per leg
        assert len(words) - width in (1, 2), line
        rows[words[0]] = words[-width:]
    # the leg that named no running time shows `-` in its own column, the others 2.0
    assert rows["active_hours"] == ["2.0", "2.0", "-"]
    assert rows["solved_per_hour"] == ["1.0", "0.5", "-"]


# -- the README -----------------------------------------------------------


def readme_sentences():
    body = (ROOT / "README.md").read_text(encoding="utf-8").split("## How to run it", 1)[1]
    body = body.split("\n## ", 1)[0]
    return [" ".join(part.split()) for part in body.split(".") if part.strip()]


def test_the_readme_gives_the_check_parallel_range_in_its_own_sentence():
    """`CHECK_PARALLEL` gets its own plain sentence for its range, and it does not
    also carry `TASK_PARALLEL`, so the two limits are not tangled together."""
    named = [
        s
        for s in readme_sentences()
        if "CHECK_PARALLEL" in s and "1 to 6" in s
    ]
    assert named, "one sentence must give the CHECK_PARALLEL range of 1 to 6"
    assert len(named) == 1, named
    assert TASK_PARALLEL_ENV not in named[0], "its own sentence, not a shared one"


def test_the_readme_gives_the_task_parallel_range_in_its_own_sentence():
    """`TASK_PARALLEL` gets its own plain sentence for its range of 1 to 8."""
    named = [
        s
        for s in readme_sentences()
        if TASK_PARALLEL_ENV in s and "1 to 8" in s
    ]
    assert named, "one sentence must give the TASK_PARALLEL range of 1 to 8"
    assert len(named) == 1, named
    assert "CHECK_PARALLEL" not in named[0], "its own sentence, not a shared one"


def test_the_readme_says_legs_at_different_task_parallel_cannot_be_ranked_together():
    named = [
        s
        for s in readme_sentences()
        if TASK_PARALLEL_ENV in s and "cannot be ranked together" in s
    ]
    assert named, "one sentence must say legs at different TASK_PARALLEL cannot rank"


def test_the_readme_says_legs_that_all_lack_task_parallel_rank_with_null():
    """A folder written before the setting existed ranks as it stands, and the result
    says so plainly instead of refusing."""
    named = [
        s
        for s in readme_sentences()
        if TASK_PARALLEL_ENV in s and "null" in s and "lack" in s
    ]
    assert named, "one sentence must say a folder whose legs all lack it ranks as null"


def test_the_readme_says_what_task_parallel_is():
    named = [s for s in readme_sentences() if TASK_PARALLEL_ENV in s]
    assert named, "one sentence in 'How to run it' must name TASK_PARALLEL"
    sentence = named[0]
    assert "8" in sentence and "1" in sentence, "the range and the default"


def test_the_readme_says_what_active_seconds_is():
    named = [s for s in readme_sentences() if "active_seconds" in s]
    assert named, "one sentence in 'How to run it' must name active_seconds"
    sentence = named[0]
    assert "stopped" in sentence or "resumed" in sentence, "and why it is not elapsed time"


def test_the_readme_says_what_the_new_result_fields_are():
    sentences = readme_sentences()
    named = [s for s in sentences if "active_hours" in s and "solved_per_hour" in s]
    assert named, "one sentence must name active_hours and solved_per_hour"
    sentence = named[0]
    for field in (
        "output_tokens",
        "tests_edited_attempts",
        "test_edit_tasks_lost",
    ):
        assert field in sentence, field
    for word in ("number_not_in_source", "unknown_source", "too_few_facts", "no_facts"):
        assert word in sentence, word
