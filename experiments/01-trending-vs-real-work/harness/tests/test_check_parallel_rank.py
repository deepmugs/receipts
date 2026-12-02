"""`rank` and the shared CHECK_PARALLEL.

Checks that start a small server of their own fail at random when too many run at
once, so a leg that ran 6 at a time is a different measurement from one that ran 2.
Ranking therefore refuses, writing nothing, when the legs do not all name the same
number, and the result carries the number they agree on. A leg that names no number
at all counts as a difference of its own and is shown as `none`, so no result can be
published without the shared number. A leg whose file holds a whole number outside
the range a leg can be started with is shown as that raw value rather than as `none`.
Either way the message names the leg and says to run it again under a new label, since
a leg file cannot be given its number after the fact.

Every leg here is hand-written into a temporary folder, so no server, task set or
results folder is needed.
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

from bench.rank import RankError, rank  # noqa: E402
from bench.runners import CHECK_PARALLEL_ENV  # noqa: E402
from bench.taskset import load_task_set  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "tasks"
SET_SHA = load_task_set(FIXTURES).set_sha256
REQUIRED = ("qwen3.8-27b", "qwen3.6-35b-a3b", "inkling-2-mini")
TASKS = [("t01", "build"), ("t02", "fact")]
SCORES = {"qwen3.8-27b": (1, 1), "qwen3.6-35b-a3b": (0, 0), "inkling-2-mini": (0, 1)}
# any extra leg scores like a rejected one, so it never moves the bar
DEFAULT_SCORES = (0, 0)


def leg_document(label, check_parallel=2):
    """One finished leg file, as bench.leg writes it."""
    document = {
        "set_sha256": SET_SHA,
        "label": label,
        "note": "runtime 1.0",
        "served_model": f"{label}-served",
        "request_settings": {},
        "started_at": "2025-12-01T09:00:00",
        "finished_at": "2025-12-01T11:00:00",
        "finished": True,
        "tasks": [
            {
                "id": tid,
                "kind": kind,
                "score": score,
                "attempts": 1,
                "seconds": 1.5,
                "output_tokens": 40,
            }
            for (tid, kind), score in zip(TASKS, SCORES.get(label, DEFAULT_SCORES))
        ],
    }
    if check_parallel is not None:
        document["check_parallel"] = check_parallel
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
    document = rank(
        legs_dir=str(legs_dir),
        result_out=str(result),
        out=io.StringIO(),
        ran_at="2025-12-01T12:00:00",
    )
    return document, json.loads(result.read_text(encoding="utf-8"))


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


# -- legs that do not all agree ------------------------------------------


def test_rank_refuses_two_numbers_and_names_every_leg_with_its_number(tmp_path):
    """One leg at 3 among two at 2: the ranking would mix measurements."""
    documents = [
        leg_document("qwen3.8-27b", 2),
        leg_document("qwen3.6-35b-a3b", 3),
        leg_document("inkling-2-mini", 2),
    ]
    message = refuse(tmp_path, documents)
    assert "CHECK_PARALLEL" in message
    assert "qwen3.8-27b ran 2" in message
    assert "qwen3.6-35b-a3b ran 3" in message
    assert "inkling-2-mini ran 2" in message


def test_rank_shows_a_leg_with_no_number_as_none(tmp_path):
    """A leg that does not say its number is shown as `none`, beside the numbers."""
    documents = [
        leg_document("qwen3.8-27b", 2),
        leg_document("qwen3.6-35b-a3b", 2),
        leg_document("inkling-2-mini", None),
    ]
    message = refuse(tmp_path, documents)
    assert "inkling-2-mini ran none" in message
    assert "qwen3.8-27b ran 2" in message and "qwen3.6-35b-a3b ran 2" in message


@pytest.mark.parametrize("bad", [None, "2", True, 1.5, [], {}])
def test_a_leg_that_does_not_name_a_plain_number_is_none_and_refuses(tmp_path, bad):
    """A value that is not a plain whole number is no number at all: it refuses the
    ranking by itself and shows as `none`, so it cannot be mistaken for 0. A whole
    number outside the allowed range is a number and is shown as it stands."""
    documents = [
        leg_document("qwen3.8-27b", 2),
        leg_document("qwen3.6-35b-a3b", 2),
        leg_document("inkling-2-mini", bad),
    ]
    message = refuse(tmp_path, documents)
    assert "inkling-2-mini ran none" in message
    assert "qwen3.8-27b ran 2" in message and "qwen3.6-35b-a3b ran 2" in message


def test_rank_refuses_when_no_leg_says_its_number_and_shows_only_none(tmp_path):
    """Legs from a tool that recorded nothing are not comparable and leave no result:
    today they rank together and the result carries no number at all."""
    documents = [leg_document(label, None) for label in REQUIRED]
    message = refuse(tmp_path, documents)
    assert "CHECK_PARALLEL" in message
    for label in REQUIRED:
        assert f"leg {label} ran none" in message


def test_rank_refuses_three_different_numbers(tmp_path):
    documents = [
        leg_document("qwen3.8-27b", 1),
        leg_document("qwen3.6-35b-a3b", 4),
        leg_document("inkling-2-mini", 6),
    ]
    message = refuse(tmp_path, documents)
    assert "qwen3.8-27b ran 1" in message
    assert "qwen3.6-35b-a3b ran 4" in message
    assert "inkling-2-mini ran 6" in message


def test_rank_refuses_an_extra_leg_at_a_different_number(tmp_path):
    """An extra leg cannot be shown under a measurement the required legs did not use."""
    documents = [leg_document(label, 2) for label in REQUIRED]
    documents.append(leg_document("qwen3.8-flash-next", 5))
    message = refuse(tmp_path, documents)
    assert "qwen3.8-flash-next ran 5" in message


# -- legs that agree ------------------------------------------------------


def test_rank_of_agreeing_legs_carries_the_shared_number(tmp_path):
    """Guard for behaviour that already worked, plus the result always having the key."""
    document, on_disk = rank_folder(
        tmp_path, [leg_document(label, 3) for label in REQUIRED]
    )
    assert document["check_parallel"] == 3
    assert on_disk["check_parallel"] == 3
    assert on_disk["measured"] == 2 and on_disk["passed"] is True
    assert on_disk["bar"] == "2 of 2 real-use calls reproduced, on 20 real tasks"


@pytest.mark.parametrize("value", [1, 2, 6])
def test_the_shared_number_is_written_whatever_it_is(tmp_path, value):
    _document, on_disk = rank_folder(tmp_path, [leg_document(label, value) for label in REQUIRED])
    assert on_disk["check_parallel"] == value


def test_a_recorded_number_out_of_range_shows_its_raw_value(tmp_path):
    """A leg file that holds 9 says 9, so the owner can see what the file really
    holds, rather than the same `none` a leg that recorded nothing gives."""
    documents = [
        leg_document("qwen3.8-27b", 2),
        leg_document("qwen3.6-35b-a3b", 2),
        leg_document("inkling-2-mini", 9),
    ]
    message = refuse(tmp_path, documents)
    assert "inkling-2-mini ran 9" in message
    assert "inkling-2-mini ran none" not in message
    assert "1 to 6" in message


def test_a_leg_with_no_number_is_named_and_told_to_use_a_new_label(tmp_path):
    """An old leg file cannot be given its number after the fact, so the message
    says what to do with it: run the leg again under a different label."""
    documents = [
        leg_document("qwen3.8-27b", 2),
        leg_document("qwen3.6-35b-a3b", 2),
        leg_document("inkling-2-mini", None),
    ]
    message = refuse(tmp_path, documents)
    assert "inkling-2-mini" in message
    assert "re-run" in message and "new label" in message


def test_a_leg_out_of_range_is_told_to_use_a_new_label(tmp_path):
    documents = [
        leg_document("qwen3.8-27b", 2),
        leg_document("qwen3.6-35b-a3b", 2),
        leg_document("inkling-2-mini", 0),
    ]
    message = refuse(tmp_path, documents)
    assert "inkling-2-mini ran 0" in message
    assert "re-run" in message and "new label" in message


def test_measure_rank_on_legs_at_two_numbers_exits_non_zero_and_writes_nothing(
    tmp_path,
):
    """The owner's own command: `sh scripts/measure.sh rank` on legs that disagree.

    It must fail, say which leg ran what, and leave RESULT_OUT uncreated, so a
    ranking that mixes measurements can never reach results/result.json.
    """
    import os
    import subprocess

    legs_dir = tmp_path / "legs"
    legs_dir.mkdir(parents=True, exist_ok=True)
    for label, number in (
        ("qwen3.8-27b", 2),
        ("qwen3.6-35b-a3b", 4),
        ("inkling-2-mini", 2),
    ):
        (legs_dir / f"{label}.json").write_text(
            json.dumps(leg_document(label, number), indent=2), encoding="utf-8"
        )
    # an old extra leg that never recorded its number: it is named and the owner is
    # told what to do with it
    (legs_dir / "qwen3.8-flash-next.json").write_text(
        json.dumps(leg_document("qwen3.8-flash-next", None), indent=2), encoding="utf-8"
    )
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
    # the two legs that disagree name themselves and their numbers; the third ran
    # with the kept leg, so it is named too
    assert "qwen3.8-27b ran 2" in printed
    assert "qwen3.6-35b-a3b ran 4" in printed
    assert "inkling-2-mini ran 2" in printed
    assert "CHECK_PARALLEL" in printed
    # the leg whose file holds no number is told what to do with it
    assert "qwen3.8-flash-next ran none" in printed
    assert "re-run" in printed and "new label" in printed
    assert not result.exists()
    assert not result.parent.exists()
    assert sorted(p.name for p in legs_dir.iterdir()) == [
        "inkling-2-mini.json",
        "qwen3.6-35b-a3b.json",
        "qwen3.8-27b.json",
        "qwen3.8-flash-next.json",
    ]


def test_readme_how_to_run_it_tells_the_owner_the_default_and_the_setting():
    """The owner learns about the default and how to change it from the README."""
    body = (ROOT / "README.md").read_text(encoding="utf-8").split("## How to run it", 1)[1]
    body = body.split("\n## ", 1)[0]
    sentences = [" ".join(part.split()) for part in body.split(".")]
    named = [sentence for sentence in sentences if CHECK_PARALLEL_ENV in sentence]
    assert named, "one sentence in 'How to run it' must name CHECK_PARALLEL"
    sentence = named[0]
    assert "2 at a time" in sentence
    assert "default" in sentence
    assert "server" in sentence, "and why: checks that start a server of their own"


def test_the_shared_number_does_not_move_any_other_key(tmp_path):
    """The same legs, ranked at 2 and then at 5: only the number differs."""
    _low, low_disk = rank_folder(tmp_path / "a", [leg_document(label, 2) for label in REQUIRED])
    _high, high_disk = rank_folder(tmp_path / "b", [leg_document(label, 5) for label in REQUIRED])
    assert low_disk["check_parallel"] == 2 and high_disk["check_parallel"] == 5
    low_disk.pop("check_parallel")
    high_disk.pop("check_parallel")
    assert low_disk == high_disk
