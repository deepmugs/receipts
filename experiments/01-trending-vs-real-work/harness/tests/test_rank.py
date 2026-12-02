"""Ranking: what counts towards the bar, what stops a rank, and what it prints.

Every rank here reads hand-written leg files in a temporary folder and writes its
result there too, so the run needs no server, no task set and no results folder,
and passes whether or not results/result.json exists.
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
from bench.rank import (  # noqa: E402
    BAR,
    KEPT_LABEL,
    METRIC,
    REQUIRED_LABELS,
    RankError,
    call_reproduced,
    load_legs,
    rank,
    rank_document,
    rank_from_env,
)
from bench.taskset import load_task_set  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "tasks"
SET_SHA = load_task_set(FIXTURES).set_sha256
TASKS = [("t01", "build"), ("t02", "fact")]


def leg_document(label, scores, note="runtime 1.0", finished=True, set_sha=SET_SHA, check_parallel=2):
    """A leg file as bench.leg writes it: label, note, set hash, the number of
    checks it ran at once, finished, tasks."""
    return {
        "set_sha256": set_sha,
        "label": label,
        "note": note,
        "check_parallel": check_parallel,
        "served_model": f"{label}-served",
        "request_settings": {"reasoning_effort": "medium"},
        "started_at": "2025-12-01T09:00:00",
        "finished_at": "2025-12-01T11:00:00" if finished else None,
        "finished": finished,
        "tasks": [
            {
                "id": tid,
                "kind": kind,
                "score": int(scores.get(tid, 0)),
                "attempts": 1,
                "seconds": 1.5,
                "output_tokens": 40,
            }
            for tid, kind in TASKS
        ],
    }


def write_legs(folder, documents):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for document in documents:
        (folder / f"{document['label']}.json").write_text(
            json.dumps(document, indent=2), encoding="utf-8"
        )
    return folder


def required_legs(kept=(1, 1), rejected_a=(0, 0), rejected_b=(0, 0)):
    ids = [tid for tid, _kind in TASKS]
    return [
        leg_document(KEPT_LABEL, dict(zip(ids, kept))),
        leg_document("qwen3.6-35b-a3b", dict(zip(ids, rejected_a))),
        leg_document("inkling-2-mini", dict(zip(ids, rejected_b))),
    ]


def rank_in(tmp_path, documents, ran_at="2025-12-01T12:00:00"):
    legs_dir = write_legs(tmp_path / "legs", documents)
    out = io.StringIO()
    result = tmp_path / "out" / "result.json"
    document = rank(legs_dir=str(legs_dir), result_out=str(result), out=out, ran_at=ran_at)
    on_disk = json.loads(result.read_text(encoding="utf-8"))
    return document, on_disk, out.getvalue()


# -- the result document --------------------------------------------------


def test_the_result_holds_exactly_the_named_keys(tmp_path):
    document, on_disk, _out = rank_in(tmp_path, required_legs((1, 1), (0, 0), (0, 1)))
    assert sorted(document) == sorted(on_disk)
    assert sorted(document) == [
        "bar",
        "check_parallel",
        "inputs",
        "measured",
        "method",
        "metric",
        "passed",
        "ran_at",
        "ranking",
        "task_parallel",
        "unit",
    ]
    assert document["bar"] == "2 of 2 real-use calls reproduced, on 20 real tasks"
    assert document["bar"] == BAR
    assert document["metric"] == METRIC
    assert "Qwen3.8-27B" in document["metric"]
    assert document["unit"]
    assert document["method"] == document["method"].strip()
    assert document["method"].endswith(".") and "\n" not in document["method"]
    assert document["ran_at"] == "2025-12-01T12:00:00"


def test_two_reproduced_calls_pass_the_bar(tmp_path):
    document, on_disk, out = rank_in(tmp_path, required_legs((1, 1), (0, 0), (0, 0)))
    assert document["measured"] == 2
    assert document["passed"] is True
    assert on_disk["passed"] is True
    assert "measured 2 of 2" in out


def test_inputs_gives_counts_the_set_prefix_and_every_note(tmp_path):
    documents = required_legs((1, 1), (0, 0), (0, 0))
    documents.append(leg_document("qwen3.8-flash-next", {"t01": 1, "t02": 0}, note="extra run"))
    document, _on_disk, _out = rank_in(tmp_path, documents)
    inputs = document["inputs"]
    assert inputs["tasks"] == {"build": 1, "fact": 1}
    assert inputs["set_sha256"] == SET_SHA[:12]
    assert len(inputs["set_sha256"]) == 12
    assert inputs["legs"] == {
        KEPT_LABEL: "runtime 1.0",
        "inkling-2-mini": "runtime 1.0",
        "qwen3.6-35b-a3b": "runtime 1.0",
        "qwen3.8-flash-next": "extra run",
    }


def test_ranking_lists_every_leg_by_total_highest_first_with_subtotals(tmp_path):
    documents = required_legs((1, 1), (1, 0), (0, 0))
    documents.append(leg_document("extra-low", {"t01": 0, "t02": 0}, note="slow build"))
    document, _on_disk, _out = rank_in(tmp_path, documents)
    ranking = document["ranking"]
    assert [entry["label"] for entry in ranking] == [
        KEPT_LABEL,
        "qwen3.6-35b-a3b",
        "extra-low",
        "inkling-2-mini",
    ]
    totals = [entry["total"] for entry in ranking]
    assert totals == sorted(totals, reverse=True)
    first = ranking[0]
    # the score keys, plus what the leg cost and why its attempts ended (T-003)
    assert sorted(first) == [
        "active_hours",
        "build",
        "fact",
        "label",
        "note",
        "outcomes",
        "output_tokens",
        "solved_per_hour",
        "test_edit_tasks_lost",
        "tests_edited_attempts",
        "total",
    ]
    assert (first["total"], first["build"], first["fact"]) == (2, 1, 1)
    assert ranking[1]["build"] == 1 and ranking[1]["fact"] == 0
    assert ranking[1]["total"] == 1


# -- what counts as a reproduced call ------------------------------------


def test_a_tie_is_not_a_reproduced_call(tmp_path):
    # kept 2, qwen3.6 tied at 2, inkling 0: one call reproduced, not two
    document, on_disk, _out = rank_in(tmp_path, required_legs((1, 1), (1, 1), (0, 0)))
    assert document["measured"] == 1
    assert document["passed"] is False
    assert on_disk["passed"] is False
    assert call_reproduced(2, 2) is False
    assert call_reproduced(3, 2) is True


def test_a_lower_kept_total_reproduces_nothing(tmp_path):
    document, _on_disk, _out = rank_in(tmp_path, required_legs((0, 0), (1, 0), (0, 1)))
    assert document["measured"] == 0
    assert document["passed"] is False


@pytest.mark.parametrize("extra_scores", [{"t01": 1, "t02": 1}, {"t01": 0, "t02": 0}])
def test_an_extra_leg_never_moves_the_bar(tmp_path, extra_scores):
    base = required_legs((1, 1), (0, 0), (0, 0))
    plain, _on_disk, _out = rank_in(tmp_path / "a", base)
    with_extra = list(base)
    with_extra.append(leg_document("qwen3.8-flash-next", extra_scores, note="extra"))
    second, _disk, _out2 = rank_in(tmp_path / "b", with_extra)
    assert second["measured"] == plain["measured"] == 2
    assert second["passed"] is plain["passed"] is True


def test_an_extra_leg_cannot_rescue_a_tie(tmp_path):
    documents = required_legs((1, 1), (1, 1), (0, 0))
    documents.append(leg_document("helper-leg", {"t01": 1, "t02": 1}, note=""))
    document, _on_disk, _out = rank_in(tmp_path, documents)
    assert document["measured"] == 1
    assert document["passed"] is False
    assert document["ranking"][0]["total"] == 2


# -- rank refuses and writes nothing -------------------------------------


@pytest.mark.parametrize("missing", REQUIRED_LABELS)
def test_rank_refuses_without_a_required_leg(tmp_path, missing):
    documents = [d for d in required_legs((1, 1), (0, 0), (0, 0)) if d["label"] != missing]
    legs_dir = write_legs(tmp_path / "legs", documents)
    result = tmp_path / "out" / "result.json"
    with pytest.raises(RankError) as caught:
        rank(legs_dir=str(legs_dir), result_out=str(result), out=io.StringIO())
    assert missing in str(caught.value)
    assert not result.exists()
    assert not (tmp_path / "out").exists()


def test_rank_refuses_an_unfinished_leg(tmp_path):
    documents = required_legs((1, 1), (0, 0), (0, 0))
    documents[2]["finished"] = False
    documents[2]["finished_at"] = None
    legs_dir = write_legs(tmp_path / "legs", documents)
    result = tmp_path / "out" / "result.json"
    with pytest.raises(RankError) as caught:
        rank(legs_dir=str(legs_dir), result_out=str(result), out=io.StringIO())
    assert "not finished" in str(caught.value)
    assert not result.exists()


def test_rank_refuses_a_leg_of_another_task_set(tmp_path):
    documents = required_legs((1, 1), (0, 0), (0, 0))
    documents[1]["set_sha256"] = "0" * 64
    legs_dir = write_legs(tmp_path / "legs", documents)
    result = tmp_path / "out" / "result.json"
    with pytest.raises(RankError) as caught:
        rank(legs_dir=str(legs_dir), result_out=str(result), out=io.StringIO())
    assert "different task set" in str(caught.value)
    assert not result.exists()


def test_rank_refuses_a_leg_whose_task_ids_differ_from_another_leg(tmp_path):
    """A leg that skipped or invented a task would skew every total."""
    documents = required_legs((1, 1), (0, 0), (0, 0))
    documents[1]["tasks"] = [documents[1]["tasks"][0]]  # t02 never ran
    legs_dir = write_legs(tmp_path / "legs", documents)
    result = tmp_path / "out" / "result.json"
    with pytest.raises(RankError) as caught:
        rank(legs_dir=str(legs_dir), result_out=str(result), out=io.StringIO())
    message = str(caught.value)
    assert "qwen3.6-35b-a3b" in message
    assert "t02" in message
    assert not result.exists()


def test_rank_refuses_a_leg_that_ran_an_extra_task(tmp_path):
    documents = required_legs((1, 1), (0, 0), (0, 0))
    documents[2]["tasks"].append(
        {"id": "t03", "kind": "build", "score": 1, "attempts": 1, "seconds": 2.0, "output_tokens": 9}
    )
    legs_dir = write_legs(tmp_path / "legs", documents)
    result = tmp_path / "out" / "result.json"
    with pytest.raises(RankError) as caught:
        rank(
            legs_dir=str(legs_dir),
            result_out=str(result),
            out=io.StringIO(),
            manifest_ids=["t01", "t02"],
        )
    message = str(caught.value)
    assert "inkling-2-mini" in message and "t03" in message
    assert not result.exists()


def test_rank_refuses_a_leg_that_ran_an_extra_task_without_a_manifest(tmp_path):
    """With no manifest to compare with, legs must still agree with one another."""
    documents = required_legs((1, 1), (0, 0), (0, 0))
    documents[2]["tasks"].append(
        {"id": "t03", "kind": "build", "score": 1, "attempts": 1, "seconds": 2.0, "output_tokens": 9}
    )
    legs_dir = write_legs(tmp_path / "legs", documents)
    result = tmp_path / "out" / "result.json"
    with pytest.raises(RankError) as caught:
        rank(legs_dir=str(legs_dir), result_out=str(result), out=io.StringIO())
    message = str(caught.value)
    assert "t03" in message
    assert any(label in message for label in REQUIRED_LABELS)
    assert not result.exists()


def test_rank_refuses_a_leg_whose_task_ids_differ_from_the_manifest(tmp_path):
    """The manifest of the task set is the reference, not the legs agreeing by luck."""
    documents = required_legs((1, 1), (0, 0), (0, 0))
    # every leg agrees on t01 alone, but the set lists t01 and t02
    for document in documents:
        document["tasks"] = [document["tasks"][0]]
    legs_dir = write_legs(tmp_path / "legs", documents)
    result = tmp_path / "out" / "result.json"
    with pytest.raises(RankError) as caught:
        rank(
            legs_dir=str(legs_dir),
            result_out=str(result),
            out=io.StringIO(),
            manifest_ids=["t01", "t02"],
        )
    message = str(caught.value)
    assert "qwen3.8-27b" in message and "t02" in message
    assert not result.exists()


def test_rank_accepts_legs_that_match_the_manifest_exactly(tmp_path):
    """Guard for the rule above: a complete set of legs still ranks."""
    documents = required_legs((1, 1), (0, 0), (0, 0))
    legs_dir = write_legs(tmp_path / "legs", documents)
    result = tmp_path / "out" / "result.json"
    document = rank(
        legs_dir=str(legs_dir),
        result_out=str(result),
        out=io.StringIO(),
        manifest_ids=[tid for tid, _kind in TASKS],
    )
    assert document["measured"] == 2


def test_the_cli_rank_reads_the_manifest_of_tasks_dir(tmp_path, capsys):
    documents = required_legs((1, 1), (0, 0), (0, 0))
    documents[0]["tasks"] = [documents[0]["tasks"][0]]
    legs_dir = write_legs(tmp_path / "legs", documents)
    result = tmp_path / "out" / "result.json"
    code = main(
        ["rank"],
        environ={
            "LEGS_DIR": str(legs_dir),
            "RESULT_OUT": str(result),
            "TASKS_DIR": str(FIXTURES),
        },
    )
    assert code == 1
    err = capsys.readouterr().err
    assert KEPT_LABEL in err and "t02" in err
    assert not result.exists()


def test_a_legs_folder_with_no_manifest_still_ranks_agreeing_legs(tmp_path):
    _document, _on_disk, _out = rank_in(tmp_path, required_legs((1, 1), (0, 0), (0, 0)))
    assert _document["measured"] == 2


def test_rank_refuses_two_leg_files_with_the_same_label(tmp_path):
    documents = required_legs((1, 1), (0, 0), (0, 0))
    legs_dir = write_legs(tmp_path / "legs", documents)
    duplicate = leg_document(KEPT_LABEL, {"t01": 1, "t02": 0}, note="a second copy")
    (legs_dir / "kept-copy.json").write_text(json.dumps(duplicate), encoding="utf-8")
    # the duplicate names itself qwen3.8-27b although its file is kept-copy.json:
    # the label must match its file name first
    result = tmp_path / "out" / "result.json"
    with pytest.raises(RankError) as caught:
        rank(legs_dir=str(legs_dir), result_out=str(result), out=io.StringIO())
    assert "kept-copy.json" in str(caught.value)
    assert not result.exists()


def test_rank_refuses_a_label_carried_by_two_files_named_for_it(tmp_path):
    documents = required_legs((1, 1), (0, 0), (0, 0))
    legs_dir = write_legs(tmp_path / "legs", documents)
    (legs_dir / "second-name.json").write_text(
        json.dumps({**documents[0], "label": "second-name", "note": "same label twice"}),
        encoding="utf-8",
    )
    (legs_dir / "second-name-2.json").write_text(
        json.dumps({**documents[0], "label": "second-name"}), encoding="utf-8"
    )
    result = tmp_path / "out" / "result.json"
    with pytest.raises(RankError) as caught:
        rank(legs_dir=str(legs_dir), result_out=str(result), out=io.StringIO())
    message = str(caught.value)
    assert "second-name" in message
    assert "second-name.json" in message and "second-name-2.json" in message
    assert not result.exists()


def test_rank_refuses_a_label_that_is_not_its_file_name(tmp_path):
    documents = required_legs((1, 1), (0, 0), (0, 0))
    legs_dir = write_legs(tmp_path / "legs", documents)
    (legs_dir / "someone-else.json").write_text(
        json.dumps({**documents[0], "label": "qwen3.8-27b"}), encoding="utf-8"
    )
    result = tmp_path / "out" / "result.json"
    with pytest.raises(RankError) as caught:
        rank(legs_dir=str(legs_dir), result_out=str(result), out=io.StringIO())
    message = str(caught.value)
    assert "someone-else.json" in message and "qwen3.8-27b" in message
    assert not result.exists()


def test_rank_refuses_a_label_made_of_the_wrong_characters(tmp_path):
    documents = required_legs((1, 1), (0, 0), (0, 0))
    legs_dir = write_legs(tmp_path / "legs", documents)
    (legs_dir / "Has Space.json").write_text(
        json.dumps({**documents[0], "label": "Has Space"}), encoding="utf-8"
    )
    result = tmp_path / "out" / "result.json"
    with pytest.raises(RankError):
        rank(legs_dir=str(legs_dir), result_out=str(result), out=io.StringIO())
    assert not result.exists()


def test_rank_refuses_an_empty_or_missing_legs_folder(tmp_path):
    with pytest.raises(RankError):
        rank(legs_dir=str(tmp_path / "nowhere"), result_out=str(tmp_path / "r.json"))
    empty = tmp_path / "legs"
    empty.mkdir()
    with pytest.raises(RankError):
        rank(legs_dir=str(empty), result_out=str(tmp_path / "r.json"))
    assert not (tmp_path / "r.json").exists()


def test_rank_refuses_a_leg_file_that_is_not_usable(tmp_path):
    documents = required_legs((1, 1), (0, 0), (0, 0))
    legs_dir = write_legs(tmp_path / "legs", documents)
    (legs_dir / "broken.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(RankError) as caught:
        rank(legs_dir=str(legs_dir), result_out=str(tmp_path / "r.json"))
    assert "not valid JSON" in str(caught.value)
    assert not (tmp_path / "r.json").exists()


def test_load_legs_ignores_the_work_folder_and_dot_files(tmp_path):
    legs_dir = write_legs(tmp_path / "legs", required_legs((1, 1), (0, 0), (0, 0)))
    (legs_dir / ".work-qwen3.8-27b").mkdir()
    (legs_dir / ".hidden.json").write_text("{not json", encoding="utf-8")
    assert len(load_legs(legs_dir)) == 3


def test_the_cli_rank_reports_a_missing_leg_and_exits_non_zero(tmp_path, capsys):
    documents = [d for d in required_legs((1, 1), (0, 0), (0, 0)) if d["label"] != "inkling-2-mini"]
    legs_dir = write_legs(tmp_path / "legs", documents)
    result = tmp_path / "out" / "result.json"
    code = main(
        [
            "rank",
        ],
        environ={
            "LEGS_DIR": str(legs_dir),
            "RESULT_OUT": str(result),
            "TASKS_DIR": str(FIXTURES),
        },
    )
    assert code == 1
    assert "inkling-2-mini" in capsys.readouterr().err
    assert not result.exists()


# -- rank needs the manifest of the task set ----------------------------


def test_rank_refuses_when_tasks_dir_is_not_set(tmp_path, capsys):
    """Without the manifest rank could only compare the legs with each other, so
    three legs that all skipped the same task would still get a published result."""
    legs_dir = write_legs(tmp_path / "legs", required_legs((1, 1), (0, 0), (0, 0)))
    result = tmp_path / "out" / "result.json"
    code = main(["rank"], environ={"LEGS_DIR": str(legs_dir), "RESULT_OUT": str(result)})
    assert code == 1
    err = capsys.readouterr().err
    assert "TASKS_DIR" in err and "manifest" in err
    assert not result.exists()
    assert not (tmp_path / "out").exists()


def test_rank_refuses_a_tasks_dir_with_no_manifest(tmp_path, capsys):
    legs_dir = write_legs(tmp_path / "legs", required_legs((1, 1), (0, 0), (0, 0)))
    result = tmp_path / "out" / "result.json"
    empty = tmp_path / "not-a-set"
    empty.mkdir()
    code = main(
        [
            "rank",
        ],
        environ={
            "LEGS_DIR": str(legs_dir),
            "RESULT_OUT": str(result),
            "TASKS_DIR": str(empty),
        },
    )
    assert code == 1
    err = capsys.readouterr().err
    assert "manifest.json" in err
    assert not result.exists()


def test_rank_refuses_a_tasks_dir_that_is_not_a_folder(tmp_path, capsys):
    legs_dir = write_legs(tmp_path / "legs", required_legs((1, 1), (0, 0), (0, 0)))
    result = tmp_path / "out" / "result.json"
    code = main(
        [
            "rank",
        ],
        environ={
            "LEGS_DIR": str(legs_dir),
            "RESULT_OUT": str(result),
            "TASKS_DIR": str(tmp_path / "typo-in-the-name"),
        },
    )
    assert code == 1
    assert "manifest.json" in capsys.readouterr().err
    assert not result.exists()


def test_rank_needs_the_manifest_even_when_the_legs_agree(tmp_path, capsys):
    """Every leg skipped t02: agreeing legs are not a substitute for the manifest."""
    documents = required_legs((1, 1), (0, 0), (0, 0))
    for document in documents:
        document["tasks"] = [document["tasks"][0]]
    legs_dir = write_legs(tmp_path / "legs", documents)
    result = tmp_path / "out" / "result.json"
    code = main(
        [
            "rank",
        ],
        environ={
            "LEGS_DIR": str(legs_dir),
            "RESULT_OUT": str(result),
            "TASKS_DIR": str(FIXTURES),
        },
    )
    assert code == 1
    err = capsys.readouterr().err
    assert "t02" in err
    assert not result.exists()


def test_fixture_rank_uses_the_repo_fixtures_and_needs_no_tasks_dir(tmp_path):
    """Fixture mode reads this repo's made-up manifest, never the real task set."""
    legs_dir = write_legs(tmp_path / "legs", required_legs((1, 1), (0, 0), (0, 0)))
    result = tmp_path / "out" / "result.json"
    out = io.StringIO()
    assert (
        rank_from_env(
            {
                "LEGS_DIR": str(legs_dir),
                "RESULT_OUT": str(result),
                "MEASURE_FIXTURES": "1",
                "TASKS_DIR": str(tmp_path / "nowhere"),
            },
            out=out,
            ran_at="2025-12-01T12:00:00",
        )
        == 0
    )
    assert json.loads(result.read_text(encoding="utf-8"))["measured"] == 2


def test_fixture_rank_refuses_legs_that_miss_a_fixture_task(tmp_path):
    documents = required_legs((1, 1), (0, 0), (0, 0))
    for document in documents:
        document["tasks"] = [document["tasks"][0]]
    legs_dir = write_legs(tmp_path / "legs", documents)
    result = tmp_path / "out" / "result.json"
    with pytest.raises(RankError) as caught:
        rank_from_env(
            {"LEGS_DIR": str(legs_dir), "RESULT_OUT": str(result), "MEASURE_FIXTURES": "1"},
            out=io.StringIO(),
        )
    assert "t02" in str(caught.value)
    assert not result.exists()


def test_fixture_rank_needs_result_out(tmp_path):
    legs_dir = write_legs(tmp_path / "legs", required_legs((1, 1), (0, 0), (0, 0)))
    with pytest.raises(RankError) as caught:
        rank_from_env({"LEGS_DIR": str(legs_dir), "MEASURE_FIXTURES": "1"}, out=io.StringIO())
    assert "RESULT_OUT" in str(caught.value)


# -- the printed table ---------------------------------------------------


def test_the_table_has_one_column_per_leg_and_every_score(tmp_path):
    documents = required_legs((1, 1), (1, 0), (0, 0))
    documents.append(leg_document("extra-leg", {"t01": 0, "t02": 1}, note=""))
    _document, _on_disk, out = rank_in(tmp_path, documents)
    lines = out.splitlines()
    lines = [line for line in lines if not line.startswith("measured ")]
    header = lines[0].split()
    assert header == ["qwen3.8-27b", "extra-leg", "qwen3.6-35b-a3b", "inkling-2-mini"]
    rows = [line.split() for line in lines[1:]]
    named = {row[0]: row[1:] for row in rows if row[0] in ("total", "build", "fact")}
    assert named["total"] == ["2", "1", "1", "0"]
    assert named["build"] == ["1", "0", "1", "0"]
    assert named["fact"] == ["1", "1", "0", "0"]
    task_rows = {row[0]: row[2:] for row in rows if row[0].startswith("t")}
    assert task_rows["t01"] == ["1", "0", "1", "0"]
    assert task_rows["t02"] == ["1", "1", "0", "0"]
    assert len(lines[0].split()) == len(header)
    for line in lines[1:]:
        words = line.split()
        name_words = len(words) - len(header)
        assert name_words in (1, 2), line  # a row name is one word, or "tNN kind"
        # a value is a whole number, a decimal (the hours and rate rows), or `-`
        assert all(
            word.isdigit() or word == "-" or word.replace(".", "").isdigit()
            for word in words[-len(header) :]
        ), line


# -- what the result may name -------------------------------------------


PROTECTED = []
for _tid in ("t01", "t02"):
    _spec = load_task_set(FIXTURES).task(_tid).spec
    PROTECTED.append(_spec["title"])
    for _line in _spec.get("acceptance", []):
        PROTECTED.append(_line)
    for _block in _spec.get("material", []):
        PROTECTED.append(_block.splitlines()[0])
PROTECTED = [text for text in PROTECTED if len(text) >= 12]
assert len(PROTECTED) > 4


def test_the_result_names_tasks_only_by_id_and_kind(tmp_path):
    _document, on_disk, out = rank_in(tmp_path, required_legs((1, 1), (0, 0), (0, 0)))
    blob = json.dumps(on_disk) + out
    for text in PROTECTED:
        assert text not in blob, text
    for name in ("t01", "build", "t02", "fact"):
        assert name in blob


def test_rank_writes_one_file_and_leaves_no_scratch(tmp_path):
    _document, _on_disk, _out = rank_in(tmp_path, required_legs((1, 1), (0, 0), (0, 0)))
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["result.json"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["legs", "out"]
