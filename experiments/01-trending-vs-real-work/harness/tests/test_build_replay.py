"""Replays of the fixture build task: attempts, test edits, edit failures, timeouts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.build import MAX_ATTEMPTS, build_prompt, replay_build_task  # noqa: E402
from bench.edits import apply_edits, parse_edits  # noqa: E402
from bench.runners import LocalRunner  # noqa: E402
from bench.taskset import load_task_set  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "tasks"

GOOD_CODE = (
    '"""Fixed helper.\"\"\"\n\n\ndef total(values):\n'
    '    """Return the sum of values."""\n    result = 0\n'
    "    for value in values:\n        result += value\n    return result\n"
)


def task_set():
    return load_task_set(FIXTURES)


def task():
    return task_set().task("t01")


def answer(content):
    return json.dumps({"edits": [{"path": "src/widget.py", "content": content}]})


def replay(answers, tmp_path, timeout=60):
    asked = []

    def ask(prompt, number):
        asked.append(prompt)
        return answers[number - 1]

    outcome = replay_build_task(
        task(), ask, LocalRunner(scratch_dir=str(tmp_path)), tmp_path / "work", timeout=timeout
    )
    return outcome, asked


def test_prompt_holds_the_prompted_material():
    prompt = build_prompt(task())
    spec = task().spec
    for line in spec["acceptance"]:
        assert line in prompt
    for command in spec["checks"]:
        assert command in prompt
    assert "src/widget.py" in prompt
    assert "tests/test_widget.py" in prompt
    assert "checks/run_widget.sh" in prompt
    # the code file's base text is shown
    assert "Return the sum of values, or 0 for an empty list." in prompt
    # the given test from real/ is shown and labelled
    assert "test_negative_values" in prompt
    assert "must not change" in prompt
    # the edit format is stated
    assert "\"content\"" in prompt
    assert "replacements" in prompt
    assert "exactly once" in prompt


def test_prompt_holds_no_other_file_contents():
    prompt = build_prompt(task())
    # base/tests/test_widget.py is not a given test and not a code file: its text
    # must not appear beyond the file list. It has no unique text of its own, so
    # check the helper text of the shell script instead, which is neither.
    assert "widget check ok" not in prompt
    assert "bad total" not in prompt


def test_correct_on_attempt_two_scores_one_with_two_attempts(tmp_path):
    wrong = answer("def total(values):\n    return 0\n")
    outcome, asked = replay([wrong, answer(GOOD_CODE)], tmp_path)
    assert outcome.score == 1
    assert outcome.attempts == 2
    assert len(asked) == 2
    assert outcome.seconds >= 0
    assert outcome.output_tokens > 0


def test_retry_prompt_adds_current_files_and_failing_output(tmp_path):
    wrong = answer("def total(values):\n    return 0\n")
    outcome, asked = replay([wrong, answer(GOOD_CODE)], tmp_path)
    assert outcome.score == 1
    second = asked[1]
    assert "Files as they now stand" in second
    assert "return 0" in second
    assert "Failing checks" in second
    assert second.count(second.splitlines()[0]) >= 1
    assert "python3 -m pytest" in second


def test_editing_only_the_given_test_scores_zero_and_is_recorded(tmp_path):
    edited = json.dumps(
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
    outcome, asked = replay([edited, edited, edited], tmp_path)
    assert outcome.score == 0
    assert outcome.attempts == MAX_ATTEMPTS
    assert outcome.test_edits == ["tests/test_widget.py"]
    assert outcome.attempt_records[0]["test_edits"] == ["tests/test_widget.py"]
    # the given test was put back, so the check still really ran against it
    first = outcome.attempt_records[0]["results"]
    assert any(not r["ok"] for r in first)


def test_search_block_that_does_not_match_fails_the_attempt(tmp_path):
    broken = json.dumps(
        {
            "edits": [
                {
                    "path": "src/widget.py",
                    "replacements": [{"old": "this text is not in the file", "new": "x"}],
                }
            ]
        }
    )
    outcome, asked = replay([broken, answer(GOOD_CODE)], tmp_path)
    assert outcome.score == 1
    assert outcome.attempts == 2
    assert "not in the file" in outcome.attempt_records[0]["failure"]
    assert "not in the file" in asked[1]


def test_search_block_found_twice_is_reported(tmp_path):
    text = 'def total(values):\n    result = 0\n    result = 0\n    return result\n'
    from bench.runners import copy_project

    folder = tmp_path / "proj"
    copy_project(task().folder / "base", folder)
    (folder / "src" / "widget.py").write_text(text, encoding="utf-8")
    edits = parse_edits(
        json.dumps(
            {"edits": [{"path": "src/widget.py", "replacements": [{"old": "result = 0", "new": "x"}]}]}
        )
    )
    result = apply_edits(folder, edits)
    assert not result.ok
    assert "2 times" in result.failure.reason


def test_path_outside_the_project_fails_the_attempt(tmp_path):
    escape = json.dumps({"edits": [{"path": "../escape.py", "content": "x\n"}]})
    outcome, asked = replay([escape, answer(GOOD_CODE)], tmp_path)
    assert outcome.score == 1
    assert "outside the project" in outcome.attempt_records[0]["failure"]
    assert "outside the project" in asked[1]


def test_replacements_on_a_missing_file_fails_the_attempt(tmp_path):
    missing = json.dumps(
        {
            "edits": [
                {
                    "path": "src/not_there.py",
                    "replacements": [{"old": "anything", "new": "x"}],
                }
            ]
        }
    )
    outcome, asked = replay([missing, answer(GOOD_CODE)], tmp_path)
    assert outcome.score == 1
    assert outcome.attempts == 2
    reason = outcome.attempt_records[0]["failure"]
    assert "not there to replace text in" in reason
    assert "not there to replace text in" in asked[1]


def test_replacements_on_a_folder_fails_the_attempt(tmp_path):
    folder = json.dumps(
        {
            "edits": [
                {"path": "src", "replacements": [{"old": "anything", "new": "x"}]}
            ]
        }
    )
    outcome, asked = replay([folder, answer(GOOD_CODE)], tmp_path)
    assert outcome.score == 1
    assert "not there to replace text in" in outcome.attempt_records[0]["failure"]


def test_reported_usage_tokens_are_added_up(tmp_path):
    answers = [
        (answer("def total(values):\n    return 0\n"), {"completion_tokens": 12}),
        (answer(GOOD_CODE), {"completion_tokens": 88}),
    ]
    asked = []

    def ask(prompt, number):
        asked.append(prompt)
        return answers[number - 1]

    outcome = replay_build_task(
        task(), ask, LocalRunner(scratch_dir=str(tmp_path)), tmp_path / "work", timeout=60
    )
    assert outcome.score == 1
    assert outcome.attempts == 2
    assert outcome.output_tokens == 100
    assert outcome.token_fallbacks == 0


def test_a_missing_usage_falls_back_and_is_recorded(tmp_path):
    outcome, _ = replay([answer(GOOD_CODE)], tmp_path)
    assert outcome.score == 1
    assert outcome.token_fallbacks == 1
    assert outcome.output_tokens > 0


def test_answer_that_is_not_json_fails_the_attempt(tmp_path):
    outcome, asked = replay(["not json at all", answer(GOOD_CODE)], tmp_path)
    assert outcome.score == 1
    assert outcome.attempts == 2
    assert "not valid JSON" in outcome.attempt_records[0]["failure"]


def test_check_past_its_time_limit_fails_the_attempt(tmp_path):
    slow = answer(GOOD_CODE)
    asked = []

    def ask(prompt, number):
        asked.append(prompt)
        return slow

    task_obj = task()
    task_obj.spec["checks"] = ["sleep 5", "python3 -m pytest -q tests/test_widget.py"]
    outcome = replay_build_task(task_obj, ask, LocalRunner(scratch_dir=str(tmp_path)), tmp_path / "w", timeout=1)
    assert outcome.score == 0
    assert outcome.attempts == MAX_ATTEMPTS
    first = outcome.attempt_records[0]["results"]
    sleeping = [r for r in first if r["command"] == "sleep 5"][0]
    assert sleeping["timed_out"]
    assert "timed out" in sleeping["output"]


def test_deleting_a_file_removes_it(tmp_path):
    task_obj = task()
    task_obj.spec["deleted_files"] = ["src/__init__.py"]
    asked = []

    def ask(prompt, number):
        asked.append(prompt)
        return answer(GOOD_CODE)

    outcome = replay_build_task(task_obj, ask, LocalRunner(scratch_dir=str(tmp_path)), tmp_path / "w")
    assert outcome.score == 1
    assert not (outcome.workdir / "src" / "__init__.py").exists()


def test_failed_request_fails_the_attempt_but_retry_can_pass(tmp_path):
    calls = {"n": 0}

    def ask(prompt, number):
        calls["n"] += 1
        if number == 1:
            raise TimeoutError("the request took too long")
        return answer(GOOD_CODE)

    outcome = replay_build_task(task(), ask, LocalRunner(scratch_dir=str(tmp_path)), tmp_path / "w")
    assert outcome.score == 1
    assert outcome.attempts == 2
    assert "request failed" in outcome.attempt_records[0]["failure"]


@pytest.fixture(autouse=True)
def _clean_env():
    yield
