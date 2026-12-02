"""Replay one build task: prompt, apply the answer's edits, check, retry, score.

One task is worked on in a folder of its own. Each attempt starts from base/ (or
from the state the last attempt left), applies the answer's edits, copies the
recorded given tests back over the result so edits to tests never help, and
removes deleted_files. Then every check runs at once in the offline runner.

A build task scores 1 when every check passes within 3 attempts, else 0.
Attempts, seconds and output tokens are recorded.

Nothing here puts task text into the repo: prompts are built from the task folder
and handed to the caller's ask function; only ids and fixed words are logged.
"""

from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from bench.edits import EditFormatError, apply_edits, parse_edits
from bench.runners import (
    DEFAULT_CHECK_PARALLEL,
    OUTPUT_TAIL,
    TIMEOUT_SECONDS,
    copy_project,
    run_checks,
    tail,
)

MAX_ATTEMPTS = 3
RETRY_CAP = MAX_ATTEMPTS - 1

# Fixed words only: what one build attempt ended as, with nothing from the task in it.
OUTCOME_REQUEST_FAILED = "request_failed"
OUTCOME_UNUSABLE_ANSWER = "unusable_answer"
OUTCOME_EDIT_NOT_APPLIED = "edit_not_applied"
OUTCOME_CHECKS_FAILED = "checks_failed"
OUTCOME_PASSED = "passed"
BUILD_OUTCOMES = (
    OUTCOME_REQUEST_FAILED,
    OUTCOME_UNUSABLE_ANSWER,
    OUTCOME_EDIT_NOT_APPLIED,
    OUTCOME_CHECKS_FAILED,
    OUTCOME_PASSED,
)

# The words the edit step's own reasons begin with, as they are raised in
# bench.edits. A failed request always says `the request failed`, an unparseable
# answer always says `the answer is not usable`, so anything else is the edit step
# not applying an edit. Nothing is read out of the reason itself.
_EDIT_NOT_APPLIED_REASONS = (
    "outside the project",
    "not there to replace text in",
    "search text is not in the file",
    "search text is there",
    "the edit to",
)

EDIT_FORMAT = (
    "Answer with JSON only: {\"edits\": [ ... ]}. Each edit is either\n"
    "  {\"path\": \"<path relative to the project root>\", \"content\": \"<the file's whole new text>\"}\n"
    "or\n"
    "  {\"path\": \"<path>\", \"replacements\": [{\"old\": \"<exact text to find>\", \"new\": \"<replacement text>\"}]}.\n"
    "In a replacements block the old text must appear exactly once in the file.\n"
    "A path must stay inside the project folder."
)


def _build_outcome_word(failure_reason):
    """The fixed outcome word for one build attempt's failure reason.

    The reason's own words are never handed on: a request failure and an unusable
    answer have a fixed head, and everything else is the edit step refusing an edit.
    """
    text = failure_reason or ""
    if text.startswith("the request failed"):
        return OUTCOME_REQUEST_FAILED
    if text.startswith("the answer is not usable"):
        return OUTCOME_UNUSABLE_ANSWER
    # any other reason is the edit step refusing an edit
    return OUTCOME_EDIT_NOT_APPLIED


def project_files(root):
    """Paths of every file under a folder, relative to it, sorted."""
    root = Path(root)
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            found.append((Path(dirpath) / name).relative_to(root).as_posix())
    return sorted(found)


def read_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return None


def build_prompt(task, state=None):
    """The first prompt for a build task, or a retry prompt.

    The first prompt holds the title, the acceptance sentences, the check commands,
    the paths of all files in base/, the full text of each code_files path that
    exists in base/, and the full text of each given test from real/, labelled as
    tests the answer must pass and must not change. It holds no other file contents.
    A retry adds the files as they now stand and the tail of each failing output.
    """
    base = task.folder / "base"
    spec = task.spec
    parts = [f"Task {task.id}: {spec['title']}", "", "Acceptance:"]
    parts += [f"- {line}" for line in spec["acceptance"]]
    parts += ["", "Check commands, run from the project root:"]
    parts += [f"- {command}" for command in spec["checks"]]
    parts += ["", "Files in the project:"]
    parts += [f"- {rel}" for rel in project_files(base)]
    parts += ["", "Current text of the code you may change:"]
    for rel in spec["code_files"]:
        text = read_text(base / rel)
        if text is not None:
            parts += [f"--- {rel} ---", text.rstrip("\n")]
    parts += ["", "Tests your answer must pass and must not change:"]
    for rel in spec["tests_given"]:
        text = read_text(task.folder / "real" / rel)
        if text is not None:
            parts += [f"--- {rel} ---", text.rstrip("\n")]
    parts += ["", EDIT_FORMAT]
    if state is not None:
        parts += ["", "Files as they now stand, after your last attempt:"]
        for rel, text in state["files"]:
            parts += [f"--- {rel} ---", text.rstrip("\n")]
        parts += ["", "Failing checks and the end of their output:"]
        for command, output in state["failures"]:
            parts += [f"$ {command}", tail(output).rstrip("\n")]
    return "\n".join(parts) + "\n"


class Attempt:
    """One try at a build task."""

    def __init__(self, number, results, failure_reason=None, test_edits=None, prompt=None):
        self.number = number
        self.results = results
        self.failure_reason = failure_reason
        self.test_edits = test_edits or []
        self.prompt = prompt

    @property
    def outcome(self):
        """One fixed word for how this attempt ended: request_failed, unusable_answer,
        edit_not_applied, checks_failed or passed. Never a path, a command or model
        text, so it can go into a leg file or a log."""
        if self.failure_reason is None:
            return OUTCOME_PASSED if self.ok else OUTCOME_CHECKS_FAILED
        return _build_outcome_word(self.failure_reason)

    @property
    def ok(self):
        return self.failure_reason is None and all(r.ok for r in self.results)

    @property
    def output_tail(self):
        return "\n".join(tail(r.output) for r in self.results if not r.ok)


@dataclass
class BuildOutcome:
    """What one build task replay produced."""

    score: int
    attempts: int
    seconds: float
    output_tokens: int
    token_fallbacks: int = 0
    test_edits: list = field(default_factory=list)
    attempt_records: list = field(default_factory=list)
    prompts: list = field(default_factory=list)
    answers: list = field(default_factory=list)
    workdir: Path | None = None

    @property
    def failed_checks(self):
        found = []
        for record in self.attempt_records:
            for result in record["results"]:
                if not result["ok"]:
                    found.append(result)
        return found


def prepare_workspace(task, root, attempt_number, previous=None):
    """A fresh copy of base/, or the state after the last attempt, ready to edit."""
    workdir = Path(root) / f"attempt-{attempt_number}"
    if previous is None:
        copy_project(task.folder / "base", workdir)
    else:
        copy_project(previous, workdir)
    return workdir


def apply_task_files(task, workdir, edits):
    """Apply edits, put given tests back, remove deleted_files. Returns ApplyResult."""
    from bench.edits import ApplyResult

    result = apply_edits(workdir, edits, given_tests=task.spec["tests_given"])
    if not result.ok:
        return result
    for rel in task.spec["tests_given"]:
        source = task.folder / "real" / rel
        text = read_text(source)
        if text is None:
            continue
        target = workdir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8", errors="surrogateescape") as handle:
            handle.write(text)
    for rel in task.spec["deleted_files"]:
        target = workdir / rel
        if target.is_file():
            target.unlink()
        elif target.is_dir():
            shutil.rmtree(target)
    return result


def replay_build_task(
    task, ask, runner, root, timeout=TIMEOUT_SECONDS, max_parallel=DEFAULT_CHECK_PARALLEL
):
    """Replay one build task with at most MAX_ATTEMPTS attempts.

    `ask(prompt, attempt_number)` returns the model's answer text, and may raise
    RequestError to fail that attempt. `runner` is a local or docker check runner.
    """
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    started = time.monotonic()
    outcome = BuildOutcome(score=0, attempts=0, seconds=0.0, output_tokens=0)
    previous_state = None
    prompt = build_prompt(task)
    for number in range(1, MAX_ATTEMPTS + 1):
        outcome.prompts.append(prompt)
        failure_reason = None
        results = []
        test_edits = []
        asked_at = time.monotonic()
        try:
            answer = ask(prompt, number)
        except Exception as exc:  # a failed request fails this attempt
            answer = None
            failure_reason = f"the request failed: {exc.__class__.__name__}"
        request_seconds = time.monotonic() - asked_at
        answer, usage = _split_answer(answer)
        outcome.answers.append(answer)
        tokens = _reported_tokens(usage)
        if tokens is None:
            tokens = _count_tokens(answer)
            outcome.token_fallbacks += 1
        outcome.output_tokens += tokens
        workdir = prepare_workspace(task, root, number, previous_state)
        outcome.workdir = workdir
        if failure_reason is None:
            try:
                edits = parse_edits(answer)
            except EditFormatError as exc:
                edits = None
                failure_reason = f"the answer is not usable: {exc}"
            if edits is not None:
                applied = apply_task_files(task, workdir, edits)
                test_edits = applied.test_edit_paths
                if not applied.ok:
                    failure_reason = f"the edit to {applied.failure.path} was not applied: {applied.failure.reason}"
        if failure_reason is None:
            results = run_checks(workdir, task.spec["checks"], runner, timeout, max_parallel)
        outcome.attempts = number
        outcome.test_edits = sorted(set(outcome.test_edits) | set(test_edits))
        outcome.attempt_records.append(
            {
                "attempt": number,
                "failure": failure_reason,
                "outcome": Attempt(number, results, failure_reason, test_edits).outcome,
                "request_seconds": round(request_seconds, 3),
                "test_edits": list(test_edits),
                "results": [
                    {
                        "command": r.command,
                        "ok": r.ok,
                        "seconds": r.seconds,
                        "timed_out": r.timed_out,
                        "output": tail(r.output),
                    }
                    for r in results
                ],
            }
        )
        passed = failure_reason is None and all(r.ok for r in results)
        if passed:
            outcome.score = 1
            break
        if number >= MAX_ATTEMPTS:
            break
        failures = [(r.command, r.output) for r in results if not r.ok]
        state = {"files": _current_files(task, workdir), "failures": failures}
        if failure_reason is not None:
            state["failures"].append(("edits", failure_reason))
        prompt = build_prompt(task, state=state)
        previous_state = workdir
    outcome.seconds = time.monotonic() - started
    return outcome


def _current_files(task, workdir):
    """The files of the code the model may change, as they now stand."""
    wanted = list(task.spec["code_files"]) + list(task.spec["deleted_files"])
    seen = []
    for rel in wanted:
        if rel in seen:
            continue
        seen.append(rel)
        text = read_text(workdir / rel)
        if text is not None:
            yield rel, text


def _split_answer(answer):
    """Split what ask returned into (answer text, usage) .

    ask may return just the answer text, or a pair (text, usage) where usage is
    the server's usage object, so the real reported token count is recorded.
    """
    if answer is None:
        return "", None
    if isinstance(answer, tuple) and len(answer) == 2:
        text, usage = answer
        return (text or ""), usage
    return answer, None


def _reported_tokens(usage):
    """The server's reported completion tokens, or None when it reported none."""
    if isinstance(usage, tuple) and len(usage) == 2:
        usage = usage[1]
    if not isinstance(usage, dict):
        return None
    for key in ("completion_tokens", "output_tokens"):
        value = usage.get(key)
        if isinstance(value, int) and value >= 0:
            return value
    return None


def _count_tokens(text):
    """A stand-in count used only when the server reported no usage: the number
    of whitespace-separated pieces. The outcome records how often this was used."""
    return len(text.split())
