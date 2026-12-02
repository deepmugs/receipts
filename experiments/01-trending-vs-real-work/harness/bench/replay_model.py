"""Ask one model about one task, and make the record the leg file keeps.

Build tasks are replayed by `bench.build.replay_build_task`; fact tasks get one
request holding the instruction and the material, scored by `bench.facts`. Both
return the same small record: the task's id and kind, its score, its attempts, the
seconds it took and its output tokens. Nothing else from the task is kept, so a
record can be written to a leg file, a log or stdout without quoting the set.

`RecordedModel` is the recorded fake model in tests/fixtures/model/: it answers per
label, like the real api, so fixture mode and the tests exercise the same path.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import time
from pathlib import Path

from bench.build import replay_build_task
from bench.api import RequestError
from bench.facts import (
    OUTCOME_REQUEST_FAILED as OUTCOME_FACT_REQUEST_FAILED,
    material_blocks,
    outcome_for_reason,
    score_task,
)

MODEL_FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "model"
TASK_HEAD_RE = re.compile(r"^Task (t[0-9]+)\b")
FACT_HEAD = "Task {tid} (fact task)."


def fact_prompt(task):
    """One request: the task's instruction and its source blocks.

    The head line names the task by id and kind only, never by title.
    """
    parts = [FACT_HEAD.format(tid=task.id), "", task.spec["instruction"], "", "Sources:", ""]
    # The loader already handed one list of blocks; material_blocks keeps the
    # prompt the same if a task ever reaches here with the single-string shape.
    for block in material_blocks(task.spec["material"]):
        parts += [block.rstrip("\n"), ""]
    parts += ["Answer with JSON only: {\"facts\": [{\"source\": \"S1\", \"fact\": \"text\", \"kind\": \"text\"}]}"]
    return "\n".join(parts) + "\n"


def _split_answer(answer):
    """Split what an ask returned into (text, usage), as bench.build does."""
    if answer is None:
        return "", None
    if isinstance(answer, tuple) and len(answer) == 2:
        text, usage = answer
        return (text or ""), usage
    return answer, None


def _reported_tokens(usage):
    """The server's reported completion tokens, or None when it reported none."""
    if not isinstance(usage, dict):
        return None
    for key in ("completion_tokens", "output_tokens"):
        value = usage.get(key)
        if isinstance(value, int) and value >= 0:
            return value
    return None


def _count_tokens(text):
    """A stand-in count used only when no usage came back: whitespace pieces."""
    return len(text.split())


def _tokens_for(answer):
    text, usage = _split_answer(answer)
    tokens = _reported_tokens(usage)
    if tokens is None:
        tokens = _count_tokens(text)
    return text, tokens


def _record(task, score, attempts, seconds, output_tokens, attempt_outcomes=None):
    """The record a leg file keeps for one task.

    Only ids, kinds, numbers and the fixed outcome words go in: no file name, check
    command, check output or model text, so a leg file can be published without
    quoting the task set.
    """
    record = {
        "id": task.id,
        "kind": task.kind,
        "score": int(score),
        "attempts": int(attempts),
        "seconds": round(float(seconds), 3),
        "output_tokens": int(output_tokens),
        "attempt_outcomes": list(attempt_outcomes or []),
    }
    return record


def replay_fact_task(task, ask):
    """One request for a fact task, scored by the nightly fact sheet's rule.

    A request that fails scores 0: the fact task gets no retry.
    """
    prompt = fact_prompt(task)
    # `seconds` is the whole task, request and scoring together, as it always was;
    # `request_seconds` below is the request alone, which is what the outcome counts.
    started = time.monotonic()
    answer = None
    reason = None
    try:
        answer = ask(prompt, 1)
    except Exception as exc:  # a failed request fails the task, and is logged plainly
        reason = f"the request failed: {exc.__class__.__name__}"
        print(f"task {task.id}: {reason}", file=sys.stderr)
    request_seconds = time.monotonic() - started
    text, tokens = _tokens_for(answer)
    if reason is None:
        scored = score_task(task, text)
        outcome = outcome_for_reason(scored["reason"])
    else:
        scored = {"score": 0, "reason": reason, "covered": 0, "numbered": 0}
        outcome = OUTCOME_FACT_REQUEST_FAILED
    seconds = time.monotonic() - started
    if scored["score"] != 1:
        print(f"task {task.id}: attempt 1 {outcome}", file=sys.stderr)
    return _record(
        task,
        scored["score"],
        1,
        seconds,
        tokens,
        [{"outcome": outcome, "request_seconds": round(request_seconds, 3)}],
    )


def replay_task(task, api, runner, work_root, timeout=None, max_parallel=None):
    """Replay one task of either kind against one model and return its record.

    `api` needs only `ask(prompt, attempt_number)`, like ModelApi.
    """
    if task.kind == "build":
        options = {}
        if timeout is not None:
            options["timeout"] = timeout
        if max_parallel is not None:
            options["max_parallel"] = max_parallel
        outcome = replay_build_task(
            task,
            lambda prompt, number: api.ask(prompt, number),
            runner,
            Path(work_root) / task.id,
            **options,
        )
        attempt_outcomes = []
        for entry in outcome.attempt_records:
            # one line per attempt, naming its fixed outcome word: nothing from the
            # task, the checks or the answer is printed here
            print(
                f"task {task.id}: attempt {entry['attempt']} {entry['outcome']}",
                file=sys.stderr,
            )
            attempt_outcomes.append(
                {
                    "outcome": entry["outcome"],
                    "request_seconds": round(float(entry["request_seconds"]), 3),
                    "tests_edited": bool(entry["test_edits"]),
                }
            )
        record = _record(
            task,
            outcome.score,
            outcome.attempts,
            outcome.seconds,
            outcome.output_tokens,
            attempt_outcomes,
        )
        shutil.rmtree(Path(work_root) / task.id, ignore_errors=True)
        return record
    return replay_fact_task(task, lambda prompt, number: api.ask(prompt, number))


class RecordedModel:
    """The recorded fake model of tests/fixtures/model/<label>.json.

    It answers like ModelApi does: `ask(prompt, attempt)` gives (text, usage) and
    `served_model()` gives the name the fake reports at /v1/models, so a leg of the
    recorded model exercises the same code as a leg against a real server.
    """

    def __init__(self, label, answers, served_model_name, source=None):
        self.label = label
        self.answers = answers
        self.served_model_name = served_model_name
        self.source = source
        self.reasoning_effort_rejected = False
        self.request_count = 0

    @classmethod
    def load(cls, label, folder=MODEL_FIXTURES):
        """Read one recorded model by label, or say why it cannot be used."""
        path = Path(folder) / f"{label}.json"
        if not path.is_file():
            raise RequestError(f"no recorded model for label {label}")
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except ValueError:
            raise RequestError(f"the recorded model for label {label} is not valid JSON") from None
        except OSError:
            raise RequestError(f"the recorded model for label {label} cannot be read") from None
        if not isinstance(data, dict):
            raise RequestError(f"the recorded model for label {label} is not an object")
        answers = data.get("answers")
        served = data.get("served_model")
        if not isinstance(answers, dict) or not answers:
            raise RequestError(f"the recorded model for label {label} has no answers")
        if not isinstance(served, str) or not served:
            raise RequestError(f"the recorded model for label {label} has no served model name")
        return cls(label, answers, served, source=path)

    def task_id_of(self, prompt):
        """The task a prompt is for, from its head line: the id only."""
        match = TASK_HEAD_RE.match(prompt or "")
        if match is None:
            raise RequestError("the recorded model cannot tell which task a prompt is for")
        return match.group(1)

    def ask(self, prompt, attempt_number=1):
        tid = self.task_id_of(prompt)
        entry = self.answers.get(tid)
        if not isinstance(entry, dict) or not entry:
            raise RequestError(f"the recorded model {self.label} has no answer for {tid}")
        wanted = str(attempt_number)
        if wanted not in entry:
            wanted = max(entry, key=lambda key: int(key) if key.isdigit() else 0)
        answer = entry[wanted]
        self.request_count += 1
        if isinstance(answer, dict):
            text = answer.get("text")
            if not isinstance(text, str):
                raise RequestError(f"the recorded answer for {tid} has no text")
            usage = answer.get("usage")
            return text, usage if isinstance(usage, dict) else None
        if isinstance(answer, str):
            return answer, None
        raise RequestError(f"the recorded answer for {tid} is not usable")

    def served_model(self):
        return self.served_model_name


def fixture_api(label, folder=MODEL_FIXTURES):
    """The recorded model for fixture mode and the tests."""
    return RecordedModel.load(label, folder)
