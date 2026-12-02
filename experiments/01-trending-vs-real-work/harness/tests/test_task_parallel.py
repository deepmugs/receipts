"""TASK_PARALLEL: how many of a leg's tasks run at once, and the one shared limit.

On the host a leg of 20 tasks takes hours while the model server could answer eight
requests at once, so a leg reads TASK_PARALLEL (a whole number from 1 to 8, 1 when
unset) and keeps that many tasks going, starting them in the set's order. However
many tasks run at once, at most CHECK_PARALLEL checks run at the same time anywhere
in the leg, because every task's checks share one limit. The leg file records
`task_parallel`, lists tasks in the set's order whatever order they finished in, and
is written under one lock. A leg file whose number differs, or that has none, is
refused the way a different check_parallel is refused, and a bad TASK_PARALLEL stops
the leg before any request.

The fake model waits inside each request, so a leg that ran its tasks one after
another could never reach the concurrency these tests assert.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.cli import main  # noqa: E402
from bench.leg import (  # noqa: E402
    LABEL_ENV,
    LEGS_DIR_ENV,
    NO_NEW_AFTER_ENV,
    TASKS_DIR_ENV,
    LegError,
    LegSettings,
    leg_from_env,
    parse_clock_time,
    run_leg,
)
from bench.replay_model import TASK_HEAD_RE  # noqa: E402
from bench.runners import (  # noqa: E402
    CHECK_PARALLEL_ENV,
    TASK_PARALLEL_ENV,
    CheckResult,
    DockerRunner,
    TaskParallelError,
    parse_task_parallel,
)
from bench.taskset import set_sha256, task_sha256  # noqa: E402
from tests.fake_server import FakeModelServer  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "tasks"
GOOD_CODE = (
    '"""Fixed helper.\"\"\"\n\n\ndef total(values):\n'
    '    """Return the sum of values."""\n    result = 0\n'
    "    for value in values:\n        result += value\n    return result\n"
)
GOOD_ANSWER = json.dumps({"edits": [{"path": "src/widget.py", "content": GOOD_CODE}]})


class WaitingModel:
    """A model that waits inside every request and counts the requests it serves.

    `waits` names how long one request of one task takes, so a test can make tasks
    finish in an order that is not the set's order. `on_return` runs after a request
    came back, which is how a test moves a fake clock at a chosen point.
    """

    def __init__(self, answer=GOOD_ANSWER, hold=0.3, waits=None, on_return=None):
        self.answer = answer
        self.hold = hold
        self.waits = waits or {}
        self.on_return = on_return
        self.lock = threading.Lock()
        self.running = 0
        self.peak = 0
        self.request_count = 0
        self.started = []
        self.finished = []
        self.reasoning_effort_rejected = False

    def ask(self, prompt, attempt_number=1):
        match = TASK_HEAD_RE.match(prompt or "")
        tid = match.group(1) if match else "?"
        with self.lock:
            self.running += 1
            self.request_count += 1
            self.peak = max(self.peak, self.running)
            self.started.append(tid)
        time.sleep(self.waits.get(tid, self.hold))
        with self.lock:
            self.running -= 1
            self.finished.append(tid)
        if self.on_return is not None:
            self.on_return(tid)
        return self.answer, {"completion_tokens": 20}

    def served_model(self):
        return "waiting-model-1"


class CountingRunner:
    """A check runner that says how many of its checks it saw running together."""

    name = "counting"

    def __init__(self, hold=0.2):
        self.hold = hold
        self.lock = threading.Lock()
        self.running = 0
        self.peak = 0
        self.calls = 0
        self.commands = []

    def check(self, project, command, timeout=300):
        with self.lock:
            self.running += 1
            self.calls += 1
            self.peak = max(self.peak, self.running)
            self.commands.append(command)
        started = time.monotonic()
        time.sleep(self.hold)
        with self.lock:
            self.running -= 1
        return CheckResult(command, True, "", time.monotonic() - started)


def build_set(tmp_path, names, checks):
    """A task set of build tasks copied from the fixture task, rehashed.

    Every task is a copy of `tests/fixtures/tasks/t01` with the given check commands,
    so a task's checks are only as expensive as the test needs and none of them are
    ever run here: the counting runner answers for them.
    """
    root = tmp_path / "set"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    entries = []
    for name in names:
        folder = root / name
        shutil.copytree(FIXTURES / "t01", folder)
        spec_path = folder / "task.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        spec["checks"] = list(checks)
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        entries.append({"id": name, "kind": "build", "sha256": task_sha256(folder)})
    manifest = {
        "rule": "the same rule the freezing tool used",
        "set_sha256": set_sha256([(entry["id"], entry["sha256"]) for entry in entries]),
        "tasks": entries,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def settings_for(set_dir, legs_dir, **extra):
    return LegSettings(
        tasks_dir=str(set_dir),
        label="waiting-model",
        legs_dir=str(legs_dir),
        note="vllm 0.6.3",
        **extra,
    )


def run(set_dir, legs_dir, model=None, runner=None, clock=None, **extra):
    """One leg over the built set, with its output kept."""
    out = io.StringIO()
    document = run_leg(
        settings_for(set_dir, legs_dir, **extra),
        model if model is not None else WaitingModel(),
        runner if runner is not None else CountingRunner(),
        clock=clock or (lambda: __import__("datetime").datetime(2025, 12, 1, 9, 0, 0)),
        out=out,
        timeout=60,
    )
    return document, out.getvalue()


def read_leg(legs_dir, label="waiting-model"):
    return json.loads((Path(legs_dir) / f"{label}.json").read_text(encoding="utf-8"))


# -- several tasks at once ------------------------------------------------


def test_three_tasks_run_at_once_and_the_leg_records_three(tmp_path):
    """The reason the setting exists: the server can answer several requests at once."""
    set_dir = build_set(tmp_path, ["t01", "t02", "t03", "t04"], ["echo one", "echo two"])
    model = WaitingModel()
    runner = CountingRunner()
    document, out = run(set_dir, tmp_path / "legs", model, runner, task_parallel=3)
    assert document["finished"] is True
    assert 2 <= model.peak <= 3, "at least two together, never more than three"
    assert model.request_count == 4
    assert runner.calls == 8
    assert document["task_parallel"] == 3
    assert read_leg(tmp_path / "legs")["task_parallel"] == 3


def test_one_task_at_a_time_when_the_variable_is_not_set(tmp_path):
    """The way a leg has always run: one task after another, and it says so."""
    set_dir = build_set(tmp_path, ["t01", "t02", "t03"], ["echo one"])
    model = WaitingModel()
    document, _out = run(set_dir, tmp_path / "legs", model, CountingRunner())
    assert model.peak == 1, "never two tasks together"
    assert document["task_parallel"] == 1
    assert read_leg(tmp_path / "legs")["task_parallel"] == 1


def test_the_leg_starts_tasks_in_the_sets_order(tmp_path):
    """The leg names a task the moment it begins it, so the start lines are the
    order the tasks really began in, whatever order the workers picked them up."""
    set_dir = build_set(tmp_path, [f"t{n:02d}" for n in range(1, 5)], ["echo one"])
    model = WaitingModel(hold=0.25)
    _document, out = run(set_dir, tmp_path / "legs", model, CountingRunner(), task_parallel=4)
    started = [line.split()[0] for line in out.splitlines() if line.endswith(" start")]
    assert started == [f"t{n:02d}" for n in range(1, 5)]
    assert model.request_count == 4


def test_tasks_that_finish_out_of_order_are_still_listed_in_the_sets_order(tmp_path):
    """The file is the record: the set's order, whatever order the tasks ended in."""
    set_dir = build_set(tmp_path, ["t01", "t02", "t03"], ["echo one"])
    model = WaitingModel(waits={"t01": 0.45, "t02": 0.05, "t03": 0.25})
    document, _out = run(set_dir, tmp_path / "legs", model, CountingRunner(), task_parallel=3)
    assert model.finished == ["t02", "t03", "t01"], "they really ended in another order"
    assert [entry["id"] for entry in document["tasks"]] == ["t01", "t02", "t03"]
    assert [entry["id"] for entry in read_leg(tmp_path / "legs")["tasks"]] == [
        "t01",
        "t02",
        "t03",
    ]


def test_the_leg_file_is_written_after_every_task_and_never_by_two_at_once(tmp_path):
    """One writer at a time, and a write for every task that finished."""
    import bench.leg as leg_module

    set_dir = build_set(tmp_path, ["t01", "t02", "t03"], ["echo one"])
    real_write = leg_module._write_leg
    state = {"inside": 0, "peak": 0, "writes": 0}
    lock = threading.Lock()

    def watch(path, document):
        with lock:
            state["inside"] += 1
            state["peak"] = max(state["peak"], state["inside"])
            state["writes"] += 1
        try:
            return real_write(path, document)
        finally:
            with lock:
                state["inside"] -= 1

    leg_module._write_leg = watch
    try:
        document, _out = run(
            set_dir, tmp_path / "legs", WaitingModel(), CountingRunner(), task_parallel=3
        )
    finally:
        leg_module._write_leg = real_write
    assert state["peak"] == 1, "two tasks never write the leg file together"
    assert state["writes"] >= len(document["tasks"])


# -- each task works in a folder of its own ------------------------------


def marked_answer(tid):
    """An answer whose edit leaves the task's own mark in the file it writes.

    Each task of the set gets a different mark, so a check can tell whether the
    project folder it was handed really belongs to the task being replayed.
    """
    return json.dumps(
        {
            "edits": [
                {
                    "path": "src/widget.py",
                    "content": GOOD_CODE + f"\nMARK = {tid!r}\n",
                }
            ]
        }
    )


class MarkingModel:
    """A model that answers every task with its own mark, and waits as it goes."""

    def __init__(self, hold=0.1):
        self.hold = hold
        self.lock = threading.Lock()
        self.request_count = 0
        self.reasoning_effort_rejected = False

    def ask(self, prompt, attempt_number=1):
        match = TASK_HEAD_RE.match(prompt or "")
        tid = match.group(1) if match else "?"
        with self.lock:
            self.request_count += 1
        time.sleep(self.hold)
        return marked_answer(tid), {"completion_tokens": 20}

    def served_model(self):
        return "marking-model-1"


class WorkspaceReadingRunner:
    """A check runner that reads the task's own files out of the folder it is given.

    It passes only when the prepared project it was handed holds that task's own
    mark, so a task whose folder another task shared with it, overwrote or deleted
    under it loses its edit, fails its checks and scores 0.
    """

    name = "workspace-reading"

    def __init__(self):
        self.lock = threading.Lock()
        self.projects = []
        self.calls = 0
        self.missing = []

    def check(self, project, command, timeout=300):
        with self.lock:
            self.calls += 1
            self.projects.append(Path(project))
        started = time.monotonic()
        owner = Path(project).parent.name
        try:
            text = (Path(project) / "src" / "widget.py").read_text(encoding="utf-8")
        except OSError:
            with self.lock:
                self.missing.append(Path(project))
            text = ""
        ok = "return result" in text and f"MARK = {owner!r}" in text
        return CheckResult(command, ok, "", time.monotonic() - started)


def test_each_task_replays_in_a_folder_of_its_own_and_every_task_scores_1(tmp_path):
    """Several tasks going at once, each reading its own prepared project.

    The check runner reads the task's files from the workspace it was handed, so a
    task that shared a folder with another, or had it deleted underneath it, would
    lose its edit and score 0. Every folder belongs to one task of the set, and no
    folder of the set is seen twice.
    """
    set_dir = build_set(tmp_path, ["t01", "t02", "t03"], ["echo one", "echo two"])
    runner = WorkspaceReadingRunner()
    document, _out = run(
        set_dir, tmp_path / "legs", MarkingModel(hold=0.1), runner, task_parallel=3
    )
    assert document["finished"] is True
    assert runner.missing == []
    assert runner.calls == 6, "each task's two checks ran once, in its own folder"
    assert [(entry["score"], entry["attempts"]) for entry in document["tasks"]] == [
        (1, 1),
        (1, 1),
        (1, 1),
    ], "no task retried, so no task lost its own work"
    owners = sorted({path.parent.name for path in runner.projects})
    assert owners == ["t01", "t02", "t03"], "each folder carries the id of its task"
    assert len({str(path) for path in runner.projects}) == 3, "no two tasks share a folder"
    for path in runner.projects:
        assert path.name.startswith("attempt-")
        assert set_dir.name not in path.parts, "a task never works in the set's folder"


# -- one task raising stops the leg handing out any further task ----------


class FailingRunner:
    """A check runner that breaks inside one named task's checks and not the others'."""

    name = "failing"

    def __init__(self, broken_task, hold=0.02):
        self.broken_task = broken_task
        self.hold = hold
        self.lock = threading.Lock()
        self.calls = []

    def check(self, project, command, timeout=300):
        owner = Path(project).parent.name
        with self.lock:
            self.calls.append((owner, command))
        time.sleep(self.hold)
        if owner == self.broken_task:
            raise RuntimeError("the check runner broke")
        return CheckResult(command, True, "", 0.0)


def test_when_one_task_raises_no_later_task_starts_and_the_error_reaches_the_caller(
    tmp_path, capsys
):
    """The leg must not hand out tasks past a failure.

    t01 breaks in its checks while t02 is still waiting on its request. Nothing later
    in the set is ever started, t02 comes home and is recorded, and the caller gets
    the real error rather than a leg that quietly went on.
    """
    set_dir = build_set(tmp_path, ["t01", "t02", "t03", "t04"], ["echo one"])
    model = WaitingModel(waits={"t01": 0.05, "t02": 0.6})
    runner = FailingRunner("t01")
    out = io.StringIO()
    with pytest.raises(RuntimeError) as caught:
        run_leg(
            settings_for(set_dir, tmp_path / "legs", task_parallel=2),
            model,
            runner,
            clock=lambda: __import__("datetime").datetime(2025, 12, 1, 9, 0, 0),
            out=out,
            timeout=60,
        )
    assert "check runner broke" in str(caught.value)
    assert sorted(model.started) == ["t01", "t02"], "t03 and t04 were never started"
    assert model.request_count == 2
    assert sorted(owner for owner, _command in runner.calls) == ["t01", "t02"]
    logged = out.getvalue()
    # the start lines name the tasks that really began, in the set's order
    assert [line.split()[0] for line in logged.splitlines() if line.endswith(" start")] == [
        "t01",
        "t02",
    ]
    on_disk = read_leg(tmp_path / "legs")
    assert [entry["id"] for entry in on_disk["tasks"]] == ["t02"]
    assert on_disk["finished"] is False
    logged_error = capsys.readouterr().err
    assert "t01" in logged_error and "check runner broke" in logged_error
    # the leg log itself names only the task and the class, so it stays publishable
    assert "t01 build stopped the leg: RuntimeError" in logged


# -- what a leg file may carry as an outcome ------------------------------


def test_an_attempt_entry_whose_outcome_is_a_path_is_dropped(tmp_path):
    """A hand-edited leg file must not be able to publish a path as an outcome word.

    The words a leg may record are fixed, so anything else goes, the same way rank
    refuses to count a word it does not know.
    """
    from bench.leg import _clean_attempt_outcomes

    kept = _clean_attempt_outcomes(
        [
            {"outcome": "tests/test_widget.py", "request_seconds": 1.0},
            {"outcome": "the check printed FAILED tests/test_widget.py", "request_seconds": 2.0},
            {"outcome": "", "request_seconds": 3.0},
            {"outcome": "checks_failed", "request_seconds": 4.0, "path": "src/widget.py"},
            {"outcome": "number_not_in_source", "request_seconds": 5.0},
            {"outcome": 7},
            "not an object",
        ]
    )
    assert kept == [
        {"outcome": "checks_failed", "request_seconds": 4.0},
        {"outcome": "number_not_in_source", "request_seconds": 5.0},
    ]


# -- what the leg says about the check limit ------------------------------


def test_the_check_parallel_setting_is_documented_as_the_whole_legs_limit():
    """One limit for the whole leg, not per task: the comment on the setting has to
    say so, because checks that start a small server fail at random when too many
    of them run together, however many tasks are going.
    """
    lines = (ROOT / "bench" / "leg.py").read_text(encoding="utf-8").splitlines()
    place = [
        index
        for index, line in enumerate(lines)
        if line.strip().startswith("check_parallel: int")
    ]
    assert len(place) == 1, "the leg settings name the check limit exactly once"
    comment = lines[place[0] - 1]
    assert comment.strip().startswith("#"), "the line above the setting is its comment"
    assert "whole leg" in comment
    assert "one task's checks" not in comment


# -- a wrong TASK_PARALLEL stops the leg before any request ---------------


@pytest.mark.parametrize("value", ["0", "9", "two", "", "  ", "1.5", "-1", "04"])
def test_parse_task_parallel_names_the_variable_and_refuses(value):
    with pytest.raises(TaskParallelError) as caught:
        parse_task_parallel(value)
    assert TASK_PARALLEL_ENV in str(caught.value)


def test_parse_task_parallel_gives_one_when_nothing_is_set():
    assert parse_task_parallel(None) == 1
    for value in ("1", "4", "8"):
        assert parse_task_parallel(value) == int(value)


@pytest.mark.parametrize("value", ["0", "9", "two", ""])
def test_a_wrong_setting_stops_the_leg_before_any_request(tmp_path, value):
    """Nothing is asked and nothing is written: the setting is wrong, not the model."""
    set_dir = build_set(tmp_path, ["t01", "t02"], ["echo one"])
    legs_dir = tmp_path / "legs"
    model = WaitingModel()
    runner = CountingRunner()
    with FakeModelServer(model_id="served-1") as fake:
        environ = {
            TASKS_DIR_ENV: str(set_dir),
            LABEL_ENV: "waiting-model",
            LEGS_DIR_ENV: str(legs_dir),
            "MODEL_URL": fake.base_url,
            "MODEL_KEY": "k",
            "MODEL_NAME": "m",
            TASK_PARALLEL_ENV: value,
        }
        with pytest.raises(LegError) as caught:
            leg_from_env(environ, runner=runner, out=io.StringIO())
        assert TASK_PARALLEL_ENV in str(caught.value)
        assert fake.posts == [] and fake.gets == []
    assert model.request_count == 0
    assert runner.calls == 0
    assert not (legs_dir / "waiting-model.json").exists()


@pytest.mark.parametrize("value", ["0", "9", "two", ""])
def test_fixture_mode_follows_the_same_rule(tmp_path, value):
    """The owner's own command on the recorded fixtures: same refusal, no result."""
    repo = tmp_path / "repo"
    repo.mkdir()
    shutil.copytree(ROOT / "bench", repo / "bench")
    shutil.copytree(ROOT / "scripts", repo / "scripts")
    shutil.copytree(ROOT / "tests" / "fixtures", repo / "tests" / "fixtures")
    result = repo / ".tp-refuse.json"
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LANG": "C.UTF-8",
        "MEASURE_FIXTURES": "1",
        "RESULT_OUT": str(result),
        TASK_PARALLEL_ENV: value,
    }
    proc = subprocess.run(
        ["sh", "scripts/measure.sh"],
        cwd=str(repo),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.returncode != 0
    assert TASK_PARALLEL_ENV in proc.stdout + proc.stderr
    assert not result.exists()


def test_the_command_line_refuses_a_wrong_setting_and_exits_non_zero(tmp_path, capsys):
    set_dir = build_set(tmp_path, ["t01"], ["echo one"])
    environ = {
        TASKS_DIR_ENV: str(set_dir),
        LABEL_ENV: "waiting-model",
        LEGS_DIR_ENV: str(tmp_path / "legs"),
        "MODEL_URL": "http://localhost:9/v1",
        "MODEL_KEY": "k",
        "MODEL_NAME": "m",
        "MEASURE_FIXTURES": "1",
        "MEASURE_RUNNER": "local",
        "MEASURE_MODEL": "recorded",
        TASK_PARALLEL_ENV: "9",
    }
    assert main(["leg"], environ=environ) == 1
    assert TASK_PARALLEL_ENV in capsys.readouterr().err
    assert not (tmp_path / "legs" / "waiting-model.json").exists()


# -- resuming a leg whose file names another number of tasks ---------------


def set_hash(set_dir):
    """The set hash the built set's manifest records."""
    return json.loads((Path(set_dir) / "manifest.json").read_text(encoding="utf-8"))[
        "set_sha256"
    ]


def _partial_leg_file(legs_dir, sha, task_parallel=1, **extra):
    """A leg file with t01 finished and t02 not, as an interrupted run left it.

    `task_parallel` of None leaves the key out, which is what a leg file written
    before the number was recorded looks like.
    """
    legs_dir = Path(legs_dir)
    legs_dir.mkdir(parents=True, exist_ok=True)
    document = {
        "set_sha256": sha,
        "label": "waiting-model",
        "note": "vllm 0.6.3",
        "check_parallel": 2,
        "served_model": "waiting-model-1",
        "request_settings": {},
        "started_at": "2025-11-30T22:00:00",
        "finished_at": None,
        "finished": False,
        "tasks": [
            {
                "id": "t01",
                "kind": "build",
                "score": 1,
                "attempts": 1,
                "seconds": 1.5,
                "output_tokens": 20,
            }
        ],
    }
    if task_parallel is not None:
        document["task_parallel"] = task_parallel
    document.update(extra)
    path = legs_dir / "waiting-model.json"
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return path


@pytest.mark.parametrize("stored", [1, 2, 8, None])
def test_a_leg_file_at_another_number_of_tasks_is_refused(tmp_path, stored):
    """Different, or not recorded at all: the run stops, says what to do, and writes
    nothing. The same rule the leg file's check_parallel already follows.
    """
    set_dir = build_set(tmp_path, ["t01", "t02"], ["echo one"])
    legs_dir = tmp_path / "legs"
    path = _partial_leg_file(legs_dir, set_hash(set_dir), task_parallel=stored)
    before = path.read_bytes()
    wanted = 4
    model = WaitingModel()
    runner = CountingRunner()
    with pytest.raises(LegError) as caught:
        run_leg(
            settings_for(set_dir, legs_dir, task_parallel=wanted),
            model,
            runner,
            out=io.StringIO(),
            timeout=30,
        )
    message = str(caught.value)
    assert "different label" in message
    assert str(wanted) in message
    if stored is not None:
        assert str(stored) in message
    else:
        assert "does not say how many tasks" in message
    assert model.request_count == 0, "no request may be made against a mismatch"
    assert runner.calls == 0
    assert path.read_bytes() == before, "the leg file is left as it was"


@pytest.mark.parametrize("stored", [1, 3, 8])
def test_a_leg_file_at_the_same_number_of_tasks_still_resumes(tmp_path, stored):
    """Guard for the rule above: a matching number resumes as it always did."""
    set_dir = build_set(tmp_path, ["t01", "t02"], ["echo one"])
    legs_dir = tmp_path / "legs"
    _partial_leg_file(legs_dir, set_hash(set_dir), task_parallel=stored)
    document, out = run(set_dir, legs_dir, WaitingModel(), CountingRunner(), task_parallel=stored)
    assert document["finished"] is True
    assert document["task_parallel"] == stored
    assert [entry["id"] for entry in document["tasks"]] == ["t01", "t02"]
    assert "kept from an earlier run" in out


# -- NO_NEW_AFTER with several tasks going --------------------------------


def test_no_new_after_stops_new_tasks_and_the_tasks_already_running_finish(tmp_path):
    """The clock passes the limit while two tasks are already going: no further task
    starts, and the two going come home and are recorded.

    t01 is quick and flips the clock on its way back; t02 is still waiting, so the
    third task can only be begun after the limit has passed, and it must not run.
    """
    import datetime

    set_dir = build_set(tmp_path, ["t01", "t02", "t03", "t04"], ["echo one"])
    moment = {"hour": 8}

    def clock():
        return datetime.datetime(2025, 12, 1, moment["hour"], 0, 0)

    def on_return(tid):
        if tid == "t01":
            moment["hour"] = 9

    model = WaitingModel(waits={"t01": 0.05, "t02": 0.6}, on_return=on_return)
    document, out = run(
        set_dir,
        tmp_path / "legs",
        model,
        CountingRunner(hold=0.02),
        clock=clock,
        task_parallel=2,
        no_new_after=parse_clock_time("09:00"),
    )
    assert NO_NEW_AFTER_ENV in out
    assert document["finished"] is False
    assert moment["hour"] == 9
    assert model.request_count == 2, "only the two tasks begun before the limit ran"
    assert [entry["id"] for entry in document["tasks"]] == ["t01", "t02"]
    assert read_leg(tmp_path / "legs")["finished"] is False


# -- one shared check limit across the whole leg --------------------------


def test_checks_never_exceed_check_parallel_across_the_whole_leg(tmp_path):
    """Three tasks going at once, two checks allowed: the cap is the leg's, not the
    task's, because checks that start a small server of their own fail at random when
    too many run together."""
    set_dir = build_set(
        tmp_path, ["t01", "t02", "t03"], [f"echo c{n}" for n in range(1, 7)]
    )
    runner = CountingRunner(hold=0.15)
    document, _out = run(
        set_dir,
        tmp_path / "legs",
        WaitingModel(hold=0.05),
        runner,
        task_parallel=3,
        check_parallel=2,
    )
    assert document["task_parallel"] == 3 and document["check_parallel"] == 2
    assert runner.peak == 2, "two checks at a time across the leg, never three"
    assert runner.calls == 18


# -- container names stay unique when tasks run at once -------------------

FAKE_DOCKER = '''#!/usr/bin/env python3
import json
import os
import subprocess
import sys
import time

argv = sys.argv[1:]
name = None
folder = None
for index, item in enumerate(argv):
    if item == "--name" and index + 1 < len(argv):
        name = argv[index + 1]
    if item == "-v" and index + 1 < len(argv) and ":" in argv[index + 1]:
        folder = argv[index + 1].rsplit(":", 1)[0]
cmd = None
for index in range(len(argv) - 2):
    if argv[index] == "sh" and argv[index + 1] == "-c":
        cmd = argv[index + 2]
start = time.time()
time.sleep(0.2)
if not folder or cmd is None:
    sys.stderr.write("fake docker: no mount or no command\\n")
    raise SystemExit(9)
code = subprocess.call(["sh", "-c", cmd], cwd=folder)
with open(os.environ["FAKE_DOCKER_LOG"], "a", encoding="utf-8") as handle:
    handle.write(json.dumps({"name": name, "start": start, "end": time.time()}) + "\\n")
raise SystemExit(code)
'''


@pytest.fixture
def exec_root():
    """A temporary folder inside the project, where a script may be made executable.

    The pytest temporary folder can sit on a filesystem that will not run a script,
    and the fake docker has to be run, so this one is made under the project root and
    removed again when the test ends.
    """
    folder = Path(tempfile.mkdtemp(prefix="tp-scratch-", dir=str(ROOT)))
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def fake_docker(exec_root):
    bin_dir = exec_root / "bin"
    bin_dir.mkdir()
    script = bin_dir / "docker"
    script.write_text(FAKE_DOCKER, encoding="utf-8")
    os.chmod(script, 0o755)
    log = exec_root / "docker.log"
    log.touch()
    saved_path = os.environ["PATH"]
    saved_log = os.environ.get("FAKE_DOCKER_LOG")
    os.environ["PATH"] = str(bin_dir) + os.pathsep + saved_path
    os.environ["FAKE_DOCKER_LOG"] = str(log)
    try:
        yield log
    finally:
        os.environ["PATH"] = saved_path
        if saved_log is None:
            os.environ.pop("FAKE_DOCKER_LOG", None)
        else:
            os.environ["FAKE_DOCKER_LOG"] = saved_log


def test_container_names_stay_unique_and_checks_stay_under_the_limit(fake_docker, exec_root):
    set_dir = build_set(exec_root, ["t01", "t02", "t03"], ["true", "true"])
    scratch = exec_root / "docker-scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    runner = DockerRunner(scratch_dir=str(scratch))
    document, _out = run(
        set_dir,
        exec_root / "legs",
        WaitingModel(hold=0.05),
        runner,
        task_parallel=3,
        check_parallel=2,
    )
    assert document["finished"] is True
    calls = [
        json.loads(line)
        for line in fake_docker.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(calls) == 6
    names = [call["name"] for call in calls]
    assert len(set(names)) == 6, "every check of every task got its own container name"
    events = []
    for call in calls:
        events.append((call["start"], 1))
        events.append((call["end"], -1))
    events.sort()
    running = peak = 0
    for _moment, delta in events:
        running += delta
        peak = max(peak, running)
    assert peak <= 2, "the leg's one check limit holds across its tasks"
