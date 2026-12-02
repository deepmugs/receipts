"""One leg: replay the whole frozen task set against one model and record it.

A leg is one model, named by MODEL_LABEL (lowercase letters, digits, dots and
dashes). It checks every recorded hash before it writes anything, then writes
`<legs dir>/<label>.json` after every task, so a leg can be stopped and resumed:
finished tasks are skipped and their records kept. With NO_NEW_AFTER=HH:MM in the
past it starts no new task and the leg stays unfinished; tasks already running
finish.

How many of the leg's tasks run at once comes from TASK_PARALLEL (a whole number
from 1 to 8, 1 when it is not set): with N the leg keeps N tasks going, starting
them in the set's order. Whatever order they finish in, the leg file lists them in
the set's order and is written under one lock, so no two tasks write it together.
However many tasks run at once, at most CHECK_PARALLEL checks run at the same time
in the whole leg, because every task's checks go through the runner under one shared
limit. Each task is worked on in a folder of its own under the leg's work root, so
one task never reads or deletes another's files.

The log prints the tasks kept from an earlier run first, then the tasks it starts
this time, because the kept ones are known before any worker is handed a task.
A task that raises stops the leg handing out any further task: the tasks already
running finish and are recorded, the reason goes to stderr by its class name, and
the first error is handed to the caller.

The leg file holds the set hash, the label, the note, the model name the server
reported, the request settings, the start and end times, the seconds the leg really
ran added up over every run of it (`active_seconds`, which leaves out the time
between runs), a finished marker, and per task only the id, the kind, the score, the
attempts, the seconds, the output tokens and one entry per attempt giving its fixed
outcome word, its request seconds and, for a build attempt, whether it edited a given
test. Every line the leg prints names a task by id and kind only and an attempt by
its outcome word, so a leg file and a leg log can be published without quoting the
task set: no file name, check command, check output or model text goes into either.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, time
from time import monotonic as monotonic_clock
from pathlib import Path

from bench.api import (
    MODEL_KEY_ENV,
    MODEL_NAME_ENV,
    MODEL_NOTE_ENV,
    MODEL_URL_ENV,
    REASONING_EFFORT,
    REQUEST_TIMEOUT_SECONDS,
    ApiSettings,
    ModelConfigError,
    ModelApi,
)
from bench.build import BUILD_OUTCOMES
from bench.facts import FACT_OUTCOMES
from bench.replay_model import replay_task
from bench.runners import (
    CHECK_PARALLEL_ENV,
    DEFAULT_CHECK_PARALLEL,
    DEFAULT_TASK_PARALLEL,
    TASK_PARALLEL_ENV,
    CheckParallelError,
    LimitedRunner,
    TIMEOUT_SECONDS,
    TaskParallelError,
    parse_check_parallel,
    parse_task_parallel,
)
from bench.taskset import TaskSetError, load_task_set

LABEL_ENV = "MODEL_LABEL"
LEGS_DIR_ENV = "LEGS_DIR"
FIXTURES_ENV = "MEASURE_FIXTURES"
MODEL_RECORD_ENV = "MEASURE_MODEL"
TASKS_DIR_ENV = "TASKS_DIR"
NO_NEW_AFTER_ENV = "NO_NEW_AFTER"
LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?$")
TIME_RE = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")


class LegError(Exception):
    """The leg cannot run or cannot be written. Fixed words plus a task id."""


# The only outcome words a leg file may carry, so the cleaning below cannot be
# tricked into publishing a path, a command or model text as an outcome.
_KNOWN_OUTCOMES = frozenset(BUILD_OUTCOMES) | frozenset(FACT_OUTCOMES)


@dataclass
class LegSettings:
    """What a leg needs from the environment, with no secret in it."""

    tasks_dir: str
    label: str
    legs_dir: str
    note: str = ""
    no_new_after: time | None = None
    # how many checks may run at once in the whole leg, shared by every task
    check_parallel: int = DEFAULT_CHECK_PARALLEL
    # how many of the leg's tasks may run at once
    task_parallel: int = DEFAULT_TASK_PARALLEL

    @classmethod
    def from_env(cls, environ=None):
        environ = os.environ if environ is None else environ
        # Checked first: a wrong number of checks or tasks at once stops the leg
        # before anything else is looked at, and before any request is made.
        try:
            check_parallel = parse_check_parallel(environ.get(CHECK_PARALLEL_ENV))
        except CheckParallelError as exc:
            raise LegError(str(exc)) from None
        try:
            task_parallel = parse_task_parallel(environ.get(TASK_PARALLEL_ENV))
        except TaskParallelError as exc:
            raise LegError(str(exc)) from None
        for name in (MODEL_URL_ENV, MODEL_KEY_ENV, MODEL_NAME_ENV):
            if not (environ.get(name) or "").strip():
                raise ModelConfigError(f"{name} is not set")
        # MODEL_EXTRA is checked here too, so a bad object stops the leg before it starts.
        ApiSettings.from_env(environ)
        tasks_dir = (environ.get(TASKS_DIR_ENV) or "").strip()
        if not tasks_dir:
            raise LegError(f"{TASKS_DIR_ENV} is not set")
        label = (environ.get(LABEL_ENV) or "").strip()
        if not LABEL_RE.match(label):
            raise LegError(
                f"{LABEL_ENV} must be made of lowercase letters, digits, dots and dashes"
            )
        legs_dir = (environ.get(LEGS_DIR_ENV) or "").strip() or "results/legs"
        note = (environ.get(MODEL_NOTE_ENV) or "").strip()
        return cls(
            tasks_dir=tasks_dir,
            label=label,
            legs_dir=legs_dir,
            note=note,
            no_new_after=parse_clock_time(environ.get(NO_NEW_AFTER_ENV), NO_NEW_AFTER_ENV),
            check_parallel=check_parallel,
            task_parallel=task_parallel,
        )


def parse_clock_time(raw, name=NO_NEW_AFTER_ENV):
    """HH:MM as a time, or None when not given. Bad text stops the leg."""
    if raw is None or not str(raw).strip():
        return None
    match = TIME_RE.match(str(raw).strip())
    if match is None:
        raise LegError(f"{name} must be HH:MM")
    return time(int(match.group(1)), int(match.group(2)))


def default_clock():
    return datetime.now()


def request_settings(api):
    """The request settings a leg records: never the key."""
    settings = getattr(api, "settings", None)
    if isinstance(settings, ApiSettings):
        summary = settings.summary()
    else:
        summary = {
            "reasoning_effort": REASONING_EFFORT,
            "temperature": None,
            "request_timeout_seconds": REQUEST_TIMEOUT_SECONDS,
            "model_extra": {},
        }
    if "model_extra" not in summary:
        summary["model_extra"] = {}
    return summary


def _clean_attempt_outcomes(value):
    """The attempt outcomes of one task record, with only the words and numbers kept.

    A leg file is the record that gets published, so a hand-edited one must not be
    able to put a path, a command or model text back into it: each entry keeps its
    fixed outcome word, its request seconds and its test-edit flag, and nothing else.
    """
    if not isinstance(value, list):
        return []
    kept = []
    for entry in value:
        if not isinstance(entry, dict):
            continue
        outcome = entry.get("outcome")
        # only this project's fixed words: an entry whose outcome holds a path, a
        # sentence or something that is not a word at all is dropped whole, so a
        # hand-edited file can never quote the task set back into a leg file
        if not isinstance(outcome, str) or outcome not in _KNOWN_OUTCOMES:
            continue
        row = {"outcome": outcome}
        seconds = entry.get("request_seconds")
        if isinstance(seconds, (int, float)) and not isinstance(seconds, bool):
            row["request_seconds"] = round(float(seconds), 3)
        if isinstance(entry.get("tests_edited"), bool):
            row["tests_edited"] = entry["tests_edited"]
        kept.append(row)
    return kept


def _read_previous(path, expected_set, expected_parallel, expected_task_parallel):
    """(task records, started_at, reasoning_effort_rejected, served_model) of a run.

    A leg file for a different set is refused: two legs of the same label must be
    about the same tasks for resume to mean anything. A leg file that ran a different
    number of checks at once, or a different number of tasks at once, or says nothing
    about either, is refused the same way: checks that start a server of their own
    behave differently when more of them run together, and tasks that run at once
    share one check limit, so two legs with different numbers are not the same
    measurement. The served model name the earlier run recorded is handed back so the
    caller can refuse a resume against a different server build.
    """
    if not path.is_file():
        return {}, None, False, None, 0.0
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except ValueError:
        raise LegError(f"the leg file for {path.stem} is not valid JSON") from None
    except OSError:
        raise LegError(f"the leg file for {path.stem} cannot be read") from None
    if not isinstance(data, dict):
        raise LegError(f"the leg file for {path.stem} is not an object")
    recorded = data.get("set_sha256")
    if recorded != expected_set:
        raise LegError("the leg file was made for a different task set")
    stored_task_parallel = data.get("task_parallel")
    if not isinstance(stored_task_parallel, int) or isinstance(stored_task_parallel, bool):
        raise LegError(
            f"the leg file for {path.stem} does not say how many tasks it ran at once,"
            f" and this leg runs {expected_task_parallel}: start a new leg under a"
            " different label"
        )
    if stored_task_parallel != expected_task_parallel:
        raise LegError(
            f"the leg file for {path.stem} ran {stored_task_parallel} tasks at a time"
            f" and this leg runs {expected_task_parallel}: start a new leg under a"
            " different label"
        )
    stored_parallel = data.get("check_parallel")
    if not isinstance(stored_parallel, int) or isinstance(stored_parallel, bool):
        raise LegError(
            f"the leg file for {path.stem} does not say how many checks it ran at"
            f" once, and this leg runs {expected_parallel}: start a new leg under a"
            " different label"
        )
    if stored_parallel != expected_parallel:
        raise LegError(
            f"the leg file for {path.stem} ran {stored_parallel} checks at a time and"
            f" this leg runs {expected_parallel}: start a new leg under a different"
            " label"
        )
    served = data.get("served_model")
    if not isinstance(served, str):
        served = None
    kept = {}
    tasks = data.get("tasks")
    if isinstance(tasks, list):
        for entry in tasks:
            if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                record = {
                    key: entry[key]
                    for key in (
                        "id",
                        "kind",
                        "score",
                        "attempts",
                        "seconds",
                        "output_tokens",
                    )
                    if key in entry
                }
                # the outcome words of an earlier run stay with the task, cleaned the
                # same way a fresh record is made, so a published leg never carries a
                # path, a command or model text back in. The key is always there, so
                # every task record of a leg has the same shape.
                record["attempt_outcomes"] = _clean_attempt_outcomes(
                    entry.get("attempt_outcomes")
                )
                kept[entry["id"]] = record
    active = data.get("active_seconds")
    if isinstance(active, bool) or not isinstance(active, (int, float)) or active < 0:
        active = 0.0
    return (
        kept,
        data.get("started_at"),
        bool(data.get("reasoning_effort_rejected")),
        served,
        float(active),
    )


def _write_leg(path, document):
    """Replace the leg file in one step, so a stopped leg never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=False)
        handle.write("\n")
    os.replace(temp, path)
    return path


def run_leg(
    settings,
    api,
    runner,
    clock=default_clock,
    out=None,
    timeout=TIMEOUT_SECONDS,
    max_parallel=None,
    task_parallel=None,
    timer=monotonic_clock,
):
    """Run one leg over the whole set and return its document.

    `api` is a ModelApi or the recorded fake model; `runner` is a check runner.
    How many of one task's checks run at once comes from `settings.check_parallel`
    unless `max_parallel` names a number, which only the tests do; that number is the
    leg's one shared cap on running checks, however many tasks are going at once.
    How many of the leg's tasks run at once comes from `settings.task_parallel`
    unless `task_parallel` names a number, and is 1 when neither does, which is how a
    leg has always run. Tasks are started in the set's order; the leg file lists them
    in that order whatever order they finish in, is written after every task, and is
    never written by two tasks at the same time.
    `active_seconds` is the wall-clock time the leg really ran: `timer` (the monotonic
    clock by default, a fake one in the tests) is read once at the start of this run
    and added to what the earlier runs of this leg file recorded, so the time between
    two runs never counts.
    Raises LegError or TaskSetError instead of writing anything when the set does not
    match its manifest or the environment is wrong.
    """
    if max_parallel is None:
        max_parallel = settings.check_parallel
    if task_parallel is None:
        task_parallel = settings.task_parallel
    out = sys.stdout if out is None else out
    if not LABEL_RE.match(settings.label):
        raise LegError(
            f"{LABEL_ENV} must be made of lowercase letters, digits, dots and dashes"
        )
    # Hashes first: nothing is written when the set does not match its manifest.
    try:
        task_set = load_task_set(settings.tasks_dir)
    except TaskSetError as exc:
        raise LegError(str(exc)) from None
    legs_dir = Path(settings.legs_dir)
    path = legs_dir / f"{settings.label}.json"
    (
        previous,
        started_at,
        earlier_rejection,
        stored_served,
        prior_active,
    ) = _read_previous(path, task_set.set_sha256, max_parallel, task_parallel)
    # the wall-clock clock for this run only: the time between two runs of a leg is
    # not time the leg ran, so every write adds this run's running seconds to the
    # total the earlier runs already put down
    run_started_at = timer()
    try:
        served = api.served_model()
    except Exception as exc:
        print(f"the served model name is not known: {exc.__class__.__name__}", file=sys.stderr)
        raise LegError("the server did not report its model name") from None
    # A resume must stay on one server build: a leg that quietly mixes two builds
    # cannot be compared with the others. Nothing is written when they differ.
    if stored_served and served and stored_served != served:
        raise LegError(
            f"the leg file for {settings.label} was made on the server build"
            f" {stored_served} and the server now reports {served}: start a new leg"
            f" under a different label"
        )
    now = clock()
    document = {
        "set_sha256": task_set.set_sha256,
        "label": settings.label,
        # how many of one task's checks ran at once, so a leg can never be ranked
        # or resumed against a leg that ran a different number
        "check_parallel": max_parallel,
        # how many of the leg's tasks ran at once, shared by the one check limit
        "task_parallel": task_parallel,
        "note": settings.note,
        "served_model": served,
        "request_settings": request_settings(api),
        # once a server rejected reasoning_effort for this leg it stays recorded,
        # even when a later run of the same leg makes no new request
        "reasoning_effort_rejected": bool(
            earlier_rejection or getattr(api, "reasoning_effort_rejected", False)
        ),
        "started_at": started_at or now.isoformat(timespec="seconds"),
        "finished_at": None,
        "finished": False,
        # seconds this leg actually ran, over every run of it: a resume adds its own
        # running time and the gap between the runs stays out
        "active_seconds": round(float(prior_active), 3),
        "tasks": [],
    }
    records = dict(previous)
    # One lock for the whole leg: the file is written after every task finishes and
    # never by two tasks at the same time, whatever order they finish in.
    write_lock = threading.Lock()
    # One limit for the whole leg: a check holds it while it runs, so however many
    # tasks are going at once, at most max_parallel checks run together in the leg.
    leg_runner = LimitedRunner(runner, threading.Semaphore(max_parallel))
    stopped_early = threading.Event()
    announce = threading.Lock()
    # A task that raises stops the leg handing out any further task: `halted` is set
    # the moment one does, so a worker that has not begun its task leaves it alone,
    # while the tasks already running come home and are recorded. The first error is
    # handed to the caller once every running task is back.
    halted = threading.Event()
    failures = []
    failures_lock = threading.Lock()

    def publish(finished_at=None):
        with write_lock:
            # this run's own running time, added to what the earlier runs put down
            document["active_seconds"] = round(prior_active + (timer() - run_started_at), 3)
            document["tasks"] = [
                records[task.id] for task in task_set.tasks if task.id in records
            ]
            document["finished"] = finished_at is not None
            document["finished_at"] = finished_at
            document["reasoning_effort_rejected"] = bool(
                earlier_rejection or getattr(api, "reasoning_effort_rejected", False)
            )
            _write_leg(path, document)

    publish()

    def run_one(task, begun):
        """One task of the leg, from a worker. Nothing here touches the leg file
        outside publish, which only one worker holds at a time. `begun` is set as
        soon as this task's name has been printed, so the caller only hands out the
        next task once this one has started, which is what keeps the starts in the
        set's order.

        A task that raises halts the leg: no task after it is started, the tasks
        already running still finish, and the error is handed to the caller by the
        loop that ran the tasks.
        """
        if halted.is_set():
            # a task before this one raised: it is left for the next run of the leg
            begun.set()
            return
        try:
            if settings.no_new_after is not None and clock().time() >= settings.no_new_after:
                with announce:
                    if not stopped_early.is_set():
                        print(f"{NO_NEW_AFTER_ENV} reached, no new task is started", file=out)
                        stopped_early.set()
                begun.set()
                return
            print(f"{task.id} {task.kind} start", file=out)
            # this task has started: the caller may now hand out the next one
            begun.set()
            record = replay_task(
                task,
                api,
                leg_runner,
                _work_root(legs_dir, settings.label),
                timeout=timeout,
                max_parallel=max_parallel,
            )
            records[task.id] = record
            print(
                f"{task.id} {task.kind} done: score={record['score']}"
                f" attempts={record['attempts']} seconds={record['seconds']}"
                f" output_tokens={record['output_tokens']}",
                file=out,
            )
            publish()
        except Exception as exc:
            # the leg log names the task and the class only, so it stays publishable;
            # the real message goes to stderr, where the owner can read it. The task's
            # own work stops, the leg hands out no further task, and the tasks already
            # running are left to come home.
            with failures_lock:
                failures.append(exc)
            print(
                f"{task.id} {task.kind} stopped the leg: {exc.__class__.__name__}",
                file=out,
            )
            print(f"task {task.id} raised: {exc.__class__.__name__}: {exc}", file=sys.stderr)
            stopped_early.set()
            halted.set()
        finally:
            # always handed back, even when the task raised or was skipped, so the
            # leg cannot hang waiting for a task that never began
            begun.set()

    pending = []
    for task in task_set.tasks:
        if task.id not in records:
            pending.append(task)
            continue
        kept = records[task.id]
        print(
            f"{task.id} {task.kind} kept from an earlier run: score={kept.get('score')}"
            f" attempts={kept.get('attempts')}",
            file=out,
        )
        publish()
    # Tasks are handed to the workers in the set's order, and the next one is only
    # handed out once the one before it has begun: with room for several they still
    # run together, but they start in the set's order, whatever order they finish in.
    # The leg file lists them in the set's order too, because publish walks the set
    # and not the finish order, and writes under one lock.
    if pending:
        if task_parallel <= 1:
            for task in pending:
                if halted.is_set():
                    break
                run_one(task, threading.Event())
        else:
            with ThreadPoolExecutor(max_workers=task_parallel) as pool:
                futures = []
                for task in pending:
                    if halted.is_set():
                        # a task already raised: this one and the rest of the set are
                        # left for the next run of the leg
                        break
                    begun = threading.Event()
                    futures.append(pool.submit(run_one, task, begun))
                    # wait for its start line before handing out the next, so the
                    # starts keep the set's order while the tasks run together
                    begun.wait()
                for future in futures:
                    # every task already handed out is waited for: the ones already
                    # running finish and record themselves
                    future.result()
    _cleanup(_work_root(legs_dir, settings.label))
    if failures:
        # the leg is not finished: what came home is written, then the first error
        # goes to the caller so the owner sees why the leg stopped
        publish()
        raise failures[0]
    complete = not stopped_early.is_set() and all(
        task.id in records for task in task_set.tasks
    )
    publish(clock().isoformat(timespec="seconds") if complete else None)
    if complete:
        print(f"leg {settings.label} finished", file=out)
    else:
        print(f"leg {settings.label} is not finished", file=out)
    return document


def _work_root(legs_dir, label):
    """Where a leg's attempt folders live: next to the leg file, cleaned per task."""
    return Path(legs_dir) / f".work-{label}"


def uses_fixture_mode(environ):
    """True when the environment asks for the recorded fixtures."""
    return (environ.get(FIXTURES_ENV) or "").strip() in ("1", "true", "yes")


def api_for_env(label, environ=None, urlopen=None):
    """The model a leg asks: the recorded fake model when asked for, else the server.

    A recorded leg never sends a request anywhere, so it needs no reachable server and
    MODEL_EXTRA is ignored. measure.sh sets MEASURE_MODEL=recorded in fixture mode.
    """
    environ = os.environ if environ is None else environ
    if uses_fixture_mode(environ) and (
        (environ.get(MODEL_RECORD_ENV) or "").strip().lower() in ("1", "true", "yes", "recorded")
    ):
        from bench.replay_model import fixture_api

        return fixture_api(label)
    return ModelApi(ApiSettings.from_env(environ), urlopen=urlopen)


def leg_from_env(environ=None, urlopen=None, runner=None, clock=default_clock, out=None):
    """Build a leg from the environment and run it. Fixture mode uses its own inputs."""
    environ = os.environ if environ is None else environ
    settings = LegSettings.from_env(environ)
    api = api_for_env(settings.label, environ, urlopen=urlopen)
    if runner is None:
        if uses_fixture_mode(environ):
            from bench.runners import LocalRunner

            scratch = Path(settings.legs_dir) / ".scratch"
            scratch.mkdir(parents=True, exist_ok=True)
            runner = LocalRunner(scratch_dir=str(scratch))
        else:
            from bench.runners import DockerRunner

            runner = DockerRunner()
    try:
        return run_leg(settings, api, runner, clock=clock, out=out)
    finally:
        _cleanup(getattr(runner, "scratch_dir", None))
        _cleanup(_work_root(Path(settings.legs_dir), settings.label))


def _cleanup(path):
    """Remove a leg's scratch folder when it holds a leg's own temporary copies."""
    if path is None:
        return
    path = Path(path)
    if not path.is_dir() or not path.name.startswith((".scratch", ".work-")):
        return
    shutil.rmtree(path, ignore_errors=True)
    try:
        path.rmdir()
    except OSError:
        pass
