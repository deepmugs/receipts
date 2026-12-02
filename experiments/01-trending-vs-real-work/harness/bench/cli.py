"""Command line for the bench: one command per job the owner runs.

`leg` replays the whole task set against the model the environment names and writes
`<legs dir>/<label>.json`. `rank` reads the legs and writes the result. `check` loads
one task set with every hash checked and prints the counts and `OK <set_sha256>`; it
needs no model settings and writes nothing. All three refuse to guess: a wrong
environment, a task set that does not match its manifest or a model that will not
answer ends the run with a plain message and a non-zero exit.

Nothing private is printed: the key is never echoed, and tasks are named by id and
kind only.
"""

from __future__ import annotations

import os
import sys

from bench.api import ModelConfigError
from bench.leg import TASKS_DIR_ENV, LegError, leg_from_env
from bench.replay_model import RequestError
from bench.runners import LocalRunner

FIXTURES_ENV = "MEASURE_FIXTURES"


def _uses_fixture_mode(environ):
    return (environ.get(FIXTURES_ENV) or "").strip() in ("1", "true", "yes")


def _runner(environ):
    """The check runner the environment asks for. The direct runner needs fixture mode."""
    which = (environ.get("MEASURE_RUNNER") or "docker").strip().lower()
    if which == "local":
        if not _uses_fixture_mode(environ):
            raise LegError("the direct check runner runs only in fixture mode")
        from pathlib import Path

        from bench.leg import LEGS_DIR_ENV

        legs_dir = (environ.get(LEGS_DIR_ENV) or "").strip() or "results/legs"
        scratch = Path(legs_dir) / ".scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        return LocalRunner(scratch_dir=str(scratch))
    from bench.runners import DockerRunner

    return DockerRunner()


def main(argv=None, environ=None):
    """Run one command. Returns the exit code, so tests can call it directly."""
    argv = list(sys.argv[1:] if argv is None else argv)
    environ = os.environ if environ is None else environ
    if not argv or argv[0] not in ("leg", "rank", "check"):
        print("usage: python3 -m bench.cli <leg|rank|check>", file=sys.stderr)
        return 2
    command = argv[0]
    if command == "leg":
        return _leg(environ)
    if command == "check":
        return _check(environ, argv[1] if len(argv) > 1 else None)
    from bench.rank import RankError, rank_from_env

    try:
        return rank_from_env(environ)
    except RankError as exc:
        print(f"rank stopped: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # a crash says what it was, without a key or task text
        print(f"rank stopped: {exc.__class__.__name__}", file=sys.stderr)
        return 1


def _check(environ, path=None):
    """Load one task set with every hash checked and say what is in it.

    The folder comes from the command line, or from TASKS_DIR. Nothing here needs
    MODEL_* variables, nothing is written anywhere, and an error names a task by its
    id only, never by its own words.
    """
    from pathlib import Path

    from bench.taskset import KINDS, TaskSetError, load_task_set

    tasks_dir = (path or environ.get(TASKS_DIR_ENV) or "").strip()
    if not tasks_dir:
        print(f"check: {TASKS_DIR_ENV} is not set: it names the frozen task set", file=sys.stderr)
        return 1
    if not Path(tasks_dir).is_dir():
        print(f"check: {TASKS_DIR_ENV} is not a folder", file=sys.stderr)
        return 1
    try:
        loaded = load_task_set(tasks_dir)
    except TaskSetError as exc:
        print(f"check: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # a crash says what it was, never a task's own words
        print(f"check: {exc.__class__.__name__}", file=sys.stderr)
        return 1
    counts = loaded.counts_by_kind()
    for kind in KINDS:
        print(f"{kind} tasks: {counts[kind]}")
    print(f"OK {loaded.set_sha256}")
    return 0


def _leg(environ):
    try:
        runner = _runner(environ)
        leg_from_env(environ, runner=runner)
    except (LegError, ModelConfigError, RequestError) as exc:
        print(f"leg stopped: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # a crash says what it was, without a key or task text
        print(f"leg stopped: {exc.__class__.__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
