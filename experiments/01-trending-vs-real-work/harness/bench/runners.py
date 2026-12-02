"""Run a task's checks in a fresh copy of the prepared project folder.

Two runners, same signature:

- local: runs each check with `sh` in its own fresh temporary copy. Used by the
  sandbox, the tests and fixture mode only; the host refuses it.
- docker: runs each check as
  `docker run --rm --network none --user 1000:1000 bench-runner sh -c <check>`
  in its own fresh copy, so model-written code never runs on the host.

Every check gets a new copy because checks write scratch files. A copy keeps each
file's mode and so keeps helper scripts executable, and is prepared so that the
user the check runs as can read and write all of it: the runner either hands the
copy to that user outright, or opens read and write on it. That matters on the
host, where the host user is usually not the container's uid 1000.

All of one task's checks run at once, at most two in parallel by default, each with
its own time limit. A check that reaches the limit fails. The number comes from
CHECK_PARALLEL, read once by the leg and recorded in the leg file: several checks
that start a small server of their own fail at random when too many run together.
When the leg runs several tasks at once it hands `run_checks` a shared limiter, so
that number is the most checks running anywhere in the leg, not per task.
"""

from __future__ import annotations

import itertools
import os
import shutil
import stat
import sys
import signal
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

# How many of one task's checks run at once. A leg reads CHECK_PARALLEL and hands
# the number down; when it is not set this is what a leg uses.
CHECK_PARALLEL_ENV = "CHECK_PARALLEL"
DEFAULT_CHECK_PARALLEL = 2
MIN_CHECK_PARALLEL = 1
MAX_CHECK_PARALLEL = 6

# How many of a leg's tasks run at once. The leg reads TASK_PARALLEL and keeps that
# many tasks going, starting them in the set's order. One task at a time when it is
# not set, which is what a leg has always done.
TASK_PARALLEL_ENV = "TASK_PARALLEL"
DEFAULT_TASK_PARALLEL = 1
MIN_TASK_PARALLEL = 1
MAX_TASK_PARALLEL = 8
TIMEOUT_SECONDS = 300
DOCKER_IMAGE = "bench-runner"
DOCKER_UID = 1000
DOCKER_GID = 1000
OUTPUT_TAIL = 3000


class CheckParallelError(Exception):
    """CHECK_PARALLEL is set to something that is not a whole number from 1 to 6."""


class TaskParallelError(Exception):
    """TASK_PARALLEL is set to something that is not a whole number from 1 to 8."""


def parse_task_parallel(raw):
    """How many of a leg's tasks may run at once, from the raw environment text.

    Not set at all gives DEFAULT_TASK_PARALLEL, so a leg runs one task at a time as
    it always did. Anything else must be a plain whole number from MIN_TASK_PARALLEL
    to MAX_TASK_PARALLEL; an empty string, a word or a number out of that range
    raises TaskParallelError, whose message names TASK_PARALLEL.
    """
    if raw is None:
        return DEFAULT_TASK_PARALLEL
    text = str(raw).strip()
    if not text.isdigit() or not text.isascii():
        raise TaskParallelError(
            f"{TASK_PARALLEL_ENV} must be a whole number from {MIN_TASK_PARALLEL} to"
            f" {MAX_TASK_PARALLEL}, not {text or 'an empty value'}"
        )
    value = int(text)
    if text != str(value):
        raise TaskParallelError(
            f"{TASK_PARALLEL_ENV} must be a whole number from {MIN_TASK_PARALLEL} to"
            f" {MAX_TASK_PARALLEL}, not {text}"
        )
    if not MIN_TASK_PARALLEL <= value <= MAX_TASK_PARALLEL:
        raise TaskParallelError(
            f"{TASK_PARALLEL_ENV} must be a whole number from {MIN_TASK_PARALLEL} to"
            f" {MAX_TASK_PARALLEL}, not {value}"
        )
    return value


def parse_check_parallel(raw):
    """The number of checks a leg may run at once, from the raw environment text.

    Not set at all gives DEFAULT_CHECK_PARALLEL. Anything else must be a plain
    whole number from MIN_CHECK_PARALLEL to MAX_CHECK_PARALLEL; an empty string, a
    word or a number out of that range raises CheckParallelError, whose message
    names CHECK_PARALLEL so the owner can see what to fix.
    """
    if raw is None:
        return DEFAULT_CHECK_PARALLEL
    text = str(raw).strip()
    if not text.isdigit() or not text.isascii():
        raise CheckParallelError(
            f"{CHECK_PARALLEL_ENV} must be a whole number from {MIN_CHECK_PARALLEL} to"
            f" {MAX_CHECK_PARALLEL}, not {text or 'an empty value'}"
        )
    value = int(text)
    if text != str(value):
        # leading zeroes or a sign: not the plain number the setting asks for
        raise CheckParallelError(
            f"{CHECK_PARALLEL_ENV} must be a whole number from {MIN_CHECK_PARALLEL} to"
            f" {MAX_CHECK_PARALLEL}, not {text}"
        )
    if not MIN_CHECK_PARALLEL <= value <= MAX_CHECK_PARALLEL:
        raise CheckParallelError(
            f"{CHECK_PARALLEL_ENV} must be a whole number from {MIN_CHECK_PARALLEL} to"
            f" {MAX_CHECK_PARALLEL}, not {value}"
        )
    return value


@dataclass
class CheckResult:
    """One check: its command, whether it passed, what it printed and how long."""

    command: str
    ok: bool
    output: str
    seconds: float
    timed_out: bool = False


def copy_project(src, dst):
    """Copy a whole project folder, keeping modes and opening them for the owner.

    The copy keeps every file's mode, so helper scripts the checks start stay
    executable, and adds read and write for whoever owns it. A copy that another
    user has to work in, such as the docker checks', is prepared further with
    `prepare_for_user`.
    """
    src = Path(src)
    dst = Path(dst)
    if src.resolve() in dst.resolve().parents:
        raise ValueError("the copy would sit inside the folder being copied")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=False)
    for path in _entries(dst):
        os.chmod(path, stat.S_IMODE(path.stat().st_mode) | 0o600)
    return dst


def _entries(root):
    """The folder itself and everything under it, depth first, in a set order."""
    root = Path(root)
    entries = [root]
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(dirnames) + sorted(filenames):
            entries.append(Path(dirpath) / name)
    return entries


def _may_take_owner(uid, gid):
    """Whether this process may set a file's owner to `uid`:`gid`.

    Root may; anyone else may only set it to the owner they already have.
    """
    if os.geteuid() == 0:
        return True
    return os.geteuid() == uid and os.getegid() == gid


def prepare_for_user(path, uid, gid):
    """Make a folder readable and writable by `uid`:`gid`, keeping executable bits.

    Giving the folder to that user outright is the clean answer and is what happens
    when the runner may do it (running as root, or when the host user already has
    that uid). When it may not, which is the usual case on a host whose user is not
    uid 1000, every entry keeps its own owner and gains read and write for group
    and other, so the container's user can still read and write every file and
    folder. Executable bits are never touched either way.

    Returns "chown" or "modes", so a caller or a test can tell which way worked.
    """
    path = Path(path)
    entries = _entries(path)
    if uid is not None and gid is not None and _may_take_owner(uid, gid):
        # Either this process is root, or it already is that user, so every chown
        # below is allowed and the copy cannot end up half handed over.
        for entry in entries:
            os.chown(entry, uid, gid)
        return "chown"
    for entry in entries:
        mode = stat.S_IMODE(entry.stat().st_mode)
        # Directories also need the search bit so the other user can enter them;
        # files only gain read and write, so no file becomes executable here.
        wanted = mode | (0o777 if entry.is_dir() else 0o666)
        if wanted == mode:
            continue
        try:
            os.chmod(entry, wanted)
        except OSError as exc:
            print(f"copy could not be opened for {uid}:{gid}: {exc.__class__.__name__}: {exc}", file=sys.stderr)
            raise
    return "modes"


def _run(argv, cwd, timeout, env=None, on_timeout=None):
    """Run argv in its own process group and return (ok, output, seconds, timed_out)."""
    started = time.monotonic()
    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
    except OSError as exc:
        print(f"check could not start: {exc.__class__.__name__}: {exc}", file=sys.stderr)
        return False, f"cannot start the check: {exc.__class__.__name__}", 0.0, False
    timed_out = False
    try:
        raw = proc.communicate(timeout=timeout)[0]
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            proc.kill()
        if on_timeout is not None:
            try:
                on_timeout()
            except OSError:
                pass
        try:
            raw = proc.communicate(timeout=10)[0]
        except (subprocess.TimeoutExpired, OSError):
            raw = b""
    seconds = time.monotonic() - started
    output = (raw or b"").decode("utf-8", errors="replace")
    if timed_out:
        output = (output + f"\ncheck timed out after {timeout:g} seconds\n")[-OUTPUT_TAIL:]
    return proc.returncode == 0, output, seconds, timed_out


class LocalRunner:
    """Runs each check with sh in its own fresh temporary copy of the folder."""

    name = "local"

    def __init__(self, scratch_dir=None):
        self.scratch_dir = scratch_dir
        self.copies = []
        self._counter = itertools.count()

    def _fresh_copy(self, project):
        """A new temporary copy of the folder, outside it, with modes kept."""
        dest = Path(tempfile.mkdtemp(prefix=f"local-copy-{next(self._counter)}-", dir=self.scratch_dir))
        dest.rmdir()
        self.copies.append(dest)
        return copy_project(project, dest)

    def check(self, project, command, timeout=TIMEOUT_SECONDS):
        copy = self._fresh_copy(project)
        ok, output, seconds, timed_out = _run(["sh", "-c", command], copy, timeout)
        return CheckResult(command, ok, output, seconds, timed_out)


class DockerRunner:
    """Runs each check in its own offline container on the bench-runner image."""

    name = "docker"

    def __init__(
        self,
        image=DOCKER_IMAGE,
        docker="docker",
        workdir="/work",
        scratch_dir=None,
        container_uid=DOCKER_UID,
        container_gid=DOCKER_GID,
    ):
        self.image = image
        self.docker = docker
        self.workdir = workdir
        self.scratch_dir = scratch_dir
        self.container_uid = container_uid
        self.container_gid = container_gid
        self.copies = []
        self.names = []
        # how each copy was prepared for the container's user: "chown" or "modes"
        self.preparations = []
        self._counter = itertools.count()

    def _argv(self, copy, command, name):
        return [
            self.docker,
            "run",
            "--rm",
            "--network",
            "none",
            "--user",
            f"{self.container_uid}:{self.container_gid}",
            "--name",
            name,
            "-v",
            f"{copy}:{self.workdir}",
            "-w",
            self.workdir,
            self.image,
            "sh",
            "-c",
            command,
        ]

    def _kill(self, name):
        """Stop a container whose api was killed: the api dying does not."""
        return subprocess.run(
            [self.docker, "kill", name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    def check(self, project, command, timeout=TIMEOUT_SECONDS):
        dest = Path(
            tempfile.mkdtemp(prefix=f"docker-copy-{next(self._counter)}-", dir=self.scratch_dir)
        )
        dest.rmdir()
        self.copies.append(dest)
        copy_project(project, dest)
        # Every entry of the copy is readable and writable by the user the container
        # runs as, even when the host user is not uid 1000 and cannot hand it over.
        self.preparations.append(prepare_for_user(dest, self.container_uid, self.container_gid))
        name = f"bench-check-{os.getpid()}-{next(self._counter)}"
        self.names.append(name)
        ok, output, seconds, timed_out = _run(
            self._argv(dest, command, name),
            Path(project),
            timeout,
            on_timeout=lambda: self._kill(name),
        )
        return CheckResult(command, ok, output, seconds, timed_out)


def make_docker_runner(**kwargs):
    return DockerRunner(**kwargs)


def make_local_runner(**kwargs):
    return LocalRunner(**kwargs)


class LimitedRunner:
    """Wraps a check runner so one limit holds for the whole leg, not per task.

    The leg hands every task the same semaphore: a check holds it for as long as it
    runs. Several tasks going at once therefore still never start more than the
    leg's number of checks together, which is what matters, because checks that
    start a small server of their own fail at random when too many run together.
    Everything else about the runner, including its name and its scratch folder,
    is passed straight through.
    """

    def __init__(self, runner, limiter):
        self._runner = runner
        self._limiter = limiter

    @property
    def name(self):
        return getattr(self._runner, "name", "limited")

    def check(self, project, command, timeout=TIMEOUT_SECONDS):
        with self._limiter:
            return self._runner.check(project, command, timeout)

    def __getattr__(self, item):
        return getattr(self._runner, item)


def run_checks(
    project, commands, runner, timeout=TIMEOUT_SECONDS, max_parallel=DEFAULT_CHECK_PARALLEL
):
    """Run every check of one task at once, at most max_parallel in parallel.

    Returns the results in the order the commands were given.
    """
    commands = list(commands)
    if not commands:
        return []
    workers = max(1, min(max_parallel, len(commands)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(runner.check, project, command, timeout) for command in commands]
        return [future.result() for future in futures]


def tail(text, limit=OUTPUT_TAIL):
    """The last `limit` characters of a check's output."""
    return text[-limit:] if len(text) > limit else text
