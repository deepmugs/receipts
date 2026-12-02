"""Check runners: fresh copy per check, modes kept, parallel limit, timeouts,
and the docker runner's arguments, shown with a fake `docker` on PATH.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import tempfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.runners import (  # noqa: E402
    DEFAULT_CHECK_PARALLEL,
    DOCKER_GID,
    DOCKER_IMAGE,
    DOCKER_UID,
    CheckResult,
    DockerRunner,
    LocalRunner,
    copy_project,
    prepare_for_user,
    run_checks,
    tail,
)

FIXTURE_BASE = ROOT / "tests" / "fixtures" / "tasks" / "t01" / "base"

# A stand-in for docker. It records its arguments as one JSON list per call, then
# honours only what the tests assert about it: the -v host:container mount (the
# copy the check must run in) and the trailing "sh -c <command>".
FAKE_DOCKER = '''#!/usr/bin/env python3
import json
import os
import subprocess
import sys

argv = sys.argv[1:]
with open(os.environ["FAKE_DOCKER_LOG"], "a", encoding="utf-8") as handle:
    handle.write(json.dumps(argv) + "\\n")

folder = None
for index, item in enumerate(argv):
    if item == "-v" and index + 1 < len(argv) and ":" in argv[index + 1]:
        folder = argv[index + 1].rsplit(":", 1)[0]
cmd = None
for index in range(len(argv) - 2):
    if argv[index] == "sh" and argv[index + 1] == "-c":
        cmd = argv[index + 2]
if not folder or cmd is None:
    sys.stderr.write("fake docker: no mount or no command\\n")
    raise SystemExit(9)
raise SystemExit(subprocess.call(["sh", "-c", cmd], cwd=folder))
'''


@pytest.fixture
def exec_root():
    """A temporary folder inside the repo copy that allows exec.

    /tmp here is mounted without exec, so a copy whose executable bits must
    survive (and the fake docker itself) has to sit inside the project folder.
    The folder is removed again when the test ends.
    """
    folder = Path(tempfile.mkdtemp(prefix="runner-scratch-", dir=str(ROOT)))
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def project(exec_root):
    target = exec_root / "project"
    copy_project(FIXTURE_BASE, target)
    return target


@pytest.fixture
def fake_docker(exec_root):
    """Put a fake `docker` on PATH that records its arguments and runs the command."""
    bin_dir = exec_root / "bin"
    bin_dir.mkdir()
    script = bin_dir / "docker"
    script.write_text(FAKE_DOCKER, encoding="utf-8")
    os.chmod(script, 0o755)
    log = exec_root / "docker.log"
    log.touch()
    saved_path = os.environ["PATH"]
    os.environ["PATH"] = str(bin_dir) + os.pathsep + saved_path
    os.environ["FAKE_DOCKER_LOG"] = str(log)
    try:
        yield script, log
    finally:
        os.environ["PATH"] = saved_path
        os.environ.pop("FAKE_DOCKER_LOG", None)


def recorded_calls(log):
    text = log.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_copy_project_keeps_modes_and_opens_for_the_runner(project, tmp_path):
    copy = copy_project(project, tmp_path / "copy")
    helper = copy / "checks" / "run_widget.sh"
    mode = stat.S_IMODE(helper.stat().st_mode)
    assert mode & stat.S_IXUSR, "the helper script must stay executable"
    assert mode & stat.S_IWUSR, "the runner's user must be able to write"
    assert mode & stat.S_IRUSR
    plain = copy / "src" / "widget.py"
    assert not stat.S_IMODE(plain.stat().st_mode) & stat.S_IXUSR


def test_local_runner_runs_sh_in_its_own_fresh_copy(project, exec_root):
    runner = LocalRunner(scratch_dir=str(exec_root))
    results = run_checks(
        project,
        ["echo hello > scratch.txt", "test ! -e scratch.txt"],
        runner,
        timeout=30,
    )
    assert [r.ok for r in results] == [True, True], [r.output for r in results]
    assert len(set(runner.copies)) == 2
    # the scratch file landed in exactly one of the two copies: never shared
    with_scratch = [copy for copy in runner.copies if (copy / "scratch.txt").exists()]
    assert len(with_scratch) == 1
    assert not (project / "scratch.txt").exists()


def test_local_runner_check_reports_failure_and_output(project, exec_root):
    runner = LocalRunner(scratch_dir=str(exec_root))
    result = runner.check(project, "echo to-stderr >&2; exit 3", timeout=30)
    assert result.ok is False
    assert "to-stderr" in result.output
    assert result.command == "echo to-stderr >&2; exit 3"
    assert result.seconds >= 0


def test_a_check_that_runs_past_its_limit_fails(project, exec_root):
    runner = LocalRunner(scratch_dir=str(exec_root))
    result = runner.check(project, "sleep 10", timeout=1)
    assert result.ok is False
    assert result.timed_out is True
    assert "timed out" in result.output
    assert result.seconds < 8


def test_checks_of_one_task_run_at_once_and_are_limited(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    runner = LocalRunner(scratch_dir=str(tmp_path))
    started = time.monotonic()
    results = run_checks(empty, ["sleep 1"] * 4, runner, timeout=30, max_parallel=6)
    parallel_seconds = time.monotonic() - started
    assert all(r.ok for r in results)
    assert parallel_seconds < 2.5, "six at once means four one-second checks overlap"
    started = time.monotonic()
    run_checks(empty, ["sleep 1"] * 4, runner, timeout=30, max_parallel=1)
    serial_seconds = time.monotonic() - started
    assert serial_seconds >= 3.5, "one at a time means the four add up"


def test_run_checks_runs_two_at_a_time_when_no_number_is_given(tmp_path):
    """The default a leg gets when CHECK_PARALLEL is unset. Today's default is six,
    so six one-second checks finish in about a second; two at a time takes three."""
    import threading

    class CountingRunner:
        def __init__(self):
            self.lock = threading.Lock()
            self.running = 0
            self.peak = 0

        def check(self, project, command, timeout=300):
            with self.lock:
                self.running += 1
                self.peak = max(self.peak, self.running)
            started = time.monotonic()
            time.sleep(0.5)
            with self.lock:
                self.running -= 1
            return CheckResult(command, True, "", time.monotonic() - started)

    empty = tmp_path / "empty"
    empty.mkdir()
    runner = CountingRunner()
    results = run_checks(empty, ["sleep 1"] * 6, runner, timeout=30)
    assert [r.ok for r in results] == [True] * 6
    assert runner.peak == 2, "two at a time, never more"
    assert DEFAULT_CHECK_PARALLEL == 2


def test_run_checks_returns_results_in_order(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    runner = LocalRunner(scratch_dir=str(tmp_path))
    results = run_checks(empty, ["echo a", "exit 1", "echo c"], runner, timeout=30)
    assert [r.command for r in results] == ["echo a", "exit 1", "echo c"]
    assert [r.ok for r in results] == [True, False, True]


def _all_entries(folder):
    out = [folder]
    for dirpath, dirnames, filenames in os.walk(folder):
        dirnames.sort()
        for name in sorted(dirnames) + sorted(filenames):
            out.append(Path(dirpath) / name)
    return out


def test_prepare_for_user_opens_the_copy_for_another_user_without_losing_exec(project):
    """A copy prepared for uid/gid 1000 is readable and writable by someone who is
    not the file's owner, and executable files stay executable.

    This is the case on the host, where the host user is usually not uid 1000 and
    so cannot hand the copy over to it: the fallback opens read and write for group
    and other instead.
    """
    if os.geteuid() == 0:
        pytest.skip("as root, chown always works and the mode fallback is not reached")
    copy = copy_project(project, project.parent / "prepared")
    helper_before = stat.S_IMODE((copy / "checks" / "run_widget.sh").stat().st_mode)
    owner_before = (copy / "src" / "widget.py").stat().st_uid
    how = prepare_for_user(copy, DOCKER_UID + 1, DOCKER_GID + 1)
    assert how in ("chown", "modes")
    if how == "modes":
        # ownership untouched, so the container's user reaches it through the bits
        assert (copy / "src" / "widget.py").stat().st_uid == owner_before
    for entry in _all_entries(copy):
        mode = stat.S_IMODE(entry.stat().st_mode)
        assert mode & stat.S_IRGRP and mode & stat.S_IWGRP, entry
        assert mode & stat.S_IROTH and mode & stat.S_IWOTH, entry
        if os.geteuid() != DOCKER_UID + 1:
            # os.access follows the real caller, so it only proves anything here
            # when the caller is not the user the copy was prepared for.
            assert os.access(entry, os.R_OK | os.W_OK), entry
    helper = copy / "checks" / "run_widget.sh"
    assert stat.S_IMODE(helper.stat().st_mode) & stat.S_IXUSR
    assert stat.S_IMODE(helper.stat().st_mode) == helper_before | 0o666


def test_docker_runner_prepares_each_copy_for_the_container_user(fake_docker, project, exec_root):
    """With the fake docker on PATH, the copy each check runs in is readable and
    writable for a user other than the file's owner, and helpers stay executable.
    """
    script, log = fake_docker
    runner = DockerRunner(scratch_dir=str(exec_root))
    assert (runner.container_uid, runner.container_gid) == (DOCKER_UID, DOCKER_GID)
    result = runner.check(
        project,
        "test -x checks/run_widget.sh && printf ok > made-by-1000.txt && cat made-by-1000.txt",
        timeout=60,
    )
    assert result.ok, result.output
    assert result.output.strip().endswith("ok")
    assert runner.preparations == ["chown"] or runner.preparations == ["modes"]
    copy = runner.copies[-1]
    for entry in _all_entries(copy):
        if entry.name == "made-by-1000.txt":
            continue
        mode = stat.S_IMODE(entry.stat().st_mode)
        if runner.preparations[-1] == "modes":
            assert mode & stat.S_IRGRP and mode & stat.S_IWGRP, entry
            assert mode & stat.S_IROTH and mode & stat.S_IWOTH, entry
            if entry.is_dir():
                assert mode & stat.S_IXGRP and mode & stat.S_IXOTH, entry
        else:
            assert entry.stat().st_uid == DOCKER_UID, entry
            assert entry.stat().st_gid == DOCKER_GID, entry
    helper = copy / "checks" / "run_widget.sh"
    assert stat.S_IMODE(helper.stat().st_mode) & stat.S_IXUSR
    assert (copy / "made-by-1000.txt").exists()


def test_prepare_for_user_falls_back_to_modes_when_it_cannot_take_the_owner(project):
    """When the runner may not hand the copy to the container's user, which is the
    host case where the host user is not uid 1000, every entry still gains read and
    write for group and other and keeps its executable bits.
    """
    if os.geteuid() == 0:
        pytest.skip("as root the copy can always be handed over")
    copy = copy_project(project, project.parent / "fallback")
    helper = copy / "checks" / "run_widget.sh"
    before = stat.S_IMODE(helper.stat().st_mode)
    before_exec = {entry: bool(stat.S_IMODE(entry.stat().st_mode) & 0o111) for entry in _all_entries(copy)}
    owner = (copy / "src" / "widget.py").stat().st_uid
    # A uid this process may not set as owner, so the hand-over is refused.
    unreachable = 65534 if os.geteuid() != 65534 else 65533
    how = prepare_for_user(copy, unreachable, unreachable)
    assert how == "modes"
    assert (copy / "src" / "widget.py").stat().st_uid == owner, "ownership must stay as it is"
    for entry in _all_entries(copy):
        mode = stat.S_IMODE(entry.stat().st_mode)
        assert mode & stat.S_IRGRP and mode & stat.S_IWGRP, entry
        assert mode & stat.S_IROTH and mode & stat.S_IWOTH, entry
        if entry.is_dir():
            # the other user must also be able to enter each folder
            assert mode & stat.S_IXGRP and mode & stat.S_IXOTH, entry
        else:
            # the fallback must never make a plain file executable
            assert bool(mode & 0o111) == before_exec.get(entry, False), entry
    after = stat.S_IMODE(helper.stat().st_mode)
    assert after & stat.S_IXUSR, "the helper script must stay executable"
    assert after == before | 0o666
    # a plain file is never made executable by the fallback
    plain = copy / "src" / "widget.py"
    assert not stat.S_IMODE(plain.stat().st_mode) & 0o111


def test_docker_runner_prepares_the_copy_when_the_host_is_not_uid_1000(fake_docker, project, exec_root):
    """The host case the brief names: the host user cannot hand the copy to uid
    1000, so the copy keeps its owner and gains read and write for group and other
    on every file and folder, and the helper script stays executable.
    """
    if os.geteuid() == 0:
        pytest.skip("as root the copy can always be handed over")
    script, log = fake_docker
    foreign = 65534 if os.getuid() != 65534 else 65533
    runner = DockerRunner(
        container_uid=foreign, container_gid=foreign, scratch_dir=str(exec_root)
    )
    result = runner.check(
        project, "test -x checks/run_widget.sh && printf x > scratch.txt", timeout=60
    )
    assert result.ok, result.output
    assert runner.preparations == ["modes"]
    copy = runner.copies[-1]
    owner = (copy / "src" / "widget.py").stat().st_uid
    assert owner != foreign, "the copy keeps its own owner when it cannot be handed over"
    # The entries that came from the project are the ones the preparation opened;
    # scratch.txt is the check's own file, written afterwards as the container user.
    for entry in _all_entries(copy):
        if entry.name == "scratch.txt":
            continue
        mode = stat.S_IMODE(entry.stat().st_mode)
        assert mode & stat.S_IRGRP and mode & stat.S_IWGRP, entry
        assert mode & stat.S_IROTH and mode & stat.S_IWOTH, entry
        if entry.is_dir():
            assert mode & stat.S_IXGRP and mode & stat.S_IXOTH, entry
    helper = copy / "checks" / "run_widget.sh"
    assert stat.S_IMODE(helper.stat().st_mode) & stat.S_IXUSR, "helper stays executable"
    plain = copy / "src" / "widget.py"
    assert not stat.S_IMODE(plain.stat().st_mode) & 0o111, "no file is made executable"
    assert (copy / "scratch.txt").exists()


def test_docker_runner_arguments_and_fresh_copy_per_check(fake_docker, project, exec_root):
    script, log = fake_docker
    runner = DockerRunner(scratch_dir=str(exec_root))  # finds the fake docker on PATH
    assert runner.docker == "docker"
    results = run_checks(
        project,
        ["printf scratch > one.txt", "test ! -e one.txt"],
        runner,
        timeout=60,
    )
    assert [r.ok for r in results] == [True, True], [r.output for r in results]
    calls = recorded_calls(log)
    assert len(calls) == 2
    by_command = {argv[-1]: argv for argv in calls}
    assert set(by_command) == {results[0].command, results[1].command}
    for result in results:
        argv = by_command[result.command]
        assert argv[:2] == ["run", "--rm"]
        assert argv[argv.index("--network") + 1] == "none"
        assert argv[argv.index("--user") + 1] == "1000:1000"
        assert DOCKER_IMAGE in argv
        assert argv[-3:-1] == ["sh", "-c"]
        mounted = argv[argv.index("-v") + 1]
        assert any(mounted.startswith(str(copy)) for copy in runner.copies)
    # Which copy each check ran in comes from its own mount, not the order the two
    # threads happened to record their copies in.
    mounted = {
        argv[argv.index("-v") + 1].rsplit(":", 1)[0]: argv[-1] for argv in calls
    }
    assert set(mounted) == {str(copy) for copy in runner.copies}
    assert len(set(runner.copies)) == 2
    for host, command in mounted.items():
        written = Path(host) / "one.txt"
        if command == "printf scratch > one.txt":
            assert written.exists(), command
        else:
            assert not written.exists(), command


def test_docker_runner_keeps_helper_scripts_executable(fake_docker, project, exec_root):
    script, log = fake_docker
    runner = DockerRunner(scratch_dir=str(exec_root))
    # The checks start helper scripts, so the executable bit must survive the copy.
    result = runner.check(project, "test -x checks/run_widget.sh && echo executable-bit-ok", timeout=60)
    assert result.ok, result.output
    assert "executable-bit-ok" in result.output
    # and the helper really runs when the code is fixed
    fixed = project / "src" / "widget.py"
    fixed.write_text(
        'def total(values):\n    result = 0\n    for value in values:\n'
        "        result += value\n    return result\n",
        encoding="utf-8",
    )
    again = runner.check(project, "sh checks/run_widget.sh", timeout=60)
    assert again.ok, again.output
    assert "widget check ok" in again.output


def test_docker_runner_kills_a_timed_out_container(fake_docker, project, exec_root):
    script, log = fake_docker
    runner = DockerRunner(scratch_dir=str(exec_root))
    result = runner.check(project, "sleep 20", timeout=1)
    assert result.ok is False
    assert result.timed_out is True
    assert runner.names
    calls = recorded_calls(log)
    kills = [argv for argv in calls if argv[:1] == ["kill"]]
    assert kills, calls
    assert kills[0] == ["kill", runner.names[0]]


def test_docker_runner_names_each_container(fake_docker, project, exec_root):
    script, log = fake_docker
    runner = DockerRunner(scratch_dir=str(exec_root))
    run_checks(project, ["true", "true"], runner, timeout=30)
    calls = recorded_calls(log)
    names = [argv[argv.index("--name") + 1] for argv in calls]
    assert len(set(names)) == 2
    assert all(name.startswith("bench-check-") for name in names)


def test_docker_runner_reports_a_container_that_cannot_start(fake_docker, project, exec_root):
    script, log = fake_docker
    runner = DockerRunner(docker=str(project / "no-such-docker"), scratch_dir=str(exec_root))
    result = runner.check(project, "true", timeout=30)
    assert result.ok is False
    assert "cannot start" in result.output


def test_tail_keeps_the_last_characters():
    assert tail("abcdefghij", 4) == "ghij"
    assert tail("short", 40) == "short"
