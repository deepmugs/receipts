"""CHECK_PARALLEL: how many of one task's checks a leg runs at once, and what is
recorded from it.

On the host several real tasks' own checks start a small server each and fail at
random when too many run together, so the number matters to the score. A leg reads
it from CHECK_PARALLEL (1 to 6, 2 when unset), records it as `check_parallel` in the
leg file, and refuses a resume whose leg file says something else. `rank` refuses
legs that do not all agree.

The counting runner stands in for a check runner: it records the most checks it ever
saw running together, which is the number the whole task is about.
"""

from __future__ import annotations

import io
import json
import shutil
import sys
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
    TASKS_DIR_ENV,
    LegError,
    leg_from_env,
    run_leg,
)
from bench.rank import RankError, rank  # noqa: E402
from bench.replay_model import RecordedModel  # noqa: E402
from bench.runners import (  # noqa: E402
    CHECK_PARALLEL_ENV,
    DEFAULT_CHECK_PARALLEL,
    CheckParallelError,
    CheckResult,
    parse_check_parallel,
)
from bench.taskset import set_sha256, task_sha256  # noqa: E402
from tests.fake_server import FakeModelServer  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "tasks"
# More checks than any allowed setting, so a leg that ran them all together shows it.
CHECKS = ["echo one", "echo two", "echo three", "echo four", "echo five", "echo six"]


class CountingRunner:
    """A check runner that says how many of its checks it saw running together."""

    name = "counting"

    def __init__(self, hold=0.25):
        self.hold = hold
        self.lock = threading.Lock()
        self.running = 0
        self.peak = 0
        self.calls = 0

    def check(self, project, command, timeout=300):
        with self.lock:
            self.running += 1
            self.calls += 1
            self.peak = max(self.peak, self.running)
        started = time.monotonic()
        time.sleep(self.hold)
        with self.lock:
            self.running -= 1
        return CheckResult(command, True, "", time.monotonic() - started)


def temp_set(tmp_path, checks=None):
    """A copy of the fixture task set whose build task lists the given checks.

    The set is frozen by hash, so the manifest is re-recorded after the change. The
    checks are never run here: every test uses the counting runner.
    """
    folder = tmp_path / "set"
    shutil.copytree(FIXTURES, folder)
    path = folder / "t01" / "task.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    spec["checks"] = list(checks or CHECKS)
    path.write_text(json.dumps(spec), encoding="utf-8")
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pairs = []
    for entry in manifest["tasks"]:
        entry["sha256"] = task_sha256(folder / entry["id"])
        pairs.append((entry["id"], entry["sha256"]))
    manifest["set_sha256"] = set_sha256(pairs)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def fixture_env(set_dir, legs_dir, label="qwen3.8-27b", **extra):
    """The environment of a fixture-mode leg: the recorded model, no server."""
    env = {
        "MEASURE_FIXTURES": "1",
        "MEASURE_MODEL": "recorded",
        "MEASURE_RUNNER": "local",
        TASKS_DIR_ENV: str(set_dir),
        LABEL_ENV: label,
        LEGS_DIR_ENV: str(legs_dir),
        "MODEL_URL": "http://recorded.invalid/v1",
        "MODEL_KEY": "k",
        "MODEL_NAME": "m",
    }
    env.update({key: value for key, value in extra.items() if value is not None})
    return env


def run_fixture_leg(tmp_path, **extra):
    """A fixture-mode leg over the six-check set, on the counting runner."""
    legs_dir = tmp_path / "legs"
    runner = CountingRunner()
    document = leg_from_env(
        fixture_env(temp_set(tmp_path), legs_dir, **extra), runner=runner, out=io.StringIO()
    )
    return document, runner, legs_dir


def read_leg(legs_dir, label):
    return json.loads((Path(legs_dir) / f"{label}.json").read_text(encoding="utf-8"))


# -- the number read from the environment ---------------------------------


def test_a_leg_runs_two_checks_at_a_time_when_nothing_is_set(tmp_path):
    """The rule the whole task exists for. Today's code runs all six together."""
    document, runner, legs_dir = run_fixture_leg(tmp_path)
    assert runner.calls == 6
    assert runner.peak == 2, "two at a time, never more"
    assert document["check_parallel"] == 2
    assert read_leg(legs_dir, "qwen3.8-27b")["check_parallel"] == 2


def test_a_leg_runs_three_at_a_time_when_three_is_set(tmp_path):
    document, runner, legs_dir = run_fixture_leg(tmp_path, **{CHECK_PARALLEL_ENV: "3"})
    assert runner.peak == 3, "three at a time, never more"
    assert document["check_parallel"] == 3
    assert read_leg(legs_dir, "qwen3.8-27b")["check_parallel"] == 3


@pytest.mark.parametrize("value,peak", [("1", 1), ("6", 6)])
def test_any_whole_number_from_one_to_six_is_accepted(tmp_path, value, peak):
    document, runner, _legs_dir = run_fixture_leg(tmp_path, **{CHECK_PARALLEL_ENV: value})
    assert runner.peak == peak
    assert document["check_parallel"] == int(value)


def test_the_default_is_two_and_the_fixed_six_is_gone():
    assert DEFAULT_CHECK_PARALLEL == 2
    import bench.runners

    assert not hasattr(bench.runners, "MAX_PARALLEL")


@pytest.mark.parametrize("value", ["0", "7", "two", ""])
def test_parse_check_parallel_names_the_variable_and_refuses(value):
    with pytest.raises(CheckParallelError) as caught:
        parse_check_parallel(value)
    assert CHECK_PARALLEL_ENV in str(caught.value)


@pytest.mark.parametrize("value", ["0", "7", "two", "", "  ", "2.0", "-1", "02"])
def test_a_wrong_setting_stops_the_leg_before_any_request(tmp_path, value):
    """Nothing is asked and nothing is written: the setting is wrong, not the model."""
    legs_dir = tmp_path / "legs"
    with FakeModelServer(model_id="served-1") as fake:
        runner = CountingRunner()
        environ = fixture_env(temp_set(tmp_path), legs_dir, **{CHECK_PARALLEL_ENV: value})
        environ.pop("MEASURE_FIXTURES")  # a real api, so the request count means something
        environ["MODEL_URL"] = fake.base_url
        with pytest.raises(LegError) as caught:
            leg_from_env(environ, runner=runner, out=io.StringIO())
        assert CHECK_PARALLEL_ENV in str(caught.value)
        assert fake.posts == [] and fake.gets == []
        assert runner.calls == 0
    assert not (legs_dir / "qwen3.8-27b.json").exists()


def test_the_command_line_refuses_a_wrong_setting_and_exits_non_zero(tmp_path, capsys):
    legs_dir = tmp_path / "legs"
    environ = fixture_env(temp_set(tmp_path), legs_dir, **{CHECK_PARALLEL_ENV: "7"})
    assert main(["leg"], environ=environ) == 1
    assert CHECK_PARALLEL_ENV in capsys.readouterr().err
    assert not (legs_dir / "qwen3.8-27b.json").exists()


def test_fixture_mode_refuses_a_wrong_setting_and_writes_no_result(tmp_path):
    """The same rule through sh scripts/measure.sh, which the checks also run."""
    import os
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    shutil.copytree(ROOT / "bench", repo / "bench")
    shutil.copytree(ROOT / "scripts", repo / "scripts")
    shutil.copytree(ROOT / "tests" / "fixtures", repo / "tests" / "fixtures")
    result = repo / ".cp-refuse.json"
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LANG": "C.UTF-8",
        "MEASURE_FIXTURES": "1",
        "RESULT_OUT": str(result),
        CHECK_PARALLEL_ENV: "7",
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
    assert CHECK_PARALLEL_ENV in proc.stdout + proc.stderr
    assert not result.exists()


# -- resuming a leg that ran a different number ---------------------------


def _partial_leg_file(legs_dir, **extra):
    """A leg file with t01 finished and t02 not, as an interrupted run leaves it."""
    from bench.taskset import load_task_set

    legs_dir.mkdir(parents=True, exist_ok=True)
    document = {
        "set_sha256": load_task_set(FIXTURES).set_sha256,
        "label": "qwen3.8-27b",
        "note": "vllm 0.6.3",
        "task_parallel": 1,
        "served_model": "qwen3.8-27b-2025-11-20-awq",
        "request_settings": {},
        "started_at": "2025-11-30T22:00:00",
        "finished_at": None,
        "finished": False,
        "tasks": [
            {
                "id": "t01",
                "kind": "build",
                "score": 1,
                "attempts": 2,
                "seconds": 3.5,
                "output_tokens": 135,
            }
        ],
    }
    document.update(extra)
    path = legs_dir / "qwen3.8-27b.json"
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return path


def _resume(tmp_path, legs_dir, check_parallel):
    """Resume the hand-written leg file, counting what the model is asked."""
    from bench.leg import LegSettings

    model = RecordedModel.load("qwen3.8-27b")
    runner = CountingRunner()
    settings = LegSettings(
        tasks_dir=str(FIXTURES),
        label="qwen3.8-27b",
        legs_dir=str(legs_dir),
        check_parallel=check_parallel,
    )
    with pytest.raises(LegError) as caught:
        run_leg(settings, model, runner, out=io.StringIO(), timeout=30)
    return str(caught.value), model, runner


@pytest.mark.parametrize("stored", [2, 3, 6, None])
def test_a_leg_file_made_at_another_setting_is_refused(tmp_path, stored):
    """Different, or not recorded at all: either way the run stops and says what to do."""
    legs_dir = tmp_path / "legs"
    extra = {} if stored is None else {"check_parallel": stored}
    path = _partial_leg_file(legs_dir, **extra)
    before = path.read_bytes()
    # a number the stored leg file never carries: 4 with the values below
    wanted = 4
    message, model, runner = _resume(tmp_path, legs_dir, wanted)
    assert "different label" in message
    assert str(wanted) in message
    if stored is not None:
        assert str(stored) in message
    assert model.request_count == 0, "no request may be made against a mismatch"
    assert runner.calls == 0
    assert path.read_bytes() == before, "the leg file is left as it was"


@pytest.mark.parametrize("stored", [1, 2, 6])
def test_a_leg_file_at_the_same_setting_still_resumes(tmp_path, stored):
    """Guard for the rule above: a matching number resumes as it always did."""
    from bench.leg import LegSettings

    legs_dir = tmp_path / "legs"
    _partial_leg_file(legs_dir, check_parallel=stored)
    model = RecordedModel.load("qwen3.8-27b")
    document = run_leg(
        LegSettings(
            tasks_dir=str(FIXTURES),
            label="qwen3.8-27b",
            legs_dir=str(legs_dir),
            check_parallel=stored,
        ),
        model,
        CountingRunner(),
        out=io.StringIO(),
        timeout=30,
    )
    assert document["finished"] is True
    assert document["check_parallel"] == stored
    assert [entry["id"] for entry in document["tasks"]] == ["t01", "t02"]


# -- rank must not mix settings -------------------------------------------


def leg_document(label, scores, check_parallel=2):
    return {
        "set_sha256": json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))[
            "set_sha256"
        ],
        "label": label,
        "note": "runtime 1.0",
        "check_parallel": check_parallel,
        "served_model": f"{label}-served",
        "request_settings": {},
        "started_at": "2025-12-01T09:00:00",
        "finished_at": "2025-12-01T11:00:00",
        "finished": True,
        "tasks": [
            {
                "id": "t01",
                "kind": "build",
                "score": scores[0],
                "attempts": 1,
                "seconds": 1.5,
                "output_tokens": 40,
            },
            {
                "id": "t02",
                "kind": "fact",
                "score": scores[1],
                "attempts": 1,
                "seconds": 1.5,
                "output_tokens": 40,
            },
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


def required_documents(parallel=2):
    values = parallel if isinstance(parallel, dict) else {
        "qwen3.8-27b": parallel,
        "qwen3.6-35b-a3b": parallel,
        "inkling-2-mini": parallel,
    }
    return [
        leg_document("qwen3.8-27b", (1, 1), values["qwen3.8-27b"]),
        leg_document("qwen3.6-35b-a3b", (0, 0), values["qwen3.6-35b-a3b"]),
        leg_document("inkling-2-mini", (0, 1), values["inkling-2-mini"]),
    ]


def test_rank_refuses_legs_at_different_settings_and_writes_nothing(tmp_path):
    legs_dir = write_legs(tmp_path / "legs", required_documents({
        "qwen3.8-27b": 2, "qwen3.6-35b-a3b": 3, "inkling-2-mini": 2}))
    result = tmp_path / "out" / "result.json"
    with pytest.raises(RankError) as caught:
        rank(legs_dir=str(legs_dir), result_out=str(result), out=io.StringIO())
    message = str(caught.value)
    assert "qwen3.6-35b-a3b" in message and "3" in message
    assert "qwen3.8-27b" in message and "2" in message
    assert not result.exists()
    assert not (tmp_path / "out").exists()


def test_rank_refuses_a_leg_that_does_not_say_its_setting(tmp_path):
    documents = required_documents(2)
    documents[2].pop("check_parallel")
    legs_dir = write_legs(tmp_path / "legs", documents)
    result = tmp_path / "out" / "result.json"
    with pytest.raises(RankError) as caught:
        rank(legs_dir=str(legs_dir), result_out=str(result), out=io.StringIO())
    message = str(caught.value)
    assert "inkling-2-mini" in message
    assert "does not say how many checks" in message
    assert not result.exists()


def test_rank_of_agreeing_legs_records_the_number(tmp_path):
    legs_dir = write_legs(tmp_path / "legs", required_documents(3))
    result = tmp_path / "out" / "result.json"
    document = rank(
        legs_dir=str(legs_dir),
        result_out=str(result),
        out=io.StringIO(),
        ran_at="2025-12-01T12:00:00",
    )
    assert document["check_parallel"] == 3
    on_disk = json.loads(result.read_text(encoding="utf-8"))
    assert on_disk["check_parallel"] == 3
    assert on_disk["measured"] == 2


# -- what the owner reads ---------------------------------------------------


def test_readme_how_to_run_it_says_checks_run_two_at_a_time():
    body = (ROOT / "README.md").read_text(encoding="utf-8").split("## How to run it", 1)[1]
    body = body.split("\n## ", 1)[0]
    sentence = [line for line in body.split(".") if CHECK_PARALLEL_ENV in line]
    assert sentence, "one sentence must name CHECK_PARALLEL"
    flat = " ".join(sentence[0].split())
    assert "2 at a time" in flat
    assert "server" in flat, "and why: checks that start a server of their own"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
