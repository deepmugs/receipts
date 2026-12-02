"""scripts/measure.sh: what it refuses, and fixture mode end to end.

Each test runs the real script with `sh` in a small copy of the product (bench/,
scripts/ and tests/fixtures/) inside a temporary folder, so a run cannot touch the
repo's own results/ and the tests pass whether or not results/result.json exists.
The copy has no server and no docker: fixture mode is the only way it can run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.cli import main  # noqa: E402
from bench.leg import LABEL_ENV, LEGS_DIR_ENV, TASKS_DIR_ENV  # noqa: E402
from bench.replay_model import RecordedModel  # noqa: E402
from bench.taskset import load_task_set  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "tasks"
REQUIRED_RESULT_KEYS = [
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
BAR_TEXT = "2 of 2 real-use calls reproduced, on 20 real tasks"
HOST_ENV = {
    TASKS_DIR_ENV: str(FIXTURES),
    "MODEL_URL": "http://localhost:9/v1",
    "MODEL_KEY": "x",
    "MODEL_NAME": "x",
    LABEL_ENV: "qwen3.8-27b",
}


def make_repo(tmp_path):
    """A copy of the product in a temporary folder, without git or docs."""
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    shutil.copytree(ROOT / "bench", repo / "bench")
    shutil.copytree(ROOT / "scripts", repo / "scripts")
    shutil.copytree(ROOT / "tests" / "fixtures", repo / "tests" / "fixtures")
    return repo


def base_env(**extra):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8"}
    env.update({key: str(value) for key, value in extra.items() if value is not None})
    return env


def run_script(repo, args, env):
    return subprocess.run(
        ["sh", "scripts/measure.sh", *args],
        cwd=str(repo),
        env=base_env(**env),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def fixture_env(result_out, **extra):
    env = {"MEASURE_FIXTURES": "1", "RESULT_OUT": str(result_out)}
    env.update(extra)
    return env


# -- fixture mode ---------------------------------------------------------


def test_fixture_mode_writes_only_the_named_result(tmp_path):
    repo = make_repo(tmp_path)
    result = tmp_path / "fx-result.json"
    proc = run_script(repo, [], fixture_env(result))
    assert proc.returncode == 0, proc.stderr
    document = json.loads(result.read_text(encoding="utf-8"))
    assert sorted(document) == REQUIRED_RESULT_KEYS
    assert document["bar"] == BAR_TEXT
    assert document["measured"] == 2
    assert document["passed"] is True
    assert document["inputs"]["tasks"] == {"build": 1, "fact": 1}
    assert [entry["label"] for entry in document["ranking"]] == [
        "qwen3.8-27b",
        "inkling-2-mini",
        "qwen3.6-35b-a3b",
    ]
    # nothing else was written: no results folder, no leftover scratch folder
    assert not (repo / "results").exists()
    left = sorted(p.name for p in repo.iterdir())
    assert left == ["bench", "scripts", "tests"]


def test_fixture_mode_never_needs_or_uses_tasks_dir_or_a_server(tmp_path):
    repo = make_repo(tmp_path)
    result = tmp_path / "fx-result.json"
    # a TASKS_DIR that does not exist and no server settings at all
    proc = run_script(repo, [], fixture_env(result, TASKS_DIR=str(tmp_path / "nowhere")))
    assert proc.returncode == 0, proc.stderr
    assert json.loads(result.read_text(encoding="utf-8"))["measured"] == 2
    assert "TASKS_DIR" in proc.stderr


def test_fixture_mode_refuses_to_write_under_results(tmp_path):
    repo = make_repo(tmp_path)
    proc = run_script(repo, [], fixture_env(repo / "results" / "result.json"))
    assert proc.returncode != 0
    assert "never writes" in proc.stderr
    assert not (repo / "results").exists()


def test_fixture_mode_needs_result_out(tmp_path):
    repo = make_repo(tmp_path)
    proc = run_script(repo, [], {"MEASURE_FIXTURES": "1"})
    assert proc.returncode != 0
    assert "RESULT_OUT" in proc.stderr
    assert not (repo / "results").exists()


def test_fixture_mode_leg_and_rank_share_the_temporary_legs_folder(tmp_path):
    repo = make_repo(tmp_path)
    result = tmp_path / "fx-result.json"
    legs = tmp_path / "legs"
    env = fixture_env(result, LEGS_DIR=str(legs))
    for label in ("qwen3.8-27b", "qwen3.6-35b-a3b", "inkling-2-mini"):
        proc = run_script(repo, ["leg"], {**env, LABEL_ENV: label})
        assert proc.returncode == 0, proc.stderr
    # a leg run on its own is refused until every required leg is there
    proc = run_script(repo, ["rank"], env)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(result.read_text(encoding="utf-8"))["measured"] == 2
    assert sorted(p.name for p in legs.iterdir()) == [
        "inkling-2-mini.json",
        "qwen3.6-35b-a3b.json",
        "qwen3.8-27b.json",
    ]
    assert not (repo / "results").exists()
    assert sorted(p.name for p in repo.iterdir()) == ["bench", "scripts", "tests"]


# -- rank needs the manifest of the task set ----------------------------


def ready_legs(tmp_path):
    """Three finished, agreeing leg files, as three completed legs leave them."""
    legs_dir = tmp_path / "legs"
    environ = leg_environment(FIXTURES, legs_dir)
    for label in ("qwen3.8-27b", "qwen3.6-35b-a3b", "inkling-2-mini"):
        assert main(["leg"], environ={**environ, LABEL_ENV: label}) == 0
    return legs_dir


def test_rank_without_tasks_dir_is_refused_and_writes_no_result(tmp_path):
    repo = make_repo(tmp_path)
    legs = ready_legs(tmp_path)
    result = tmp_path / "result.json"
    proc = run_script(repo, ["rank"], {"LEGS_DIR": str(legs), "RESULT_OUT": str(result)})
    assert proc.returncode != 0
    assert "TASKS_DIR" in proc.stderr
    assert "manifest" in proc.stderr
    assert not result.exists()
    assert not (repo / "results").exists()


def test_rank_with_a_tasks_dir_that_has_no_manifest_is_refused(tmp_path):
    repo = make_repo(tmp_path)
    legs = ready_legs(tmp_path)
    result = tmp_path / "result.json"
    not_a_set = tmp_path / "not-a-set"
    not_a_set.mkdir()
    proc = run_script(
        repo,
        ["rank"],
        {
            "LEGS_DIR": str(legs),
            "RESULT_OUT": str(result),
            TASKS_DIR_ENV: str(not_a_set),
        },
    )
    assert proc.returncode != 0
    assert "manifest.json" in proc.stderr
    assert not result.exists()
    assert not (repo / "results").exists()


def test_rank_with_the_real_tasks_dir_ranks_three_agreeing_legs(tmp_path):
    repo = make_repo(tmp_path)
    legs = ready_legs(tmp_path)
    result = tmp_path / "result.json"
    proc = run_script(
        repo,
        ["rank"],
        {
            "LEGS_DIR": str(legs),
            "RESULT_OUT": str(result),
            TASKS_DIR_ENV: str(repo / "tests" / "fixtures" / "tasks"),
        },
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(result.read_text(encoding="utf-8"))["measured"] == 2


# -- an unknown subcommand ---------------------------------------------


def test_an_unknown_subcommand_is_refused(tmp_path):
    repo = make_repo(tmp_path)
    proc = run_script(repo, ["fly"], {})
    assert proc.returncode == 2
    assert "usage" in proc.stderr


# -- the host leg path refuses a wrong environment -----------------------


@pytest.mark.parametrize(
    "missing", [TASKS_DIR_ENV, "MODEL_URL", "MODEL_NAME", LABEL_ENV]
)
def test_leg_refuses_without_a_required_variable(tmp_path, missing):
    repo = make_repo(tmp_path)
    env = {key: value for key, value in HOST_ENV.items() if key != missing}
    proc = run_script(repo, ["leg"], env)
    assert proc.returncode != 0
    assert missing in proc.stderr
    assert not (repo / "results").exists()


def test_leg_refuses_the_direct_runner_outside_fixture_mode(tmp_path):
    repo = make_repo(tmp_path)
    proc = run_script(repo, ["leg"], {**HOST_ENV, "MEASURE_RUNNER": "local"})
    assert proc.returncode != 0
    assert not (repo / "results").exists()


def test_leg_refuses_a_label_that_is_not_a_label(tmp_path):
    repo = make_repo(tmp_path)
    proc = run_script(repo, ["leg"], {**HOST_ENV, LABEL_ENV: "Not A Label"})
    assert proc.returncode != 0
    assert not (repo / "results").exists()


# -- the hash gate on a copied fixture set ------------------------------


def tampered_set(tmp_path):
    folder = tmp_path / "set"
    shutil.copytree(FIXTURES, folder)
    victim = folder / "t01" / "base" / "src" / "widget.py"
    data = victim.read_bytes()
    victim.write_bytes(data[:-1] + bytes([data[-1] ^ 0x01]))
    return folder


def leg_environment(tasks_dir, legs_dir, label="qwen3.8-27b"):
    return {
        TASKS_DIR_ENV: str(tasks_dir),
        LABEL_ENV: label,
        LEGS_DIR_ENV: str(legs_dir),
        "MODEL_URL": "http://localhost:9/v1",
        "MODEL_KEY": "x",
        "MODEL_NAME": "x",
        "MEASURE_FIXTURES": "1",
        "MEASURE_RUNNER": "local",
        "MEASURE_MODEL": "recorded",
    }


def test_a_byte_changed_fixture_task_makes_the_leg_refuse(tmp_path, capsys):
    environ = leg_environment(tampered_set(tmp_path), tmp_path / "legs")
    assert main(["leg"], environ=environ) == 1
    err = capsys.readouterr().err
    assert "does not match the hash in the manifest" in err
    assert not (tmp_path / "legs" / "qwen3.8-27b.json").exists()


def test_the_untouched_fixture_set_still_runs(tmp_path, capsys):
    legs_dir = tmp_path / "legs"
    environ = leg_environment(FIXTURES, legs_dir)
    assert main(["leg"], environ=environ) == 0
    document = json.loads((legs_dir / "qwen3.8-27b.json").read_text(encoding="utf-8"))
    assert document["finished"] is True
    assert sum(entry["score"] for entry in document["tasks"]) == 2


def test_fixture_mode_uses_the_recorded_model_for_every_required_label(tmp_path):
    """The three labels of the bar must be recorded, or fixture mode cannot run."""
    totals = {}
    for label in ("qwen3.8-27b", "qwen3.6-35b-a3b", "inkling-2-mini"):
        model = RecordedModel.load(label)
        totals[label] = model.served_model()
    assert len(totals) == 3
    legs_dir = tmp_path / "legs"
    for label in totals:
        assert main(["leg"], environ=leg_environment(FIXTURES, legs_dir, label=label)) == 0
    assert sorted(p.name for p in legs_dir.iterdir()) == [
        "inkling-2-mini.json",
        "qwen3.6-35b-a3b.json",
        "qwen3.8-27b.json",
    ]
    out = subprocess.run(
        [sys.executable, "-m", "bench.cli", "rank"],
        cwd=str(ROOT),
        env=base_env(
            MEASURE_FIXTURES="1",
            RESULT_OUT=str(tmp_path / "r.json"),
            LEGS_DIR=str(legs_dir),
            PYTHONPATH=str(ROOT),
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    document = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert document["measured"] == 2 and document["passed"] is True
    assert out.stdout.splitlines()[-1].startswith("measured 2 of 2")


def test_load_task_set_of_the_fixtures_reports_the_recorded_set(tmp_path):
    # a guard for the tests above: the fixture set is the one the recorded model answers
    assert load_task_set(FIXTURES).set_sha256 != ""
