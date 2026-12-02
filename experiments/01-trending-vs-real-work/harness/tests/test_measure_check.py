"""`sh scripts/measure.sh check`, and the tool command behind it.

`check` is the one command the owner runs on the real task set before a leg: it loads
the set with every hash checked and prints the counts and `OK <set_sha256>`, or one
plain error that names a task id and none of the task's text. It never needs the
MODEL_* variables and never writes under results/.

Each test runs the real script, or `python3 -m bench.cli check`, in a small copy of
the product (bench/, scripts/ and tests/fixtures/) inside a temporary folder, so
nothing can touch this repo's own results/.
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
from bench.taskset import TaskSetError, load_task_set, set_sha256, task_sha256  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "tasks"
SHAPES = ROOT / "tests" / "fixtures" / "tasks-shapes"
FIRST_SET_HASH = "4b9e71a20f418649909760e32bfad85be06d8c5b339f1df4bcb3edb9a659d7bc"


def base_env(**extra):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8"}
    env.update({key: str(value) for key, value in extra.items() if value is not None})
    return env


def make_repo(tmp_path, folder_name="repo"):
    """A copy of the product in a temporary folder, without git or docs."""
    repo = tmp_path / folder_name
    repo.mkdir(parents=True)
    shutil.copytree(ROOT / "bench", repo / "bench")
    shutil.copytree(ROOT / "scripts", repo / "scripts")
    shutil.copytree(ROOT / "tests" / "fixtures", repo / "tests" / "fixtures")
    return repo


def run_script(repo, args, env):
    return subprocess.run(
        ["sh", "scripts/measure.sh", *args],
        cwd=str(repo),
        env=base_env(**env),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def copy_set(tmp_path, name, source=SHAPES):
    folder = tmp_path / name
    shutil.copytree(source, folder)
    return folder


def fix_hashes(folder):
    """Re-record the hashes so a shape test reaches the shape check."""
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pairs = []
    for entry in manifest["tasks"]:
        entry["sha256"] = task_sha256(folder / entry["id"])
        pairs.append((entry["id"], entry["sha256"]))
    manifest["set_sha256"] = set_sha256(pairs)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def rewrite_spec(folder, tid, change):
    path = folder / tid / "task.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    change(spec)
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


# -- the tool command behind check ------------------------------------------


def test_cli_check_prints_the_counts_and_the_set_hash(capsys):
    assert main(["check", str(SHAPES)], environ={}) == 0
    out = capsys.readouterr().out
    assert out.splitlines() == [
        "build tasks: 1",
        "fact tasks: 1",
        f"OK {load_task_set(SHAPES).set_sha256}",
    ]


def test_cli_check_reads_tasks_dir_when_no_folder_is_named(capsys):
    assert main(["check"], environ={"TASKS_DIR": str(FIXTURES)}) == 0
    assert capsys.readouterr().out.splitlines()[-1] == f"OK {FIRST_SET_HASH}"


def test_cli_check_needs_no_model_variables(capsys):
    environ = {key: value for key, value in os.environ.items() if not key.startswith("MODEL_")}
    environ["TASKS_DIR"] = str(SHAPES)
    assert main(["check"], environ=environ) == 0
    assert capsys.readouterr().out.startswith("build tasks: 1")


def test_cli_check_refuses_without_tasks_dir(capsys):
    assert main(["check"], environ={}) == 1
    assert "TASKS_DIR" in capsys.readouterr().err


def test_cli_check_refuses_a_tasks_dir_that_is_not_a_folder(tmp_path, capsys):
    missing = tmp_path / "nowhere"
    assert main(["check"], environ={"TASKS_DIR": str(missing)}) == 1
    assert "not a folder" in capsys.readouterr().err
    a_file = tmp_path / "a-file"
    a_file.write_text("plain\n", encoding="utf-8")
    assert main(["check", str(a_file)], environ={}) == 1
    assert "not a folder" in capsys.readouterr().err


def test_cli_check_writes_nothing(tmp_path):
    before = sorted(p.name for p in tmp_path.iterdir())
    assert main(["check"], environ={"TASKS_DIR": str(FIXTURES)}) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert not (tmp_path / "results").exists()


def test_cli_check_names_only_the_task_id_for_a_bad_field(tmp_path, capsys):
    folder = copy_set(tmp_path, "numeric-source")
    title = json.loads((folder / "t01" / "task.json").read_text(encoding="utf-8"))["title"]
    rewrite_spec(folder, "t01", lambda spec: spec.__setitem__("source", 7))
    fix_hashes(folder)
    assert main(["check", str(folder)], environ={}) == 1
    err = capsys.readouterr().err
    assert "task t01 has no source" in err
    assert title not in err


def test_cli_check_refuses_a_set_with_no_manifest(tmp_path, capsys):
    folder = copy_set(tmp_path, "no-manifest")
    (folder / "manifest.json").unlink()
    assert main(["check", str(folder)], environ={}) == 1
    assert capsys.readouterr().err == "check: the task set is missing its manifest.json\n"


# -- sh scripts/measure.sh check --------------------------------------------


def test_check_on_the_fixture_sets_prints_both_hashes_and_exits_zero(tmp_path):
    repo = make_repo(tmp_path)
    proc = run_script(repo, ["check"], {"MEASURE_FIXTURES": "1"})
    assert proc.returncode == 0, proc.stderr
    shapes_hash = load_task_set(SHAPES).set_sha256
    assert proc.stdout.splitlines() == [
        "build tasks: 1",
        "fact tasks: 1",
        f"OK {FIRST_SET_HASH}",
        "build tasks: 1",
        "fact tasks: 1",
        f"OK {shapes_hash}",
    ]
    assert not (repo / "results").exists()
    assert sorted(p.name for p in repo.iterdir()) == ["bench", "scripts", "tests"]


def test_check_on_one_named_set_exits_zero(tmp_path):
    repo = make_repo(tmp_path)
    proc = run_script(repo, ["check"], {"TASKS_DIR": str(repo / "tests" / "fixtures" / "tasks")})
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines()[-1] == f"OK {FIRST_SET_HASH}"
    assert not (repo / "results").exists()


def test_check_needs_no_model_variables_from_the_shell(tmp_path):
    """A leg needs MODEL_URL, MODEL_KEY, MODEL_NAME and MODEL_LABEL; check must not."""
    repo = make_repo(tmp_path)
    proc = run_script(repo, ["check"], {"TASKS_DIR": str(repo / "tests" / "fixtures" / "tasks")})
    assert proc.returncode == 0, proc.stderr
    assert "MODEL_" not in proc.stderr


def test_check_takes_a_relative_tasks_dir_under_a_folder_whose_name_holds_a_space(tmp_path):
    """A set copied under a folder named with a space, named by a relative path.

    The owner cd's into their own folder and names the set from there. measure.sh
    cd's into this repo before it runs, so a relative TASKS_DIR has to be resolved
    against the folder the command was run from; a script that resolves it under
    this repo answers `TASKS_DIR is not a folder` and exits 1.
    """
    repo = make_repo(tmp_path)
    home = tmp_path / "my tasks and notes"
    home.mkdir()
    target = home / "the frozen set"
    shutil.copytree(ROOT / "tests" / "fixtures" / "tasks", target)
    proc = subprocess.run(
        ["sh", str(repo / "scripts" / "measure.sh"), "check"],
        cwd=str(home),
        env=base_env(TASKS_DIR="the frozen set"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines() == [
        "build tasks: 1",
        "fact tasks: 1",
        f"OK {FIRST_SET_HASH}",
    ]
    assert not (repo / "results").exists()


def test_check_refuses_without_tasks_dir(tmp_path):
    repo = make_repo(tmp_path)
    proc = run_script(repo, ["check"], {})
    assert proc.returncode == 1
    assert "TASKS_DIR" in proc.stderr
    assert not (repo / "results").exists()


def test_check_refuses_a_tasks_dir_that_is_not_a_folder(tmp_path):
    repo = make_repo(tmp_path)
    proc = run_script(repo, ["check"], {"TASKS_DIR": str(tmp_path / "nowhere")})
    assert proc.returncode == 1
    assert "not a folder" in proc.stderr


def test_check_takes_a_tasks_dir_whose_path_holds_a_space(tmp_path):
    repo = make_repo(tmp_path / "a set with spaces", folder_name="the repo")
    target = repo / "tests" / "fixtures" / "tasks"
    proc = run_script(repo, ["check"], {"TASKS_DIR": str(target)})
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines()[-1] == f"OK {FIRST_SET_HASH}"


def test_check_exits_one_naming_only_the_task_id_for_a_numeric_source(tmp_path):
    repo = make_repo(tmp_path)
    folder = copy_set(repo / "broken", "set")
    title = json.loads((folder / "t01" / "task.json").read_text(encoding="utf-8"))["title"]
    rewrite_spec(folder, "t01", lambda spec: spec.__setitem__("source", 7))
    fix_hashes(folder)
    proc = run_script(repo, ["check"], {"TASKS_DIR": str(folder)})
    assert proc.returncode == 1
    assert "task t01 has no source" in proc.stderr
    assert title not in proc.stderr + proc.stdout
    assert "shapes keeper notebook alpha" not in proc.stderr + proc.stdout
    assert not (repo / "results").exists()


def test_check_exits_one_when_a_hash_breaks(tmp_path):
    repo = make_repo(tmp_path)
    broken = copy_set(repo / "hash-broken", "set")
    victim = broken / "t01" / "base" / "src" / "widget.py"
    data = victim.read_bytes()
    victim.write_bytes(data[:-1] + bytes([data[-1] ^ 0x01]))
    title = json.loads((broken / "t01" / "task.json").read_text(encoding="utf-8"))["title"]
    proc = run_script(repo, ["check"], {"TASKS_DIR": str(broken)})
    assert proc.returncode == 1
    assert "task t01 does not match the hash in the manifest" in proc.stderr
    assert title not in proc.stderr


def test_check_reports_a_missing_manifest_and_prints_nothing_on_stdout(tmp_path):
    """A broken folder must not hide that the caller asked about one set only."""
    repo = make_repo(tmp_path)
    broken = copy_set(repo / "broken-two", "set")
    (broken / "manifest.json").unlink()
    proc = run_script(repo, ["check"], {"TASKS_DIR": str(broken)})
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert "manifest.json" in proc.stderr


def test_check_in_fixture_mode_reports_the_second_set_after_a_failure(tmp_path):
    """A broken fixture set must not hide the other one: a guard for behaviour that
    already worked. The loop keeps going and still exits 1."""
    repo = make_repo(tmp_path)
    first = repo / "tests" / "fixtures" / "tasks"
    victim = first / "t01" / "base" / "src" / "widget.py"
    data = victim.read_bytes()
    victim.write_bytes(data[:-1] + bytes([data[-1] ^ 0x01]))
    proc = run_script(repo, ["check"], {"MEASURE_FIXTURES": "1"})
    assert proc.returncode == 1
    assert "task t01 does not match the hash in the manifest" in proc.stderr
    shapes_hash = load_task_set(SHAPES).set_sha256
    assert proc.stdout.splitlines() == [
        "build tasks: 1",
        "fact tasks: 1",
        f"OK {shapes_hash}",
    ]


# -- the rest of measure.sh is untouched ------------------------------------


def test_the_usage_line_lists_leg_rank_and_check(tmp_path):
    repo = make_repo(tmp_path)
    proc = run_script(repo, ["fly"], {})
    assert proc.returncode == 2
    assert "usage: sh scripts/measure.sh [leg|rank|check]" in proc.stderr


def test_check_is_not_written_as_a_result(tmp_path):
    """check must not be able to write results/result.json, even by name."""
    repo = make_repo(tmp_path)
    proc = run_script(
        repo,
        ["check"],
        {
            "TASKS_DIR": str(repo / "tests" / "fixtures" / "tasks"),
            "RESULT_OUT": str(repo / "results" / "result.json"),
        },
    )
    assert proc.returncode == 0, proc.stderr
    assert not (repo / "results").exists()


# -- the tool usage line ----------------------------------------------------


def test_cli_usage_names_check_too(capsys):
    assert main(["fly"], environ={}) == 2
    assert "leg|rank|check" in capsys.readouterr().err


def test_cli_usage_lists_check_alongside_the_other_commands(capsys):
    """A guard for behaviour that already worked: only the subcommand list grew."""
    assert main([], environ={}) == 2
    assert "leg|rank|check" in capsys.readouterr().err
    with pytest.raises(TaskSetError):
        load_task_set(ROOT / "tests" / "fixtures" / "no-such-set")
    assert set_sha256([]) != task_sha256(FIXTURES / "t01")
