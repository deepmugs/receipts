"""The shapes the real task set uses, and the one command that checks a set.

The second fixture set (tests/fixtures/tasks-shapes/) is made of the shapes the
published real set has on disk: a build task whose `source` is an object and a fact
task whose `material` is one string holding every `[S<n>]` source. Everything in it
is made up. The first fixture set, tests/fixtures/tasks/, is never touched.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.build import build_prompt  # noqa: E402
from bench.facts import score_answer, split_sources  # noqa: E402
from bench.leg import (  # noqa: E402
    LABEL_ENV,
    LEGS_DIR_ENV,
    TASKS_DIR_ENV,
    LegSettings,
    run_leg,
)
from bench.replay_model import fact_prompt, fixture_api  # noqa: E402
from bench.runners import LocalRunner  # noqa: E402
from bench.taskset import TaskSetError, load_task_set, set_sha256, task_sha256  # noqa: E402
from tests.fake_server import FakeModelServer  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "tasks"
SHAPES = ROOT / "tests" / "fixtures" / "tasks-shapes"
FIRST_SET_HASH = "4b9e71a20f418649909760e32bfad85be06d8c5b339f1df4bcb3edb9a659d7bc"


def shapes_set():
    return load_task_set(SHAPES)


def copy_shapes(target):
    shutil.copytree(SHAPES, target)
    return Path(target)


def fix_hashes(copy):
    """Re-record the hashes so a shape test reaches the shape check."""
    manifest_path = copy / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pairs = []
    for entry in manifest["tasks"]:
        entry["sha256"] = task_sha256(copy / entry["id"])
        pairs.append((entry["id"], entry["sha256"]))
    manifest["set_sha256"] = set_sha256(pairs)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def rewrite_spec(copy, tid, change):
    path = copy / tid / "task.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    change(spec)
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def answer(*entries):
    return json.dumps({"facts": [{"source": s, "fact": f, "kind": k} for s, f, k in entries]})


def full_answer():
    return answer(
        ("S1", "The alpha box served 2,500 requests.", "count"),
        ("S1", "The slowest reply on alpha took 704 milliseconds.", "timing"),
        ("S2", "The beta box served 7,120 requests over 40 seconds.", "count"),
        ("S2", "The beta box kept 6 workers warm.", "count"),
    )


def local_runner(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    return LocalRunner(scratch_dir=str(scratch))


def clock_at(text="2025-12-01T09:00:00"):
    moment = datetime.fromisoformat(text)
    return lambda: moment


# -- the second fixture set -------------------------------------------------


def test_the_shapes_set_loads_with_every_hash_checked():
    loaded = shapes_set()
    assert [task.id for task in loaded.tasks] == ["t01", "t02"]
    assert loaded.counts_by_kind() == {"build": 1, "fact": 1}
    manifest = json.loads((SHAPES / "manifest.json").read_text(encoding="utf-8"))
    assert loaded.set_sha256 == manifest["set_sha256"]


def test_the_build_task_source_is_an_object_and_the_fact_material_is_one_string():
    build_spec = json.loads((SHAPES / "t01" / "task.json").read_text(encoding="utf-8"))
    fact_spec = json.loads((SHAPES / "t02" / "task.json").read_text(encoding="utf-8"))
    assert isinstance(build_spec["source"], dict) and build_spec["source"]
    assert isinstance(fact_spec["material"], str)
    assert "[S1]" in fact_spec["material"] and "[S2]" in fact_spec["material"]


def test_the_loaded_fact_task_carries_a_list_of_blocks():
    task = shapes_set().task("t02")
    assert isinstance(task.spec["material"], list)
    assert all(isinstance(block, str) and block for block in task.spec["material"])
    markers = [block.splitlines()[0].strip() for block in task.spec["material"]]
    assert "[S1] shapes note alpha" in markers
    assert "[S2] shapes note beta" in markers


def test_text_before_the_first_marker_line_stays_a_block_of_its_own():
    task = shapes_set().task("t02")
    on_disk = json.loads((SHAPES / "t02" / "task.json").read_text(encoding="utf-8"))["material"]
    head = on_disk.split("[S1]")[0]
    assert "Nightly shapes note" in head
    assert task.spec["material"][0] == head
    # The scorer ignores a block with no marker line, so it does not add a source.
    assert sorted(split_sources(task.spec["material"])) == ["S1", "S2"]


def test_a_one_byte_change_in_the_shapes_set_is_still_refused(tmp_path):
    copy = copy_shapes(tmp_path / "broken")
    victim = copy / "t02" / "task.json"
    data = bytearray(victim.read_bytes())
    index = data.index(b"alpha")
    data[index] = ord("m") if data[index] != ord("m") else ord("n")
    victim.write_bytes(bytes(data))
    with pytest.raises(TaskSetError) as caught:
        load_task_set(copy)
    assert str(caught.value) == "task t02 does not match the hash in the manifest"


def test_the_first_fixture_set_is_unchanged():
    assert load_task_set(FIXTURES).set_sha256 == FIRST_SET_HASH


# -- a string material equals a list material --------------------------------


def test_a_string_material_gives_the_same_prompt_and_the_same_score_as_a_list():
    task = shapes_set().task("t02")
    as_list = task.spec["material"]
    as_string = "".join(as_list)
    assert isinstance(as_string, str)

    class AsList:
        id, kind = task.id, task.kind
        spec = {"instruction": task.spec["instruction"], "material": as_list}

    class AsString:
        id, kind = task.id, task.kind
        spec = {"instruction": task.spec["instruction"], "material": as_string}

    assert fact_prompt(AsList) == fact_prompt(AsString)
    kept = task.spec["real"]["facts"]
    scored_list = score_answer(full_answer(), as_list, kept)
    scored_string = score_answer(full_answer(), as_string, kept)
    assert scored_list == scored_string
    assert scored_list["score"] == 1
    wrong = answer(("S1", "The alpha box served 2,501 requests.", "count"))
    assert score_answer(wrong, as_list, kept) == score_answer(wrong, as_string, kept)
    assert score_answer(wrong, as_list, kept)["score"] == 0


def test_material_blocks_splits_a_string_and_hands_a_list_back_unchanged():
    from bench.facts import material_blocks

    text = "head line\n[S1] one\nfirst\n[S2] two\nsecond\n"
    assert material_blocks(text) == ["head line\n", "[S1] one\nfirst\n", "[S2] two\nsecond\n"]
    blocks = ["[S1] one\n", "[S2] two\n"]
    assert material_blocks(blocks) is blocks


def test_a_string_material_without_a_marker_line_is_refused(tmp_path):
    copy = copy_shapes(tmp_path / "nomarker")
    rewrite_spec(copy, "t02", lambda spec: spec.__setitem__("material", "only prose, no source\n"))
    fix_hashes(copy)
    with pytest.raises(TaskSetError) as caught:
        load_task_set(copy)
    assert str(caught.value) == "task t02 has no sources in its material"


def test_a_list_material_of_the_old_shape_is_still_accepted(tmp_path):
    copy = copy_shapes(tmp_path / "listmaterial")
    blocks = shapes_set().task("t02").spec["material"]
    rewrite_spec(copy, "t02", lambda spec: spec.__setitem__("material", list(blocks)))
    fix_hashes(copy)
    assert load_task_set(copy).task("t02").spec["material"] == blocks


# -- the source field --------------------------------------------------------


def test_a_source_that_is_a_string_is_still_accepted(tmp_path):
    copy = copy_shapes(tmp_path / "stringsource")
    rewrite_spec(copy, "t01", lambda spec: spec.__setitem__("source", "made up for this repo"))
    fix_hashes(copy)
    assert load_task_set(copy).task("t01").spec["source"] == "made up for this repo"


def test_a_source_that_is_a_number_is_refused(tmp_path):
    copy = copy_shapes(tmp_path / "numbersource")
    rewrite_spec(copy, "t01", lambda spec: spec.__setitem__("source", 7))
    fix_hashes(copy)
    with pytest.raises(TaskSetError) as caught:
        load_task_set(copy)
    assert str(caught.value) == "task t01 has no source"


def test_source_never_reaches_a_prompt(tmp_path):
    loaded = shapes_set()
    build = loaded.task("t01")
    fact = loaded.task("t02")
    build_prompt_text = build_prompt(build)
    fact_prompt_text = fact_prompt(fact)
    values = [str(value) for value in build.spec["source"].values()]
    assert values and all(len(value) >= 8 for value in values)
    for value in values:
        assert value not in build_prompt_text, value
        assert value not in fact_prompt_text, value


def test_nothing_scores_with_the_source_field(tmp_path):
    from bench.facts import score_task

    copy = copy_shapes(tmp_path / "sourcechanged")
    rewrite_spec(
        copy,
        "t01",
        lambda spec: spec.__setitem__("source", {"shelf": "a wholly different note"}),
    )
    fix_hashes(copy)
    task = load_task_set(copy).task("t02")
    assert score_task(task, full_answer())["score"] == 1


# -- measure.sh check --------------------------------------------------------


def measure_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    shutil.copytree(ROOT / "bench", repo / "bench")
    shutil.copytree(ROOT / "scripts", repo / "scripts")
    shutil.copytree(ROOT / "tests" / "fixtures", repo / "tests" / "fixtures")
    return repo


def run_check(repo, env):
    environ = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8"}
    environ.update({key: str(value) for key, value in env.items() if value is not None})
    return subprocess.run(
        ["sh", "scripts/measure.sh", "check"],
        cwd=str(repo),
        env=environ,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_check_names_the_two_kinds_and_the_set_hash_for_each_fixture_set(tmp_path):
    repo = measure_repo(tmp_path)
    proc = run_check(repo, {"MEASURE_FIXTURES": "1"})
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert lines[0] == "build tasks: 1"
    assert lines[1] == "fact tasks: 1"
    assert lines[2] == f"OK {FIRST_SET_HASH}"
    assert lines[3] == "build tasks: 1"
    assert lines[4] == "fact tasks: 1"
    assert lines[5] == f"OK {shapes_set().set_sha256}"


def test_check_loads_one_named_set_by_tasks_dir(tmp_path):
    repo = measure_repo(tmp_path)
    proc = run_check(repo, {"TASKS_DIR": str(repo / "tests" / "fixtures" / "tasks-shapes")})
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines()[-1] == f"OK {shapes_set().set_sha256}"


def test_check_refuses_without_tasks_dir(tmp_path):
    repo = measure_repo(tmp_path)
    proc = run_check(repo, {})
    assert proc.returncode != 0
    assert "TASKS_DIR" in proc.stderr


def test_check_names_only_the_task_id_for_a_numeric_source(tmp_path):
    repo = measure_repo(tmp_path)
    copy = copy_shapes(repo / "tests" / "fixtures" / "broken-set")
    secret_text = json.loads((copy / "t01" / "task.json").read_text(encoding="utf-8"))["title"]
    rewrite_spec(copy, "t01", lambda spec: spec.__setitem__("source", 7))
    fix_hashes(copy)
    proc = run_check(repo, {"TASKS_DIR": str(copy)})
    assert proc.returncode == 1
    assert "task t01 has no source" in proc.stderr
    assert secret_text not in proc.stderr
    assert secret_text not in proc.stdout
    assert "shapes keeper notebook alpha" not in proc.stderr


def test_check_reports_a_hash_break_by_task_id_only(tmp_path):
    repo = measure_repo(tmp_path)
    copy = copy_shapes(repo / "tests" / "fixtures" / "hash-set")
    victim = copy / "t01" / "base" / "src" / "widget.py"
    data = victim.read_bytes()
    victim.write_bytes(data[:-1] + bytes([data[-1] ^ 0x01]))
    title = json.loads((copy / "t01" / "task.json").read_text(encoding="utf-8"))["title"]
    proc = run_check(repo, {"TASKS_DIR": str(copy)})
    assert proc.returncode == 1
    assert "task t01 does not match the hash in the manifest" in proc.stderr
    assert title not in proc.stderr


# -- an offline leg on the second set ---------------------------------------


def test_a_leg_on_the_shapes_set_records_a_score_for_both_tasks(tmp_path):
    with FakeModelServer(model_id="shapes-served-1") as fake:
        right = json.dumps(
            {
                "edits": [
                    {
                        "path": "src/widget.py",
                        "content": open(
                            SHAPES / "t01" / "real" / "src" / "widget.py", encoding="utf-8"
                        ).read(),
                    }
                ]
            }
        )
        fake.queue_completion(right)
        fake.queue_completion(full_answer())
        from bench.api import ApiSettings, ModelApi

        api = ModelApi(
            ApiSettings(base_url=fake.base_url, model="asked", api_key="k")
        )
        legs_dir = tmp_path / "legs"
        document = run_leg(
            LegSettings(
                tasks_dir=str(SHAPES),
                label="shapes-leg",
                legs_dir=str(legs_dir),
                note="offline",
            ),
            api,
            local_runner(tmp_path),
            clock=clock_at(),
            out=io.StringIO(),
            timeout=60,
        )
    assert document["finished"] is True
    assert [entry["id"] for entry in document["tasks"]] == ["t01", "t02"]
    assert sum(entry["score"] for entry in document["tasks"]) == 2
    assert document["set_sha256"] == shapes_set().set_sha256


def test_a_leg_on_the_shapes_set_no_longer_stops_at_no_source(tmp_path, capsys):
    from bench.cli import main

    environ = {
        TASKS_DIR_ENV: str(SHAPES),
        LABEL_ENV: "qwen3.8-27b",
        LEGS_DIR_ENV: str(tmp_path / "legs"),
        "MODEL_URL": "http://localhost:9/v1",
        "MODEL_KEY": "k",
        "MODEL_NAME": "m",
        "MEASURE_FIXTURES": "1",
        "MEASURE_RUNNER": "local",
        "MEASURE_MODEL": "recorded",
    }
    assert main(["leg"], environ=environ) == 0
    err = capsys.readouterr().err
    assert "has no source" not in err
    on_disk = json.loads((tmp_path / "legs" / "qwen3.8-27b.json").read_text(encoding="utf-8"))
    assert on_disk["finished"] is True
    assert [entry["id"] for entry in on_disk["tasks"]] == ["t01", "t02"]
    assert all("score" in entry for entry in on_disk["tasks"])

