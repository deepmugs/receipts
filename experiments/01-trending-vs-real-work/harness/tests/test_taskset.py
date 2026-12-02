"""Loading the fixture task set and verifying its recorded hashes.

Nothing here prints a task's title or file text: the error messages of the loader
are checked for the words they must not carry, which is how this repo keeps the
real task set's contents out of its logs.
"""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import taskset
from bench.taskset import TaskSetError, file_sha256, load_task_set, set_sha256, task_sha256

FIXTURES = ROOT / "tests" / "fixtures" / "tasks"


def copy_fixtures(target):
    shutil.copytree(FIXTURES, target)
    return Path(target)


def read_manifest():
    return json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))


def touch_one_byte(folder):
    """Change exactly one byte of one file of a copied task, keeping its size."""
    target = folder / "base" / "src" / "widget.py"
    data = bytearray(target.read_bytes())
    index = data.index(b"result = 0")
    data[index] = ord("x") if data[index] != ord("x") else ord("y")
    target.write_bytes(bytes(data))
    return target


# --- layout of the fixture set -------------------------------------------------


def test_fixture_set_follows_the_briefs_layout():
    manifest = read_manifest()
    assert set(manifest) >= {"set_sha256", "rule", "tasks"}
    assert [entry["id"] for entry in manifest["tasks"]] == ["t01", "t02"]
    assert [entry["kind"] for entry in manifest["tasks"]] == ["build", "fact"]
    build = load_task_set(FIXTURES).task("t01")
    fact = load_task_set(FIXTURES).task("t02")
    for field in (
        "title",
        "acceptance",
        "checks",
        "files_planned",
        "tests_given",
        "code_files",
        "deleted_files",
        "real",
        "source",
    ):
        assert field in build.spec, field
    for field in ("rejections_before_accept", "checks_failing_at_start"):
        assert field in build.spec["real"], field
    for field in ("title", "instruction", "material", "real"):
        assert field in fact.spec, field
    assert (build.folder / "base" / "src" / "widget.py").is_file()
    assert (build.folder / "real" / "tests" / "test_widget.py").is_file()


def test_base_code_fails_the_accepted_tests_of_the_build_task(tmp_path):
    build = load_task_set(FIXTURES).task("t01")
    prepared = tmp_path / "prepared"
    shutil.copytree(build.folder / "base", prepared)
    shutil.copy2(build.folder / "real" / "tests" / "test_widget.py", prepared / "tests" / "test_widget.py")
    failed = 0
    for command in build.spec["checks"]:
        result = subprocess.run(
            ["sh", "-c", command], cwd=prepared, capture_output=True, text=True, timeout=120
        )
        if result.returncode != 0:
            failed += 1
    shutil.rmtree(prepared)
    assert failed == build.spec["real"]["checks_failing_at_start"]


def test_fact_task_has_comma_numbers_and_kept_facts():
    fact = load_task_set(FIXTURES).task("t02")
    assert len(fact.spec["real"]["facts"]) >= 2
    sources = [block.splitlines()[0] for block in fact.spec["material"]]
    assert all(line.startswith("[S") for line in sources), sources
    assert any("," in json.dumps(block) for block in fact.spec["material"])
    assert any("," in entry["fact"] for entry in fact.spec["real"]["facts"])


# --- the hash rule -------------------------------------------------------------


def test_manifest_hashes_are_recomputed_and_match():
    manifest = read_manifest()
    lines = []
    for entry in manifest["tasks"]:
        folder = FIXTURES / entry["id"]
        per_file = sorted(
            f"{path.relative_to(folder).as_posix()} {file_sha256(path)}"
            for path in [p for p in folder.rglob("*") if p.is_file()]
        )
        task_hash = hashlib.sha256("\n".join(per_file).encode("utf-8")).hexdigest()
        assert task_hash == entry["sha256"], entry["id"]
        lines.append(f"{entry['id']} {task_hash}")
    set_hash = hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()
    assert set_hash == manifest["set_sha256"]


def test_task_hash_rule_uses_sorted_lines_without_trailing_newline():
    folder = FIXTURES / "t02"
    files = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    assert files == ["task.json"]
    expected = hashlib.sha256(f"task.json {file_sha256(folder / 'task.json')}".encode()).hexdigest()
    assert task_sha256(folder) == expected
    assert set_sha256([("a", "1"), ("b", "2")]) == hashlib.sha256(
        b"a 1\nb 2"
    ).hexdigest()
    assert set_sha256([("b", "2"), ("a", "1")]) == set_sha256([("a", "1"), ("b", "2")])


# --- loading -------------------------------------------------------------------


def test_loading_the_fixture_set_verifies_every_hash():
    loaded = load_task_set(FIXTURES)
    assert loaded.set_sha256 == read_manifest()["set_sha256"]
    assert [task.id for task in loaded.tasks] == ["t01", "t02"]
    assert loaded.counts_by_kind() == {"build": 1, "fact": 1}
    assert loaded.task("t02").kind == "fact"
    with pytest.raises(TaskSetError) as caught:
        loaded.task("t99")
    assert "t99" in str(caught.value)


def test_loading_a_clean_copy_still_passes(tmp_path):
    copy = copy_fixtures(tmp_path / "clean")
    loaded = load_task_set(copy)
    assert len(loaded.tasks) == 2


@pytest.mark.parametrize("which", ["t01", "t02"])
def test_one_changed_byte_names_only_the_task_id(tmp_path, which):
    copy = copy_fixtures(tmp_path / "broken")
    folder = copy / which
    target = folder / "task.json" if which == "t02" else folder / "base" / "src" / "widget.py"
    data = bytearray(target.read_bytes())
    # Flip a letter inside a string, so the file stays valid JSON and only the
    # hash check can notice the change.
    index = data.index(b"nightly") if which == "t02" else data.index(b"result")
    data[index] = ord("m") if data[index] != ord("m") else ord("n")
    target.write_bytes(bytes(data))
    if which == "t02":
        json.loads(target.read_text(encoding="utf-8"))

    with pytest.raises(TaskSetError) as caught:
        load_task_set(copy)
    message = str(caught.value)
    assert message == f"task {which} does not match the hash in the manifest"
    assert which in message
    assert "widget" not in message
    manifest = read_manifest()
    for entry in manifest["tasks"]:
        spec = json.loads((FIXTURES / entry["id"] / "task.json").read_text(encoding="utf-8"))
        assert spec["title"] not in message


def test_changed_byte_in_a_real_file_is_reported_for_its_task(tmp_path):
    copy = copy_fixtures(tmp_path / "broken2")
    touch_one_byte(copy / "t01")
    with pytest.raises(TaskSetError) as caught:
        load_task_set(copy)
    assert str(caught.value) == "task t01 does not match the hash in the manifest"


def test_editing_a_hash_in_the_manifest_is_reported(tmp_path):
    copy = copy_fixtures(tmp_path / "wronghash")
    manifest_path = copy / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["tasks"][0]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(TaskSetError) as caught:
        load_task_set(copy)
    assert str(caught.value) == "task t01 does not match the hash in the manifest"


def test_a_wrong_set_hash_names_no_task(tmp_path):
    copy = copy_fixtures(tmp_path / "wrongset")
    manifest_path = copy / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["set_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(TaskSetError) as caught:
        load_task_set(copy)
    assert str(caught.value) == "the task set does not match the hash in the manifest"


# --- shape of what the manifest promises --------------------------------------


def _rewrite_spec(copy, tid, change):
    path = copy / tid / "task.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    change(spec)
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def _fix_hashes(copy):
    """Re-record the hashes so a shape test reaches the shape check."""
    manifest_path = copy / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pairs = []
    for entry in manifest["tasks"]:
        entry["sha256"] = task_sha256(copy / entry["id"])
        pairs.append((entry["id"], entry["sha256"]))
    manifest["set_sha256"] = set_sha256(pairs)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize(
    "tid,field,words",
    [
        ("t01", "acceptance", "task t01 has no acceptance"),
        ("t01", "checks", "task t01 has no checks"),
        ("t01", "code_files", "task t01 has no code_files"),
        ("t02", "instruction", "task t02 has no instruction"),
        ("t02", "material", "task t02 has no material"),
    ],
)
def test_a_missing_field_is_named_by_field_and_task_id(tmp_path, tid, field, words):
    copy = copy_fixtures(tmp_path / "shape")
    _rewrite_spec(copy, tid, lambda spec: spec.pop(field))
    _fix_hashes(copy)
    with pytest.raises(TaskSetError) as caught:
        load_task_set(copy)
    assert str(caught.value) == words


def test_a_bad_kind_is_rejected(tmp_path):
    copy = copy_fixtures(tmp_path / "kind")
    manifest_path = copy / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["tasks"][1]["kind"] = "guess"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(TaskSetError) as caught:
        load_task_set(copy)
    assert str(caught.value) == "task t02 has a kind that is not build or fact"


def test_a_missing_task_folder_is_rejected(tmp_path):
    copy = copy_fixtures(tmp_path / "missing")
    shutil.rmtree(copy / "t02")
    with pytest.raises(TaskSetError) as caught:
        load_task_set(copy)
    assert str(caught.value) == "task t02 has no folder in the task set"


def test_a_manifest_that_is_not_json_is_rejected(tmp_path):
    copy = copy_fixtures(tmp_path / "badjson")
    (copy / "manifest.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(TaskSetError) as caught:
        load_task_set(copy)
    assert "not valid JSON" in str(caught.value)
    assert "json" in str(caught.value).lower()


def test_a_fact_entry_that_is_not_source_fact_kind_is_rejected(tmp_path):
    copy = copy_fixtures(tmp_path / "badfact")
    _rewrite_spec(copy, "t02", lambda spec: spec["real"]["facts"].append({"source": "S1"}))
    _fix_hashes(copy)
    with pytest.raises(TaskSetError) as caught:
        load_task_set(copy)
    assert str(caught.value) == "task t02 has a fact that is not source, fact and kind"
