"""Load and verify a frozen task set.

A task set is a read-only folder given as TASKS_DIR. This module only reads it:
it never writes to, copies from or quotes it. Error messages name a task by its
id only, never by title, file name or file content, because the real set comes
from a product that must not be named in public.

Hash rule, the same one the freezing tool used:
- a task's sha256 hashes the sorted lines `<path relative to the task folder>
  <sha256 of the file>`, joined with newlines and no trailing newline;
- the set's sha256 hashes the sorted lines `<id> <task sha256>`, the same way.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from bench.facts import has_marker, material_blocks

KINDS = ("build", "fact")
CHUNK = 65536

BUILD_REQUIRED = {
    "title": str,
    "acceptance": list,
    "checks": list,
    "files_planned": list,
    "tests_given": list,
    "code_files": list,
    "deleted_files": list,
    "real": dict,
    # where the task came from: a plain line or an object. Nothing prompts or
    # scores with it; any other type is refused.
    "source": (str, dict),
}
FACT_REQUIRED = {
    "title": str,
    "instruction": str,
    "material": (list, str),
    "real": dict,
}
BUILD_LIST_FIELDS = (
    "acceptance",
    "checks",
    "files_planned",
    "tests_given",
    "code_files",
    "deleted_files",
)
BUILD_REAL_FIELDS = ("rejections_before_accept", "checks_failing_at_start")
FACT_REAL_FIELDS = ("facts",)
FACT_ENTRY_FIELDS = ("source", "fact", "kind")


class TaskSetError(Exception):
    """The task set does not match what its manifest says."""


def file_sha256(path):
    """sha256 of one file, hex, reading it in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(CHUNK)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _digest(lines):
    """sha256 of the sorted lines joined with newlines, with no trailing newline."""
    return hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()


def task_sha256(task_dir):
    """Hash every file under a task folder, following the rule above."""
    root = Path(task_dir)
    lines = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            rel = full.relative_to(root).as_posix()
            lines.append(f"{rel} {file_sha256(full)}")
    return _digest(lines)


def set_sha256(pairs):
    """Hash (id, task sha256) pairs of a whole set, following the rule above."""
    return _digest([f"{tid} {sha}" for tid, sha in pairs])


class Task:
    """One task of the set: its id, kind, folder and parsed task.json."""

    def __init__(self, tid, kind, folder, spec, recorded):
        self.id = tid
        self.kind = kind
        self.folder = Path(folder)
        self.spec = spec
        self.recorded = recorded

    @property
    def title(self):
        return self.spec["title"]

    @property
    def real(self):
        return self.spec["real"]

    def path_in(self, rel):
        """A path inside the task folder, refusing anything outside it."""
        candidate = (self.folder / rel).resolve()
        root = self.folder.resolve()
        if root != candidate and root not in candidate.parents:
            raise TaskSetError(f"task {self.id} asks for a path outside its folder")
        return candidate


class TaskSet:
    """A loaded set: the folder, its set hash and its tasks by id."""

    def __init__(self, root, recorded_set, tasks):
        self.root = Path(root)
        self.set_sha256 = recorded_set
        self.tasks = list(tasks)
        self._by_id = {task.id: task for task in self.tasks}

    def task(self, tid):
        try:
            return self._by_id[tid]
        except KeyError:
            raise TaskSetError(f"no task {tid} in the task set") from None

    def counts_by_kind(self):
        return {kind: sum(1 for t in self.tasks if t.kind == kind) for kind in KINDS}


def _read_json(path, what):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        raise TaskSetError(f"{what} is missing its {Path(path).name}") from None
    except OSError:
        raise TaskSetError(f"{what} cannot be read") from None
    except ValueError:
        raise TaskSetError(f"{what} has a {Path(path).name} that is not valid JSON") from None


def _check_spec(tid, kind, spec):
    """Shape checks only. Nothing here reports the task's own words."""
    if not isinstance(spec, dict):
        raise TaskSetError(f"task {tid} has no task object")
    required = BUILD_REQUIRED if kind == "build" else FACT_REQUIRED
    for field, want in required.items():
        if not isinstance(spec.get(field), want):
            raise TaskSetError(f"task {tid} has no {field}")
    if kind == "build":
        if not spec["checks"]:
            raise TaskSetError(f"task {tid} has no checks")
        for field in BUILD_LIST_FIELDS:
            for item in spec[field]:
                if not isinstance(item, str) or not item:
                    raise TaskSetError(f"task {tid} has an empty entry in {field}")
        real_fields = BUILD_REAL_FIELDS
    else:
        for block in material_blocks(spec["material"]):
            if not isinstance(block, str) or not block:
                raise TaskSetError(f"task {tid} has a material entry that is not text")
        if not isinstance(spec["real"]["facts"], list):
            raise TaskSetError(f"task {tid} has no facts in its recorded result")
        for entry in spec["real"]["facts"]:
            if not isinstance(entry, dict) or not all(
                isinstance(entry.get(key), str) and entry.get(key)
                for key in FACT_ENTRY_FIELDS
            ):
                raise TaskSetError(f"task {tid} has a fact that is not source, fact and kind")
        if isinstance(spec["material"], str) and not has_marker(spec["material"]):
            raise TaskSetError(f"task {tid} has no sources in its material")
        real_fields = FACT_REAL_FIELDS
    for field in real_fields:
        if field not in spec["real"]:
            raise TaskSetError(f"task {tid} has no {field} in its recorded result")


def _verify(tasks, recorded_set):
    """Recompute every hash. The first mismatch names only the task id."""
    pairs = []
    for task in tasks:
        actual = task_sha256(task.folder)
        if actual != task.recorded:
            raise TaskSetError(f"task {task.id} does not match the hash in the manifest")
        pairs.append((task.id, actual))
    if set_sha256(pairs) != recorded_set:
        raise TaskSetError("the task set does not match the hash in the manifest")


def load_task_set(root, verify=True):
    """Load a task set folder and, by default, check every recorded hash."""
    root = Path(root)
    manifest = _read_json(root / "manifest.json", "the task set")
    for field in ("set_sha256", "rule", "tasks"):
        if field not in manifest:
            raise TaskSetError(f"the task set manifest has no {field}")
    entries = manifest["tasks"]
    if not isinstance(entries, list) or not entries:
        raise TaskSetError("the task set manifest has no tasks")
    tasks = []
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise TaskSetError("a manifest task entry is not an object")
        tid = entry.get("id")
        kind = entry.get("kind")
        recorded = entry.get("sha256")
        if not isinstance(tid, str) or not tid:
            raise TaskSetError("a manifest task entry has no id")
        if tid in seen:
            raise TaskSetError(f"task {tid} is listed twice in the manifest")
        seen.add(tid)
        if kind not in KINDS:
            raise TaskSetError(f"task {tid} has a kind that is not build or fact")
        if not isinstance(recorded, str) or not recorded:
            raise TaskSetError(f"task {tid} has no hash in the manifest")
        folder = root / tid
        if not folder.is_dir():
            raise TaskSetError(f"task {tid} has no folder in the task set")
        spec = _read_json(folder / "task.json", f"task {tid}")
        _check_spec(tid, kind, spec)
        if kind == "fact":
            # One split, once, when the set loads: the fact prompt and the scorer
            # always see the same list of blocks.
            spec["material"] = material_blocks(spec["material"])
        tasks.append(Task(tid, kind, folder, spec, recorded))
    if verify:
        _verify(tasks, manifest["set_sha256"])
    return TaskSet(root, manifest["set_sha256"], tasks)
