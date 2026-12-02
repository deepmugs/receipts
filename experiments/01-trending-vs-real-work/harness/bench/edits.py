"""Parse and apply the edit format the build-task prompt asks a model for.

An answer is JSON with one key, `edits`, holding a list of file edits. Each edit
names a path relative to the project root and is either:

- `{"path": ..., "content": ...}`: the file's whole new text; or
- `{"path": ..., "replacements": [{"old": ..., "new": ...}, ...]}`:
  search-and-replace blocks. Each `old` text must appear exactly once in the
  file as it stands at that point, or the whole attempt fails with the reason.

A path that leaves the project folder also fails the attempt. Edits to files the
task lists as given tests are recorded and later thrown away by the workspace.

Nothing here quotes task content: an EditFailure carries only a path and a fixed
reason shape, and the path is a task path, which the caller decides is safe to
put into a prompt (code_files and tests_given paths are).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

MAX_EDITS = 100


class EditFormatError(Exception):
    """The answer is not a usable list of edits; nothing is applied."""


@dataclass
class Edit:
    """One file edit: whole new text, or search-and-replace blocks."""

    path: str
    content: str | None = None
    replacements: list = field(default_factory=list)

    @property
    def is_full(self):
        return self.content is not None

    def __post_init__(self):
        if not self.path or not isinstance(self.path, str):
            raise EditFormatError("an edit has no path")
        if (self.content is None) == (not self.replacements):
            raise EditFormatError("an edit must give either whole content or replacements")
        if self.content is not None and not isinstance(self.content, str):
            raise EditFormatError("edit content is not text")
        if not isinstance(self.replacements, list):
            raise EditFormatError("edit replacements are not a list")
        for block in self.replacements:
            if not isinstance(block, dict):
                raise EditFormatError("a replacement block is not an object")
            if not isinstance(block.get("old"), str) or not isinstance(block.get("new"), str):
                raise EditFormatError("a replacement block needs text old and new")
            if not block["old"]:
                raise EditFormatError("a replacement block has empty old text")


def inside_project(root, rel):
    """Resolve a project-relative path, or None when it leaves the folder."""
    root = Path(root).resolve()
    candidate = (root / rel).resolve()
    if candidate == root:
        return None
    if root not in candidate.parents:
        return None
    return candidate


@dataclass
class EditFailure:
    """Why an attempt's edits were thrown away, and the path involved."""

    path: str
    reason: str


@dataclass
class ApplyResult:
    """Outcome of applying an answer's edits to a workspace folder."""

    ok: bool
    failure: EditFailure | None = None
    edited_paths: list = field(default_factory=list)
    test_edit_paths: list = field(default_factory=list)


def parse_edits(answer_text):
    """Turn an answer string into a list of Edit objects."""
    try:
        data = json.loads(answer_text)
    except ValueError:
        raise EditFormatError("the answer is not valid JSON") from None
    if isinstance(data, dict):
        items = data.get("edits")
    else:
        items = data
    if not isinstance(items, list):
        raise EditFormatError("the answer has no edits list")
    if len(items) > MAX_EDITS:
        raise EditFormatError("the answer gives too many edits")
    edits = []
    for item in items:
        if not isinstance(item, dict):
            raise EditFormatError("an edit is not an object")
        path = item.get("path")
        if not isinstance(path, str) or not path:
            raise EditFormatError("an edit has no path")
        edits.append(
            Edit(
                path=path,
                content=item.get("content"),
                replacements=item.get("replacements") or [],
            )
        )
    return edits


def _read(path):
    """The file's text, or None when it cannot be read as a text file."""
    try:
        with open(path, encoding="utf-8", errors="surrogateescape") as handle:
            return handle.read()
    except OSError:
        return None


def apply_edits(workspace, edits, given_tests=()):
    """Apply edits to a workspace copy. All or nothing on the first failure.

    Returns an ApplyResult. `test_edit_paths` lists the given-test paths any edit
    touched; the caller throws those edits away by copying the recorded tests back.
    """
    workspace = Path(workspace)
    given = set(given_tests)
    result = ApplyResult(ok=True)
    planned = []
    for edit in edits:
        target = inside_project(workspace, edit.path)
        if target is None:
            return ApplyResult(ok=False, failure=EditFailure(edit.path, "the path is outside the project"))
        if edit.path in given:
            result.test_edit_paths.append(edit.path)
        planned.append((edit, target))
    written = {}
    applied = []
    for edit, target in planned:
        if edit.is_full:
            applied.append((target, edit.content))
            continue
        text = written.get(edit.path)
        if text is None:
            text = _read(target)
            if text is None:
                return ApplyResult(
                    ok=False,
                    failure=EditFailure(edit.path, "the file is not there to replace text in"),
                )
        for block in edit.replacements:
            hits = text.count(block["old"])
            if hits != 1:
                if hits == 0:
                    reason = "the search text is not in the file"
                else:
                    reason = f"the search text appears {hits} times, not exactly once"
                return ApplyResult(ok=False, failure=EditFailure(edit.path, reason))
            text = text.replace(block["old"], block["new"], 1)
        applied.append((target, text))
        written[edit.path] = text
    for target, text in applied:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8", errors="surrogateescape") as handle:
            handle.write(text)
    result.edited_paths = [edit.path for edit, _ in planned]
    return result
