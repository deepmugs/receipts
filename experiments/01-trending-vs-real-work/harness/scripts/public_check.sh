#!/bin/sh
# Guard what this repo would publish. It reports only a path and the name of the
# rule it broke, never the matching text, so running it is safe in a log.
# Skips the build tool's own records under docs/, which quote briefs and plans.
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"

python3 <<'PY'
import fnmatch
import os
import re
import subprocess
import sys

SKIP_PREFIXES = ("docs/plans/", "docs/handoffs/", "docs/reviews/", "docs/wiki/")

# Fixed rules. Each entry names what it found; the matched text is never printed.
RULES = [
    ("IPv4 address", re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")),
    ("home path", re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+|-home-[A-Za-z0-9._-]+")),
    (
        "email-style address",
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9][A-Za-z0-9-]*(?:\.[A-Za-z0-9][A-Za-z0-9-]*)*\.[A-Za-z]{2,}"),
    ),
    (
        "token",
        re.compile(r"(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9_-]{16,})"),
    ),
]


def git_files():
    """Tracked and untracked-but-not-ignored files, or None outside a work tree."""
    try:
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True
        )
    except OSError:
        return None
    if top.returncode != 0:
        return None
    if os.path.realpath(top.stdout.strip()) != os.path.realpath(os.curdir):
        return None
    listed = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard"], capture_output=True, text=True
    )
    if listed.returncode != 0:
        return None
    return [line for line in listed.stdout.splitlines() if line]


def ignore_patterns():
    try:
        with open(".gitignore", encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return []
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


def is_ignored(rel, patterns):
    parts = rel.split("/")
    for pattern in patterns:
        clean = pattern.lstrip("/")
        if not clean:
            continue
        if clean.endswith("/"):
            # A directory pattern hides anything under a folder of that name.
            wanted = clean[:-1]
            if any(fnmatch.fnmatch(part, wanted) for part in parts[:-1]):
                return True
            continue
        if fnmatch.fnmatch(rel, clean) or fnmatch.fnmatch(rel, "*/" + clean):
            return True
        for start in range(len(parts) - 1):
            if fnmatch.fnmatch("/".join(parts[start:]), clean):
                return True
        if fnmatch.fnmatch(parts[-1], clean):
            return True
    return False


def walked_files(patterns):
    found = []
    for dirpath, dirnames, filenames in os.walk("."):
        dirnames[:] = sorted(name for name in dirnames if name != ".git")
        for name in sorted(filenames):
            rel = os.path.relpath(os.path.join(dirpath, name), ".").replace(os.sep, "/")
            if rel.startswith("./"):
                rel = rel[2:]
            if not is_ignored(rel, patterns):
                found.append(rel)
    return found


def bad_name(rel):
    parts = rel.split("/")
    if parts[-1] == ".env":
        return "tracked .env"
    if "__pycache__" in parts or parts[-1].endswith((".pyc", ".pyo")):
        return "tracked compiled file"
    return None


def octets_ok(match):
    return all(int(part) <= 255 for part in match.split("."))


def scan(rel):
    try:
        with open(rel, "rb") as handle:
            data = handle.read()
    except OSError:
        return ["cannot be read"]
    text = data.decode("utf-8", errors="replace")
    hits = []
    for name, pattern in RULES:
        for match in pattern.finditer(text):
            if name == "IPv4 address" and not octets_ok(match.group(0)):
                continue
            hits.append(name)
            break
    return hits


files = git_files()
mode = "git"
if files is None:
    mode = "walk"
    files = walked_files(ignore_patterns())

problems = 0
for rel in files:
    if rel.startswith(SKIP_PREFIXES):
        continue
    for reason in ([bad_name(rel)] if bad_name(rel) else []) + scan(rel):
        print(f"{rel}: {reason}", file=sys.stderr)
        problems += 1

if problems:
    print(f"public check: {problems} problem(s) in {len(files)} files ({mode})", file=sys.stderr)
    raise SystemExit(1)
print(f"public check ok: {len(files)} files ({mode})")
PY
