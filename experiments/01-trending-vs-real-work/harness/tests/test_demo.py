"""scripts/demo.sh and README.md: the hand-off the owner reads and runs.

The demo runs in a small copy of the product (bench/, scripts/, tests/fixtures/, the
demo script and the README) inside a temporary folder, so it cannot touch this repo's
own files and the run is the same one the checks run. There is no server and no
docker here, so the demo can only work through fixture mode.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEMO = ROOT / "scripts" / "demo.sh"
README = ROOT / "README.md"
BAR_TEXT = "2 of 2 real-use calls reproduced, on 20 real tasks"
WEEK_LINE_RE = re.compile(
    r"^Week of .+ · Bar: 2 of 2 real-use calls reproduced, on 20 real tasks"
    r" · Result: pending$"
)
SECTIONS = ("Why", "How to run it", "Result", "What broke", "Posts")
METHOD_OPEN = "frozen before this build started (set sha256 7c9449df556e"
METHOD_TAIL = (
    "t19 and t20 by Flash-Next, so those tasks lean towards the model that wrote them."
)


def make_repo(tmp_path):
    """A copy of the product in a temporary folder, without git or docs."""
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    shutil.copytree(ROOT / "bench", repo / "bench")
    shutil.copytree(ROOT / "scripts", repo / "scripts")
    shutil.copytree(ROOT / "tests" / "fixtures", repo / "tests" / "fixtures")
    shutil.copy2(ROOT / "README.md", repo / "README.md")
    return repo


def run_demo(repo):
    return subprocess.run(
        ["sh", "scripts/demo.sh"],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_demo_runs_end_to_end_and_prints_the_number_last(tmp_path):
    repo = make_repo(tmp_path)
    done = run_demo(repo)
    assert done.returncode == 0, done.stderr
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    assert "2 of 2" in lines[-1], lines[-1]
    assert lines[-1].startswith("MEASURED:"), lines[-1]


def test_demo_shows_each_leg_progress_by_task_id_and_the_table(tmp_path):
    repo = make_repo(tmp_path)
    done = run_demo(repo)
    assert done.returncode == 0, done.stderr
    out = done.stdout
    # progress lines name tasks by id and kind only, for every leg
    assert out.count("t01 build start") >= 3
    assert out.count("t02 fact done") >= 3
    for label in ("qwen3.8-27b", "qwen3.6-35b-a3b", "inkling-2-mini"):
        assert label in out
    # the rank table: a header row and a total row per leg
    assert "total" in out
    assert "measured 2 of 2" in out


def test_demo_removes_its_scratch_files(tmp_path):
    repo = make_repo(tmp_path)
    done = run_demo(repo)
    assert done.returncode == 0, done.stderr
    left = sorted(p.name for p in repo.iterdir())
    assert left == ["README.md", "bench", "scripts", "tests"], left
    assert not (repo / "results").exists()
    assert not (repo / "results" / "legs").exists()


def test_demo_is_fast(tmp_path):
    repo = make_repo(tmp_path)
    done = run_demo(repo)
    assert done.returncode == 0, done.stderr  # subprocess timeout would have raised


def test_demo_needs_no_server_and_ignores_tasks_dir(tmp_path):
    repo = make_repo(tmp_path)
    env = {"TASKS_DIR": str(repo / "does-not-exist"), "PATH": "/usr/bin:/bin"}
    done = subprocess.run(
        ["sh", "scripts/demo.sh"], cwd=repo, capture_output=True, text=True, timeout=120, env=env
    )
    assert done.returncode == 0, done.stderr
    assert "2 of 2" in done.stdout.splitlines()[-1]


def _readme_text():
    return README.read_text(encoding="utf-8")


def test_readme_title_and_week_line_come_first():
    lines = _readme_text().splitlines()
    assert lines[0].startswith("# Build 01: ")
    assert WEEK_LINE_RE.match(lines[2]), lines[2]
    assert "pending" in lines[2]


def test_readme_sections_are_all_there_in_order():
    headings = [line for line in _readme_text().splitlines() if line.startswith("## ")]
    assert headings == [f"## {name}" for name in SECTIONS], headings


def test_readme_how_to_run_it_covers_every_command_and_variable():
    text = _readme_text()
    body = text.split("## How to run it", 1)[1].split("\n## ", 1)[0]
    for name in (
        "TASKS_DIR",
        "MODEL_URL",
        "MODEL_KEY",
        "MODEL_NAME",
        "MODEL_LABEL=qwen3.8-27b",
        "MODEL_LABEL=qwen3.6-35b-a3b",
        "MODEL_LABEL=inkling-2-mini",
        "MODEL_NOTE",
        "MODEL_EXTRA",
        "NO_NEW_AFTER",
        "bench-runner",
        "sh scripts/measure.sh rank",
        "python3 -m pytest -q",
        "sh scripts/demo.sh",
        "sh scripts/public_check.sh",
        "Python 3.12",
        "pytest",
    ):
        assert name in body, name
    assert BAR_TEXT in text


def test_readme_carries_the_method_paragraph_in_the_briefs_words():
    text = _readme_text()
    # the set hash line must be greppable as one line, without a wrap in it
    assert METHOD_OPEN in text
    # the words that must stay as written, however the lines are wrapped
    flat = " ".join(text.split())
    assert " ".join(METHOD_TAIL.split()) in flat
    for phrase in (
        "16 are coding tasks from my own past builds",
        "has 3 attempts to make every check pass",
        "4 are extraction tasks from my own nightly fact sheet",
        "The builds where I made the two real calls were left out",
        "t06 to t16 come from builds made with Qwen3.8-27B",
    ):
        assert phrase in flat, phrase


def test_readme_says_extra_legs_do_not_count_towards_the_bar():
    assert (
        "Extra models are shown for comparison only and do not count towards the bar."
        in _readme_text()
    )


def test_readme_names_no_task_titles_paths_or_host_details():
    text = _readme_text()
    for name in ("MODEL_LABEL", "TASKS_DIR"):
        assert name in text
    # no manifest rule text, no real task titles or paths, no hosts
    for banned in ("/home/", "/Users/", "@[", "sk-"):  # never quote private text
        assert banned not in text, banned
    assert not re.search(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])", text)
    assert "bench-runner" in text  # the image name is allowed; hosts are not


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
