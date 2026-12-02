"""The public check guards what this repo would publish.

Every violating string is built at run time, so the tracked files of this repo
hold no address, path, address-like word or token to find, and the script is
always run against a temporary copy. Nothing here plants a real value.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "results", ".venv")


def ip_text(second=0):
    return ".".join(str(n) for n in (203, second, 113, 1))


def home_path(kind="home"):
    return "/" + kind + "/" + "someone"


def home_dash():
    return "-" + "home" + "-" + "someone"


def email_text():
    return "someone" + "@" + "example" + "." + "com"


def token_text(prefix="sk-"):
    return prefix + "A" * 20


def copy_repo(dest):
    shutil.copytree(ROOT, dest, ignore=IGNORE)
    return Path(dest)


def run_check(cwd):
    return subprocess.run(
        ["sh", "scripts/public_check.sh"], cwd=cwd, capture_output=True, text=True, timeout=120
    )


VIOLATIONS = [
    ("address", lambda: f"value = {ip_text()}\n", "IPv4 address"),
    ("home", lambda: f"path = {home_path('home')}/proj\n", "home path"),
    ("users", lambda: f"path = {home_path('Users')}/proj\n", "home path"),
    ("dashhome", lambda: f"path = {home_dash()}/proj\n", "home path"),
    ("mail", lambda: f"contact = {email_text()}\n", "email-style address"),
    ("secret", lambda: f"key = {token_text('sk-')}\n", "token"),
    ("github", lambda: f"key = {token_text('ghp_')}\n", "token"),
    ("dashed-secret", lambda: f"key = {token_text('sk-' + 'proj-')}\n", "token"),
    ("dashed-provider", lambda: f"key = {token_text('sk-' + 'ant-api03-')}\n", "token"),
    ("dashed-github", lambda: f"key = {token_text('ghp_' + 'a-')}\n", "token"),
]


def test_a_long_hyphenated_word_containing_the_prefix_is_not_a_token(tmp_path):
    copy = copy_repo(tmp_path / "hyphen")
    word = "risk-" + "assessment-framework-alpha-beta"
    (copy / "prose.md").write_text(f"# {word}\n\nThe {word} plan held.\n", encoding="utf-8")
    result = run_check(copy)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name,build,word", VIOLATIONS, ids=[v[0] for v in VIOLATIONS])
def test_a_planted_violation_makes_the_check_fail(tmp_path, name, build, word):
    copy = copy_repo(tmp_path / name)
    (copy / "planted.py").write_text(build(), encoding="utf-8")
    result = run_check(copy)
    assert result.returncode != 0
    assert "planted.py" in result.stderr
    assert word in result.stderr
    # The script never repeats the text it found.
    assert build().strip() not in result.stderr


def test_the_untouched_copy_passes(tmp_path):
    copy = copy_repo(tmp_path / "clean")
    result = run_check(copy)
    assert result.returncode == 0, result.stderr
    assert "public check ok" in result.stdout


# Decorators sit at the start of a line, so they have no local part: an email
# needs one. The lines are joined at run time so this file itself stays clean.
DECORATED = "\n".join(
    [
        "import pytest",
        "",
        "",
        "@pytest.fixture",
        "def thing():",
        "    return 1",
        "",
        "",
        "@pytest.mark.parametrize",
        "def test_thing(thing):",
        "    assert thing",
        "",
    ]
)


def test_a_decorator_does_not_trip_the_token_or_email_rule(tmp_path):
    copy = copy_repo(tmp_path / "decorator")
    (copy / "clean_fixture.py").write_text(DECORATED, encoding="utf-8")
    result = run_check(copy)
    assert result.returncode == 0, result.stderr


def test_a_decimal_number_in_the_repo_does_not_look_like_an_address(tmp_path):
    copy = copy_repo(tmp_path / "numbers")
    (copy / "numbers.py").write_text("VERSION = \"1.2.3\"\nRATE = 3.14\n", encoding="utf-8")
    result = run_check(copy)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("folder", ["docs/plans", "docs/handoffs", "docs/reviews", "docs/wiki"])
def test_the_records_folders_are_skipped(tmp_path, folder):
    copy = copy_repo(tmp_path / "skip")
    target = copy / folder
    target.mkdir(parents=True, exist_ok=True)
    (target / "record.md").write_text(f"seen {ip_text(9)} {home_path('home')}\n", encoding="utf-8")
    result = run_check(copy)
    assert result.returncode == 0, result.stderr


def test_records_outside_those_folders_are_still_checked(tmp_path):
    copy = copy_repo(tmp_path / "notskip")
    docs = copy / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "loose.md").write_text(f"seen {ip_text(9)}\n", encoding="utf-8")
    result = run_check(copy)
    assert result.returncode != 0
    assert "docs/loose.md" in result.stderr


# --- which files it looks at --------------------------------------------------


def test_gitignore_lists_the_cache_and_env_files():
    lines = [line.strip() for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
    assert ".pytest_cache/" in lines
    assert ".env" in lines
    assert "__pycache__/" in lines


def test_running_the_tests_first_does_not_make_the_check_fail(tmp_path):
    copy = copy_repo(tmp_path / "aftertests")
    tests = subprocess.run(
        ["python3", "-m", "pytest", "-q", "tests/test_facts.py"],
        cwd=copy,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert tests.returncode == 0, tests.stdout + tests.stderr
    assert (copy / ".pytest_cache").exists()
    # Bytecode caches too, in case the runner keeps them out of the tree.
    subprocess.run(["python3", "-m", "compileall", "-q", "bench"], cwd=copy, capture_output=True, timeout=120)
    cache = copy / "bench" / "__pycache__"
    if not cache.exists():
        cache.mkdir(parents=True)
        (cache / "facts.cpython-312.pyc").write_bytes(b"stale bytecode")
    assert any(cache.iterdir())
    result = run_check(copy)
    assert result.returncode == 0, result.stderr
    assert "__pycache__" not in result.stderr


def test_a_plain_folder_is_walked_without_git(tmp_path):
    copy = copy_repo(tmp_path / "nogit")
    assert not (copy / ".git").exists()
    result = run_check(copy)
    assert result.returncode == 0, result.stderr
    assert "(walk)" in result.stdout


def _git(copy, *args):
    return subprocess.run(["git", *args], cwd=copy, capture_output=True, text=True, timeout=120)


def test_a_tracked_env_file_is_reported_in_a_git_repo(tmp_path):
    copy = copy_repo(tmp_path / "env")
    assert _git(copy, "init", "-q").returncode == 0
    (copy / ".env").write_text("KEY=value\n", encoding="utf-8")
    assert _git(copy, "add", "-f", ".env").returncode == 0
    result = run_check(copy)
    assert result.returncode != 0
    assert ".env" in result.stderr
    assert "tracked .env" in result.stderr
    assert "(git)" in result.stderr  # the summary line names which mode ran


def test_an_untracked_env_file_stays_hidden_by_the_ignore_file(tmp_path):
    copy = copy_repo(tmp_path / "envfree")
    assert _git(copy, "init", "-q").returncode == 0
    (copy / ".env").write_text("KEY=value\n", encoding="utf-8")
    result = run_check(copy)
    assert result.returncode == 0, result.stderr


def test_a_tracked_compiled_file_is_reported_in_a_git_repo(tmp_path):
    copy = copy_repo(tmp_path / "pyc")
    assert _git(copy, "init", "-q").returncode == 0
    cache = copy / "bench" / "__pycache__"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "facts.cpython-312.pyc").write_bytes(b"not really bytecode")
    assert _git(copy, "add", "-f", "bench/__pycache__/facts.cpython-312.pyc").returncode == 0
    result = run_check(copy)
    assert result.returncode != 0
    assert "tracked compiled file" in result.stderr


def test_untracked_compiled_files_stay_hidden_by_the_ignore_file(tmp_path):
    copy = copy_repo(tmp_path / "pycfree")
    assert _git(copy, "init", "-q").returncode == 0
    cache = copy / "bench" / "__pycache__"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "facts.cpython-312.pyc").write_bytes(b"not really bytecode")
    result = run_check(copy)
    assert result.returncode == 0, result.stderr


def test_the_script_uses_the_recorded_git_command(tmp_path):
    script = (ROOT / "scripts" / "public_check.sh").read_text(encoding="utf-8")
    assert "ls-files" in script
    assert "--exclude-standard" in script
    for folder in ("docs/plans/", "docs/handoffs/", "docs/reviews/", "docs/wiki/"):
        assert folder in script


def test_results_are_still_scanned_for_leaks(tmp_path):
    """Legs and results are published, so the check must look inside them."""
    copy = copy_repo(tmp_path / "leak")
    legs = copy / "results" / "legs"
    legs.mkdir(parents=True)
    (legs / "one.json").write_text(
        json.dumps({"label": "a", "note": ip_text(7)}) + "\n", encoding="utf-8"
    )
    result = run_check(copy)
    assert result.returncode != 0
    assert "results/legs/one.json" in result.stderr
    assert "IPv4 address" in result.stderr


def test_the_ignore_file_keeps_results_visible_to_the_check():
    lines = [line.strip() for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
    assert "results/" not in lines
    assert "results/.final/" in lines


def test_the_fixture_set_holds_no_private_shape():
    """The fixtures are made up, so no rule may fire on them, nor on the repo."""
    manifest = json.loads((ROOT / "tests" / "fixtures" / "tasks" / "manifest.json").read_text())
    assert [entry["id"] for entry in manifest["tasks"]] == ["t01", "t02"]
    assert all(not os.path.isabs(entry["sha256"]) for entry in manifest["tasks"])
    result = run_check(ROOT)
    assert result.returncode == 0, result.stderr
