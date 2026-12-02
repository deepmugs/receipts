"""Legs: hash gate, resume, NO_NEW_AFTER, the leg file and what it may name.

Every leg here runs on the fixture task set and the recorded fake model in
tests/fixtures/model/, so the same code path a real leg uses is exercised without a
server. The three recorded labels must give totals 2, 0 and 0.
"""

from __future__ import annotations

import io
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.build import replay_build_task  # noqa: E402
from bench.api import ApiSettings, ModelApi, ModelConfigError  # noqa: E402
from bench.leg import (  # noqa: E402
    LABEL_ENV,
    LEGS_DIR_ENV,
    NO_NEW_AFTER_ENV,
    TASKS_DIR_ENV,
    LegError,
    LegSettings,
    parse_clock_time,
    run_leg,
)
from bench.cli import main  # noqa: E402
from bench.replay_model import RecordedModel, fixture_api  # noqa: E402
from bench.runners import LocalRunner  # noqa: E402
from bench.taskset import load_task_set  # noqa: E402
from tests.fake_server import FakeModelServer  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "tasks"
MODEL_FIXTURES = ROOT / "tests" / "fixtures" / "model"
TOTALS = {"qwen3.8-27b": 2, "qwen3.6-35b-a3b": 0, "inkling-2-mini": 0}


def clock_at(text="2025-12-01T09:00:00"):
    moment = datetime.fromisoformat(text)
    return lambda: moment


def local_runner(tmp_path):
    """A direct check runner with its scratch folder made ready."""
    scratch = tmp_path / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    return LocalRunner(scratch_dir=str(scratch))


def make_settings(tmp_path, label, legs_dir=None, no_new_after=None, note="vllm 0.6.3"):
    legs_dir = Path(legs_dir) if legs_dir is not None else tmp_path / "legs"
    return LegSettings(
        tasks_dir=str(FIXTURES),
        label=label,
        legs_dir=str(legs_dir),
        note=note,
        no_new_after=parse_clock_time(no_new_after),
    )


def run(tmp_path, label, **kwargs):
    out = io.StringIO()
    document = run_leg(
        make_settings(tmp_path, label, **kwargs),
        fixture_api(label),
        local_runner(tmp_path),
        clock=clock_at(),
        out=out,
        timeout=60,
    )
    return document, out.getvalue()


def leg_file(tmp_path, label, legs_dir=None):
    legs_dir = Path(legs_dir) if legs_dir is not None else tmp_path / "legs"
    with open(legs_dir / f"{label}.json", encoding="utf-8") as handle:
        return json.load(handle)


# -- the recorded fake model ---------------------------------------------


EXPECT_ATTEMPTS = {
    # one failed answer, then the accepted change
    "qwen3.8-27b": {"t01": 2, "t02": 1},
    # search blocks that never apply, so all three attempts are used
    "qwen3.6-35b-a3b": {"t01": 3, "t02": 1},
    # only edits the given test, all three attempts
    "inkling-2-mini": {"t01": 3, "t02": 1},
}


@pytest.mark.parametrize("label,total", sorted(TOTALS.items()))
def test_recorded_fixture_legs_give_the_named_totals(tmp_path, label, total):
    document, _out = run(tmp_path, label)
    assert sum(entry["score"] for entry in document["tasks"]) == total
    assert document["finished"] is True
    by_id = {entry["id"]: entry for entry in document["tasks"]}
    assert {tid: by_id[tid]["attempts"] for tid in by_id} == EXPECT_ATTEMPTS[label]
    assert by_id["t01"]["kind"] == "build" and by_id["t02"]["kind"] == "fact"


def test_the_recorder_answers_like_the_real_api():
    model = RecordedModel.load("qwen3.8-27b")
    text, usage = model.ask("Task t01: made up", 1)
    assert json.loads(text)["edits"][0]["path"] == "src/widget.py"
    assert usage == {"completion_tokens": 40}
    assert model.served_model() == "qwen3.8-27b-2025-11-20-awq"


def test_a_label_with_no_recorded_model_is_refused():
    with pytest.raises(Exception) as caught:
        RecordedModel.load("no-such-model")
    assert "no recorded model" in str(caught.value)


# -- the leg file ---------------------------------------------------------


def test_leg_file_holds_the_named_fields(tmp_path):
    document, _out = run(tmp_path, "qwen3.8-27b")
    assert document["label"] == "qwen3.8-27b"
    assert document["note"] == "vllm 0.6.3"
    assert document["served_model"] == "qwen3.8-27b-2025-11-20-awq"
    assert document["set_sha256"] == load_task_set(FIXTURES).set_sha256
    assert document["request_settings"] == {
        "reasoning_effort": "medium",
        "temperature": None,
        "request_timeout_seconds": 1200,
        "model_extra": {},
    }
    assert document["started_at"] == "2025-12-01T09:00:00"
    assert document["finished_at"] == "2025-12-01T09:00:00"
    assert document["finished"] is True
    assert [entry["id"] for entry in document["tasks"]] == ["t01", "t02"]
    first = document["tasks"][0]
    assert sorted(first) == [
        "attempt_outcomes",
        "attempts",
        "id",
        "kind",
        "output_tokens",
        "score",
        "seconds",
    ]
    assert first["kind"] == "build"
    assert first["score"] == 1
    assert first["attempts"] == 2
    assert first["output_tokens"] == 135
    assert first["seconds"] >= 0


def test_leg_file_is_written_after_every_task(tmp_path):
    seen = []
    legs_dir = tmp_path / "legs"
    model = RecordedModel.load("qwen3.8-27b")
    real_ask = model.ask

    def ask(prompt, number):
        seen.append(len(_tasks_written(legs_dir, "qwen3.8-27b")))
        return real_ask(prompt, number)

    model.ask = ask
    run_leg(
        make_settings(tmp_path, "qwen3.8-27b", legs_dir=legs_dir),
        model,
        local_runner(tmp_path),
        clock=clock_at(),
        out=io.StringIO(),
        timeout=60,
    )
    # both asks of t01 happen while the file still holds no task record
    assert seen == [0, 0, 1]
    written = _tasks_written(legs_dir, "qwen3.8-27b")
    assert [entry["id"] for entry in written] == ["t01", "t02"]


def _tasks_written(legs_dir, label):
    path = Path(legs_dir) / f"{label}.json"
    if not path.is_file():
        return []
    with open(path, encoding="utf-8") as handle:
        return json.load(handle).get("tasks", [])


# -- why the two rejected fixtures score 0 -------------------------------


@pytest.mark.parametrize("label", ["qwen3.6-35b-a3b", "inkling-2-mini"])
def test_the_rejected_fixtures_fail_for_the_named_reason(tmp_path, label):
    outcome = replay_build_task(
        load_task_set(FIXTURES).task("t01"),
        lambda prompt, number: fixture_api(label).ask(prompt, number),
        local_runner(tmp_path),
        tmp_path / "work",
        timeout=60,
    )
    assert outcome.score == 0
    assert outcome.attempts == 3
    records = outcome.attempt_records
    assert len(records) == 3
    if label == "qwen3.6-35b-a3b":
        # every attempt sends search blocks that never apply: the edits fail, so no
        # check of the task runs at all
        for entry in records:
            assert entry["failure"] is not None and "search text is not in the file" in entry["failure"]
            assert entry["results"] == []
            assert entry["test_edits"] == []
    else:
        # every attempt only edits the given test: the edit is recorded as an
        # attempted test edit and the checks really ran against the restored test
        for entry in records:
            assert entry["failure"] is None
            assert entry["test_edits"] == ["tests/test_widget.py"]
            assert entry["results"], "the checks must still have run"
            assert any(not check["ok"] for check in entry["results"])
        assert outcome.test_edits == ["tests/test_widget.py"]


# -- the hash gate -------------------------------------------------------


def copy_set(tmp_path):
    target = tmp_path / "set"
    import shutil

    shutil.copytree(FIXTURES, target)
    return target


def test_a_flipped_byte_in_a_task_makes_the_leg_refuse(tmp_path):
    folder = copy_set(tmp_path)
    victim = folder / "t01" / "base" / "src" / "widget.py"
    data = victim.read_bytes()
    victim.write_bytes(data[:-1] + bytes([data[-1] ^ 0x01]))
    settings = make_settings(tmp_path, "qwen3.8-27b", legs_dir=tmp_path / "legs")
    settings.tasks_dir = str(folder)
    with pytest.raises(LegError) as caught:
        run_leg(
            settings,
            fixture_api("qwen3.8-27b"),
            local_runner(tmp_path),
            clock=clock_at(),
            out=io.StringIO(),
        )
    assert "does not match the hash in the manifest" in str(caught.value)
    assert not (tmp_path / "legs" / "qwen3.8-27b.json").exists()


def test_the_untouched_copy_passes_the_hash_check(tmp_path):
    settings = make_settings(tmp_path, "qwen3.8-27b", legs_dir=tmp_path / "legs")
    settings.tasks_dir = str(copy_set(tmp_path))
    document = run_leg(
        settings,
        fixture_api("qwen3.8-27b"),
        local_runner(tmp_path),
        clock=clock_at(),
        out=io.StringIO(),
        timeout=60,
    )
    assert document["finished"] is True


# -- the label -----------------------------------------------------------


@pytest.mark.parametrize(
    "label", ["Qwen", "has space", "under_score", "", ".hidden", "trailing-."]
)
def test_a_label_made_of_the_wrong_characters_refuses_the_leg(tmp_path, label):
    with pytest.raises(LegError):
        LegSettings.from_env(
            {
                TASKS_DIR_ENV: str(FIXTURES),
                LABEL_ENV: label,
                "MODEL_URL": "http://localhost:9/v1",
                "MODEL_KEY": "k",
                "MODEL_NAME": "m",
            }
        )
    with pytest.raises(LegError):
        run_leg(
            LegSettings(tasks_dir=str(FIXTURES), label=label, legs_dir=str(tmp_path / "legs")),
            fixture_api("qwen3.8-27b"),
            local_runner(tmp_path),
            clock=clock_at(),
            out=io.StringIO(),
        )


def test_a_plain_label_is_accepted():
    settings = LegSettings.from_env(
        {
            TASKS_DIR_ENV: str(FIXTURES),
            LABEL_ENV: "qwen3.8-flash-next",
            "MODEL_URL": "http://localhost:9/v1",
            "MODEL_KEY": "k",
            "MODEL_NAME": "m",
        }
    )
    assert settings.label == "qwen3.8-flash-next"
    assert settings.legs_dir == "results/legs"


def test_leg_environment_needs_the_model_variables():
    with pytest.raises(ModelConfigError):
        LegSettings.from_env({TASKS_DIR_ENV: str(FIXTURES), LABEL_ENV: "a-b"})


def test_a_bad_model_extra_refuses_the_leg_before_it_starts(tmp_path):
    with pytest.raises(ModelConfigError):
        LegSettings.from_env(
            {
                TASKS_DIR_ENV: str(FIXTURES),
                LABEL_ENV: "a-b",
                "MODEL_URL": "http://localhost:9/v1",
                "MODEL_KEY": "k",
                "MODEL_NAME": "m",
                "MODEL_EXTRA": "[1]",
            }
        )


def test_no_new_after_must_be_hhmm():
    with pytest.raises(LegError):
        parse_clock_time("25:00")
    with pytest.raises(LegError):
        parse_clock_time("9am")
    assert parse_clock_time("") is None
    assert parse_clock_time(None) is None


# -- resume and NO_NEW_AFTER --------------------------------------------


def test_a_resumed_leg_keeps_finished_tasks_and_skips_them(tmp_path):
    legs_dir = tmp_path / "legs"
    partial = {
        "set_sha256": load_task_set(FIXTURES).set_sha256,
        "label": "qwen3.8-27b",
        "note": "vllm 0.6.3",
        "check_parallel": 2,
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
                "attempts": 3,
                "seconds": 41.5,
                "output_tokens": 999,
            }
        ],
    }
    legs_dir.mkdir(parents=True)
    (legs_dir / "qwen3.8-27b.json").write_text(json.dumps(partial), encoding="utf-8")
    model = RecordedModel.load("qwen3.8-27b")
    asked = []
    real_ask = model.ask

    def ask(prompt, number):
        asked.append(prompt)
        return real_ask(prompt, number)

    model.ask = ask
    out = io.StringIO()
    document = run_leg(
        make_settings(tmp_path, "qwen3.8-27b", legs_dir=legs_dir),
        model,
        local_runner(tmp_path),
        clock=clock_at(),
        out=out,
        timeout=60,
    )
    # the finished task was skipped: only the fact task was asked about
    assert len(asked) == 1
    assert "t02" in asked[0]
    assert document["started_at"] == "2025-11-30T22:00:00"
    assert document["finished"] is True
    kept = document["tasks"][0]
    assert kept["attempts"] == 3 and kept["output_tokens"] == 999
    assert "kept from an earlier run" in out.getvalue()


def test_a_resumed_leg_keeps_a_recorded_reasoning_effort_rejection(tmp_path):
    """A rerun that asks nothing must not drop the rejection the first run recorded."""
    legs_dir = tmp_path / "legs"
    legs_dir.mkdir(parents=True)
    full = {
        "set_sha256": load_task_set(FIXTURES).set_sha256,
        "label": "qwen3.8-27b",
        "note": "vllm 0.6.3",
        "check_parallel": 2,
        "task_parallel": 1,
        "served_model": "qwen3.8-27b-2025-11-20-awq",
        "request_settings": {},
        "reasoning_effort_rejected": True,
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
    (legs_dir / "qwen3.8-27b.json").write_text(json.dumps(full), encoding="utf-8")
    document = run_leg(
        make_settings(tmp_path, "qwen3.8-27b", legs_dir=legs_dir, no_new_after="08:00"),
        fixture_api("qwen3.8-27b"),
        local_runner(tmp_path),
        clock=clock_at("2025-12-01T09:00:00"),
        out=io.StringIO(),
        timeout=60,
    )
    assert document["reasoning_effort_rejected"] is True
    assert document["finished"] is False
    assert [entry["id"] for entry in document["tasks"]] == ["t01"]
    assert leg_file(tmp_path, "qwen3.8-27b", legs_dir=legs_dir)[
        "reasoning_effort_rejected"
    ] is True


def test_a_leg_without_a_previous_rejection_still_says_false(tmp_path):
    document, _out = run(tmp_path, "qwen3.8-27b")
    assert document["reasoning_effort_rejected"] is False


def test_a_leg_file_of_another_set_is_refused(tmp_path):
    legs_dir = tmp_path / "legs"
    legs_dir.mkdir(parents=True)
    (legs_dir / "qwen3.8-27b.json").write_text(
        json.dumps({"set_sha256": "0" * 64, "label": "qwen3.8-27b", "tasks": []}),
        encoding="utf-8",
    )
    with pytest.raises(LegError) as caught:
        run_leg(
            make_settings(tmp_path, "qwen3.8-27b", legs_dir=legs_dir),
            fixture_api("qwen3.8-27b"),
            local_runner(tmp_path),
            clock=clock_at(),
            out=io.StringIO(),
        )
    assert "different task set" in str(caught.value)


def _partial_leg_file(legs_dir, served_model):
    """A finished t01 and no t02, as one earlier run of the leg left it."""
    legs_dir.mkdir(parents=True, exist_ok=True)
    partial = {
        "set_sha256": load_task_set(FIXTURES).set_sha256,
        "label": "qwen3.8-27b",
        "note": "vllm 0.6.3",
        "check_parallel": 2,
        "task_parallel": 1,
        "served_model": served_model,
        "request_settings": {},
        "started_at": "2025-11-30T22:00:00",
        "finished_at": None,
        "finished": False,
        "tasks": [
            {
                "id": "t01",
                "kind": "build",
                "score": 1,
                "attempts": 3,
                "seconds": 41.5,
                "output_tokens": 999,
            }
        ],
    }
    path = legs_dir / "qwen3.8-27b.json"
    path.write_text(json.dumps(partial, indent=2), encoding="utf-8")
    return path


def test_a_resumed_leg_refuses_a_different_server_build(tmp_path):
    """A leg must never quietly mix two builds: the stored name must be the one the
    server reports now, or the resume stops and the records stay as they were."""
    legs_dir = tmp_path / "legs"
    path = _partial_leg_file(legs_dir, "qwen3.8-27b-2025-11-20-awq")
    before = path.read_bytes()
    model = RecordedModel.load("qwen3.8-27b")
    asked = []
    real_ask = model.ask
    model.ask = lambda prompt, number: (asked.append(prompt), real_ask(prompt, number))[1]
    model.served_model_name = "qwen3.8-27b-2025-12-01-fp8"
    with pytest.raises(LegError) as caught:
        run_leg(
            make_settings(tmp_path, "qwen3.8-27b", legs_dir=legs_dir),
            model,
            local_runner(tmp_path),
            clock=clock_at(),
            out=io.StringIO(),
            timeout=60,
        )
    message = str(caught.value)
    assert "qwen3.8-27b-2025-11-20-awq" in message
    assert "qwen3.8-27b-2025-12-01-fp8" in message
    assert asked == [], "no task may be replayed against the new build"
    assert path.read_bytes() == before, "no task record changed"


def test_a_resumed_leg_still_works_when_the_server_build_is_the_same(tmp_path):
    """Guard for the rule above: an unchanged served name must still resume."""
    legs_dir = tmp_path / "legs"
    _partial_leg_file(legs_dir, "qwen3.8-27b-2025-11-20-awq")
    document = run_leg(
        make_settings(tmp_path, "qwen3.8-27b", legs_dir=legs_dir),
        fixture_api("qwen3.8-27b"),
        local_runner(tmp_path),
        clock=clock_at(),
        out=io.StringIO(),
        timeout=60,
    )
    assert document["finished"] is True
    assert document["served_model"] == "qwen3.8-27b-2025-11-20-awq"


def test_a_resumed_leg_keeps_only_the_named_task_fields(tmp_path):
    """A hand-edited leg file must not publish extra keys again."""
    legs_dir = tmp_path / "legs"
    legs_dir.mkdir(parents=True)
    (legs_dir / "qwen3.8-27b.json").write_text(
        json.dumps(
            {
                "set_sha256": load_task_set(FIXTURES).set_sha256,
                "label": "qwen3.8-27b",
                "check_parallel": 2,
                "task_parallel": 1,
                "served_model": "qwen3.8-27b-2025-11-20-awq",
                "started_at": "2025-11-30T22:00:00",
                "finished": False,
                "tasks": [
                    {
                        "id": "t01",
                        "kind": "build",
                        "score": 1,
                        "attempts": 2,
                        "seconds": 3.5,
                        "output_tokens": 135,
                        "prompt": "what the earlier run asked",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    document = run_leg(
        make_settings(tmp_path, "qwen3.8-27b", legs_dir=legs_dir),
        fixture_api("qwen3.8-27b"),
        local_runner(tmp_path),
        clock=clock_at(),
        out=io.StringIO(),
        timeout=60,
    )
    assert sorted(document["tasks"][0]) == [
        "attempt_outcomes",
        "attempts",
        "id",
        "kind",
        "output_tokens",
        "score",
        "seconds",
    ]


def test_a_past_no_new_after_starts_no_new_task(tmp_path):
    model = RecordedModel.load("qwen3.8-27b")
    asked = []
    real_ask = model.ask

    def ask(prompt, number):
        asked.append(prompt)
        return real_ask(prompt, number)

    model.ask = ask
    out = io.StringIO()
    document = run_leg(
        make_settings(tmp_path, "qwen3.8-27b", no_new_after="08:00"),
        model,
        local_runner(tmp_path),
        clock=clock_at("2025-12-01T09:00:00"),
        out=out,
        timeout=60,
    )
    assert asked == []
    assert document["tasks"] == []
    assert document["finished"] is False
    assert document["finished_at"] is None
    assert NO_NEW_AFTER_ENV in out.getvalue()
    on_disk = leg_file(tmp_path, "qwen3.8-27b")
    assert on_disk["finished"] is False


def test_a_future_no_new_after_lets_the_leg_finish(tmp_path):
    document, _out = run(tmp_path, "qwen3.8-27b", no_new_after="23:00")
    assert document["finished"] is True
    assert [entry["id"] for entry in document["tasks"]] == ["t01", "t02"]


# -- the real api, through a fake server ------------------------------


def test_a_leg_through_a_fake_server_records_the_served_name(tmp_path):
    with FakeModelServer(model_id="served-by-fake-2") as fake:
        wrong = json.dumps(
            {"edits": [{"path": "src/widget.py", "content": "def total(values):\n    return 0\n"}]}
        )
        fake.queue_completion(wrong)  # attempt 1
        fake.queue_completion(wrong)  # attempt 2
        fake.queue_completion(
            json.dumps(
                {
                    "edits": [
                        {
                            "path": "src/widget.py",
                            "content": open(
                                FIXTURES / "t01" / "real" / "src" / "widget.py", encoding="utf-8"
                            ).read(),
                        }
                    ]
                }
            )
        )  # attempt 3 passes
        fake.queue_completion(
            json.dumps(
                {
                    "facts": [
                        {"source": "S1", "fact": "The alpha box served 1,250 requests.", "kind": "count"},
                        {"source": "S2", "fact": "The beta box served 9,040 requests over 60 seconds.", "kind": "count"},
                        {"source": "S2", "fact": "The beta box kept 5 workers warm.", "kind": "count"},
                    ]
                }
            )
        )
        settings = ApiSettings(
            base_url=fake.base_url, model="asked-model", api_key="k", extra={"top_k": 4}
        )
        api = ModelApi(settings)
        document = run_leg(
            make_settings(tmp_path, "real-ish"),
            api,
            local_runner(tmp_path),
            clock=clock_at(),
            out=io.StringIO(),
            timeout=60,
        )
        assert document["served_model"] == "served-by-fake-2"
        assert document["request_settings"]["model_extra"] == {"top_k": 4}
        assert document["reasoning_effort_rejected"] is False
        assert sum(entry["score"] for entry in document["tasks"]) == 2


def test_a_leg_records_a_rejected_reasoning_effort(tmp_path):
    with FakeModelServer(model_id="served-strict") as fake:
        fake.queue_reply({"error": {"message": "unknown parameter: reasoning_effort"}}, status=400)
        for _ in range(4):  # one retried build answer and three more failing ones
            fake.queue_completion(json.dumps({"edits": []}))
        fake.queue_completion(json.dumps({"facts": []}))
        api = ModelApi(
            ApiSettings(base_url=fake.base_url, model="m", api_key="k")
        )
        document = run_leg(
            make_settings(tmp_path, "strict"),
            api,
            local_runner(tmp_path),
            clock=clock_at(),
            out=io.StringIO(),
            timeout=60,
        )
        assert document["reasoning_effort_rejected"] is True
        bodies = [post["body"] for post in fake.posts]
        assert bodies[0]["reasoning_effort"] == "medium"
        assert "reasoning_effort" not in bodies[1]
        assert all("temperature" not in body for body in bodies)


# -- the command line ----------------------------------------------------


def test_the_cli_runs_a_leg_from_the_environment_only(tmp_path):
    with FakeModelServer(model_id="cli-served-1") as fake:
        wrong = json.dumps(
            {"edits": [{"path": "src/widget.py", "content": "def total(values):\n    return 0\n"}]}
        )
        right = json.dumps(
            {
                "edits": [
                    {
                        "path": "src/widget.py",
                        "content": open(
                            FIXTURES / "t01" / "real" / "src" / "widget.py", encoding="utf-8"
                        ).read(),
                    }
                ]
            }
        )
        for _ in range(2):
            fake.queue_completion(wrong)
        fake.queue_completion(right)
        fake.queue_completion(
            json.dumps(
                {
                    "facts": [
                        {"source": "S1", "fact": "The alpha box served 1,250 requests.", "kind": "count"},
                        {"source": "S1", "fact": "The slowest reply took 812 milliseconds.", "kind": "timing"},
                        {"source": "S2", "fact": "The beta box served 9,040 requests over 60 seconds.", "kind": "count"},
                        {"source": "S2", "fact": "The beta box kept 5 workers warm.", "kind": "count"},
                    ]
                }
            )
        )
        environ = {
            TASKS_DIR_ENV: str(FIXTURES),
            LABEL_ENV: "cli-model-1",
            LEGS_DIR_ENV: str(tmp_path / "legs"),
            "MODEL_URL": fake.base_url,
            "MODEL_KEY": "fake-key",
            "MODEL_NAME": "asked-model",
            "MODEL_NOTE": "runtime 0.9",
            "MODEL_EXTRA": '{"top_k": 4}',
            "MEASURE_FIXTURES": "1",
            "MEASURE_RUNNER": "local",
        }
        assert main(["leg"], environ=environ) == 0
        on_disk = json.dumps(leg_file(tmp_path, "cli-model-1", legs_dir=tmp_path / "legs"))
        assert "fake-key" not in on_disk
        document = leg_file(tmp_path, "cli-model-1", legs_dir=tmp_path / "legs")
        assert document["served_model"] == "cli-served-1"
        assert document["note"] == "runtime 0.9"
        assert document["request_settings"]["model_extra"] == {"top_k": 4}
        assert sum(entry["score"] for entry in document["tasks"]) == 2
        assert fake.posts[0]["headers"]["Authorization"] == "Bearer fake-key"


def test_the_cli_refuses_the_direct_runner_outside_fixture_mode(tmp_path, capsys):
    environ = {
        TASKS_DIR_ENV: str(FIXTURES),
        LABEL_ENV: "a-leg",
        "MODEL_URL": "http://localhost:9/v1",
        "MODEL_KEY": "k",
        "MODEL_NAME": "m",
        "MEASURE_RUNNER": "local",
    }
    assert main(["leg"], environ=environ) == 1
    assert "fixture mode" in capsys.readouterr().err


def test_the_cli_reports_a_bad_environment_plainly(tmp_path, capsys):
    environ = {TASKS_DIR_ENV: str(FIXTURES), LABEL_ENV: "a-leg", "MEASURE_FIXTURES": "1"}
    assert main(["leg"], environ=environ) == 1
    assert "MODEL_URL is not set" in capsys.readouterr().err


def test_the_cli_needs_a_known_command(capsys):
    assert main(["fly"], environ={}) == 2
    assert "usage" in capsys.readouterr().err


# -- what a leg may name -------------------------------------------------


PROTECTED = []
for _tid in ("t01", "t02"):
    _spec = load_task_set(FIXTURES).task(_tid).spec
    PROTECTED.append(_spec["title"])
    for _line in _spec.get("acceptance", []):
        PROTECTED.append(_line)
    for _block in _spec.get("material", []):
        PROTECTED.append(_block.splitlines()[0])
for _path in (
    FIXTURES / "t01" / "real" / "src" / "widget.py",
    FIXTURES / "t01" / "real" / "tests" / "test_widget.py",
    FIXTURES / "t01" / "base" / "checks" / "run_widget.sh",
):
    for _line in _path.read_text(encoding="utf-8").splitlines():
        if len(_line.strip()) >= 12:
            PROTECTED.append(_line.strip())
PROTECTED += ["run_widget.sh", "src/widget.py", "tests/test_widget.py", "checks/"]
PROTECTED = [text for text in PROTECTED if len(text) >= 12 and not text.startswith("#")]
assert len(PROTECTED) > 20  # the list is really built from the fixtures


@pytest.mark.parametrize("label", sorted(TOTALS))
def test_the_leg_file_and_its_stdout_name_tasks_only_by_id_and_kind(tmp_path, label):
    _document, out = run(tmp_path, label)
    on_disk = json.dumps(leg_file(tmp_path, label))
    for text in PROTECTED:
        assert text not in on_disk, text
        assert text not in out, text
    assert "t01" in out and "build" in out and "t02" in out and "fact" in out


def test_a_leg_leaves_no_scratch_behind(tmp_path):
    run(tmp_path, "qwen3.8-27b")
    assert sorted(p.name for p in (tmp_path / "legs").iterdir()) == ["qwen3.8-27b.json"]
