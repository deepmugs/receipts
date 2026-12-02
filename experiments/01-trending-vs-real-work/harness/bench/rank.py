"""Rank the legs and write the result the bar is measured on.

`rank` reads every leg file in a legs folder, checks that they are comparable, and
writes one result document. It refuses, without writing anything, when a required
leg is missing, when any leg is unfinished, when the legs did not all run on the
same task set, when the legs did not all name the same number of checks they ran at
once, or when they did not all name the same number of their tasks they ran at once.
Those two numbers, which every leg records as `check_parallel` and `task_parallel`,
are carried into the result, so a leg that names neither cannot be ranked either.

Beside the scores each leg of the result says what it cost and how its attempts
ended: `active_hours` and `solved_per_hour` from the seconds the leg really ran, its
`output_tokens`, a count of every fixed outcome word over its attempts, and how many
build attempts edited one of a task's given tests (`tests_edited_attempts`) and how
many of those tasks were then lost (`test_edit_tasks_lost`). The table prints the
hours, the per-hour rate and the tokens as rows under the scores.

The bar is about three models: `qwen3.8-27b` was kept in production, and
`qwen3.6-35b-a3b` and `inkling-2-mini` were rejected. A call is reproduced only when
the kept model's total is strictly higher than that rejected model's total, so a tie
does not count. Only those two comparisons set `measured` and `passed`; extra legs
are shown for comparison and never move the bar.

Tasks are named by id and kind only, and a leg contributes nothing but its label,
its note, its per-task scores and the fixed outcome words and counts above, so the
result file can be published.
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from bench.facts import FACT_OUTCOMES
from bench.build import BUILD_OUTCOMES
from bench.runners import (
    MAX_CHECK_PARALLEL,
    MAX_TASK_PARALLEL,
    MIN_CHECK_PARALLEL,
    MIN_TASK_PARALLEL,
)

BAR = "2 of 2 real-use calls reproduced, on 20 real tasks"
METRIC = (
    "how many of the two real-use calls the ranking reproduces: Qwen3.8-27B kept in"
    " production, Qwen3.6-35B-A3B and Inkling 2 Mini rejected"
)
UNIT = "real-use calls"
METHOD = (
    "Every model replays every frozen task once, with up to three attempts on a build"
    " task, and the answers are scored against what really happened; one real-use call"
    " counts as reproduced only when the kept model's total is strictly higher than"
    " that rejected model's total."
)

KEPT_LABEL = "qwen3.8-27b"
REJECTED_LABELS = ("qwen3.6-35b-a3b", "inkling-2-mini")
REQUIRED_LABELS = (KEPT_LABEL,) + REJECTED_LABELS
KINDS = ("build", "fact")

LEGS_DIR_ENV = "LEGS_DIR"
RESULT_OUT_ENV = "RESULT_OUT"
TASKS_DIR_ENV = "TASKS_DIR"
FIXTURES_ENV = "MEASURE_FIXTURES"
DEFAULT_LEGS_DIR = "results/legs"
DEFAULT_RESULT_OUT = "results/result.json"
LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?$")


class RankError(Exception):
    """The legs do not add up to a ranking. Fixed words plus a label."""


def _read_leg(path):
    """One leg file as a document, or a RankError naming the file."""
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except ValueError:
        raise RankError(f"the leg file {path.name} is not valid JSON") from None
    except OSError:
        raise RankError(f"the leg file {path.name} cannot be read") from None
    if not isinstance(data, dict):
        raise RankError(f"the leg file {path.name} is not an object")
    label = data.get("label")
    if not isinstance(label, str) or not label.strip():
        label = path.stem
    data["label"] = label
    tasks = data.get("tasks")
    if not isinstance(tasks, list):
        raise RankError(f"leg {label} has no task records")
    for entry in tasks:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            raise RankError(f"leg {label} has a task record that is not usable")
        if not isinstance(entry.get("score"), int):
            raise RankError(f"leg {label} has a task record with no score")
    if data.get("finished") is not True:
        raise RankError(f"leg {label} is not finished")
    set_hash = data.get("set_sha256")
    if not isinstance(set_hash, str) or not set_hash:
        raise RankError(f"leg {label} does not say which task set it ran on")
    return data


def _check_label(label, file_name):
    """A label must be well made and must be its file's name, so two runs of the
    same model cannot be published under different names and one file cannot stand
    for another model."""
    if not LABEL_RE.match(label):
        raise RankError(
            f"leg {file_name}: the label must be made of lowercase letters, digits,"
            " dots and dashes"
        )
    if label != Path(file_name).stem:
        raise RankError(
            f"the leg file {file_name} carries the label {label}, which is not its"
            " file name"
        )


def load_legs(legs_dir):
    """Every leg file in a folder, by label. Raises RankError on a broken folder."""
    folder = Path(legs_dir)
    if not folder.is_dir():
        raise RankError(f"there is no legs folder at {folder}")
    paths = [p for p in sorted(folder.glob("*.json")) if not p.name.startswith(".")]
    if not paths:
        raise RankError(f"there is no leg file in {folder}")
    legs = {}
    owners = {}
    for path in paths:
        document = _read_leg(path)
        label = document["label"]
        if label in owners:
            raise RankError(
                f"the label {label} is carried by two leg files, {owners[label]} and"
                f" {path.name}"
            )
        owners[label] = path.name
        legs[label] = document
    for label in sorted(legs):
        _check_label(label, owners[label])
    return legs


def _subtotals(document):
    """(total, build subtotal, fact subtotal) of one leg."""
    total = 0
    parts = dict.fromkeys(KINDS, 0)
    for entry in document["tasks"]:
        score = int(entry["score"])
        total += score
        kind = entry.get("kind")
        if kind in parts:
            parts[kind] += score
    return total, parts["build"], parts["fact"]


def _task_rows(legs):
    """[(id, kind)] over every task any leg ran, in id order."""
    kinds = {}
    for document in legs.values():
        for entry in document["tasks"]:
            kinds.setdefault(entry["id"], entry.get("kind") or "?")
    return sorted(kinds.items())


def _counts_by_kind(legs):
    counts = dict.fromkeys(KINDS, 0)
    for tid, kind in _task_rows(legs):
        if kind in counts:
            counts[kind] += 1
    return counts


def _ids_of(document):
    """The task ids one leg has records for."""
    return {entry["id"] for entry in document["tasks"]}


def check_task_ids(legs, manifest_ids=None):
    """Every leg must have run the same tasks, and those the manifest lists.

    The message names the legs' labels and the task ids only, so it can be printed
    with nothing from the task set in it.
    """
    union = set()
    for document in legs.values():
        union |= _ids_of(document)
    reference = set(manifest_ids) if manifest_ids is not None else union
    clauses = []
    for label in sorted(legs):
        ran = _ids_of(legs[label])
        if ran == reference:
            continue
        missing = sorted(reference - ran)
        extra = sorted(ran - reference)
        parts = []
        if missing:
            parts.append("it did not run " + ", ".join(missing))
        if extra:
            parts.append("it ran tasks that are not in the set: " + ", ".join(extra))
        clauses.append(f"leg {label}: " + "; ".join(parts))
    if clauses:
        raise RankError("the legs did not all run the same tasks (" + "; ".join(clauses) + ")")


PARALLEL_KNOWN = "known"
PARALLEL_OUT_OF_RANGE = "out of range"
PARALLEL_MISSING = "missing"


def _check_parallel_state(document):
    """How one leg names the number of checks it ran at once, as (state, value).

    `known` with the number when it is a plain whole number a leg could have been
    started with; `out of range` with the raw value when the leg names a whole
    number outside that range, so the owner can see what the file actually holds;
    and `missing` when it names no usable number at all.
    """
    value = document.get("check_parallel")
    if isinstance(value, bool) or not isinstance(value, int):
        return PARALLEL_MISSING, None
    if not MIN_CHECK_PARALLEL <= value <= MAX_CHECK_PARALLEL:
        return PARALLEL_OUT_OF_RANGE, value
    return PARALLEL_KNOWN, value


NO_VALUE = "none"


def _describe_parallel(label, state, value):
    """One leg's part of the refusal message.

    A leg whose file holds no usable number, or a number outside the range a leg can
    be started with, cannot be re-recorded in place: the advice is to run it again
    under a new label, which is what a leg file made at another setting is told too.
    """
    if state == PARALLEL_KNOWN:
        return f"leg {label} ran {value}"
    if state == PARALLEL_OUT_OF_RANGE:
        return (
            f"leg {label} ran {value}"
            f" (not {MIN_CHECK_PARALLEL} to {MAX_CHECK_PARALLEL}):"
            " re-run it under a new label"
        )
    return (
        f"leg {label} ran {NO_VALUE}"
        " (it does not say how many checks it ran at a time):"
        " re-run it under a new label"
    )


def _shared_check_parallel(legs):
    """The one number every leg ran with, or a RankError naming every leg.

    Checks that start a small server of their own fail at random when too many run
    together, so a leg that ran 6 at a time is not the same measurement as one that
    ran 2. Every leg must say its number and they must all agree, because the number
    goes into the result: a result that left it out would not say what it measured.
    A leg that says nothing is shown as `none` and a leg that names a number outside
    the allowed range is shown as that raw number, and either one refuses the ranking
    on its own, so no rank can be published without the shared number.
    """
    states = {label: _check_parallel_state(legs[label]) for label in sorted(legs)}
    if all(state == PARALLEL_KNOWN for state, _value in states.values()):
        values = {value for _state, value in states.values()}
        if len(values) == 1:
            return next(iter(values))
    clauses = [_describe_parallel(label, *states[label]) for label in sorted(states)]
    raise RankError(
        "the legs did not all run the same number of checks at once"
        " (CHECK_PARALLEL: " + "; ".join(clauses) + ")"
    )


def _task_parallel_state(document):
    """How one leg names the number of its tasks it ran at once, as (state, value).

    The same three shapes `_check_parallel_state` gives, read against the range a leg
    can be started with for its tasks: `known` with the number, `out of range` with
    the raw value, and `missing` when the file names no usable number.
    """
    value = document.get("task_parallel")
    if isinstance(value, bool) or not isinstance(value, int):
        return PARALLEL_MISSING, None
    if not MIN_TASK_PARALLEL <= value <= MAX_TASK_PARALLEL:
        return PARALLEL_OUT_OF_RANGE, value
    return PARALLEL_KNOWN, value


def _describe_task_parallel(label, state, value):
    """One leg's part of the refusal message, in the same shape as the checks' one."""
    if state == PARALLEL_KNOWN:
        return f"leg {label} ran {value}"
    if state == PARALLEL_OUT_OF_RANGE:
        return (
            f"leg {label} ran {value}"
            f" (not {MIN_TASK_PARALLEL} to {MAX_TASK_PARALLEL}):"
            " re-run it under a new label"
        )
    return (
        f"leg {label} ran {NO_VALUE}"
        " (it does not say how many of its tasks it ran at a time):"
        " re-run it under a new label"
    )


def _shared_task_parallel(legs):
    """The one number every leg ran its tasks with, or a RankError naming every leg.

    Tasks that run at once share the leg's one check limit and their requests
    overlap, so a leg that ran 4 tasks at a time is not the same measurement as one
    that ran them one after another: every number the legs name must be the same one,
    and a folder that mixes 2 with 3 is refused with each label and its number named.
    Unlike `check_parallel`, a leg file that names no number at all is not refused on
    its own: that is a file written before this setting existed, which a resume
    already refuses, and a whole folder of them is a measurement of one task at a
    time with nothing to disagree about. The result then says `null` so the owner can
    see the number is unknown, and a new leg file, which always names its number,
    can never be ranked beside such a folder by accident.
    """
    states = {label: _task_parallel_state(legs[label]) for label in sorted(legs)}
    values = {value for _state, value in states.values()}
    if len(values) == 1:
        return next(iter(values))
    clauses = [
        _describe_task_parallel(label, *states[label]) for label in sorted(states)
    ]
    raise RankError(
        "the legs did not all run the same number of tasks at once"
        " (TASK_PARALLEL: " + "; ".join(clauses) + ")"
    )


# Every fixed outcome word an attempt can carry, so a hand-edited leg file cannot put
# a path or a sentence into the published result through the counts.
KNOWN_OUTCOMES = frozenset(BUILD_OUTCOMES) | frozenset(FACT_OUTCOMES)
HOURS_PER_SECOND = 1.0 / 3600.0


def _whole_number(value):
    """`value` as an int when it is a plain whole number, else None."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def leg_measures(document):
    """What one leg cost and why its attempts ended, as fixed keys.

    `active_hours` is the leg's recorded `active_seconds` in hours and
    `solved_per_hour` its score divided by that same running time in hours, both to 2
    decimals; both are None when the leg recorded no running time, because a made-up
    0.0 would read as a measurement. `output_tokens` is the leg's total, `outcomes`
    counts every fixed outcome word over all its attempts (only words this project
    fixed are counted, so a stray value in a leg file cannot reach the published
    result), and `tests_edited_attempts` and `test_edit_tasks_lost` say how often an
    answer worked on a task's given tests and how many of those tasks were then lost.
    """
    total = _subtotals(document)[0]
    seconds = document.get("active_seconds")
    active_hours = None
    solved_per_hour = None
    if isinstance(seconds, (int, float)) and not isinstance(seconds, bool) and seconds > 0:
        hours = float(seconds) * HOURS_PER_SECOND
        active_hours = round(hours, 2)
        solved_per_hour = round(total / hours, 2)
    output_tokens = 0
    outcomes = {}
    tests_edited_attempts = 0
    test_edit_tasks_lost = 0
    for entry in document["tasks"]:
        tokens = _whole_number(entry.get("output_tokens"))
        if tokens:
            output_tokens += tokens
        edited = False
        rows = entry.get("attempt_outcomes")
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            word = row.get("outcome")
            if isinstance(word, str) and word in KNOWN_OUTCOMES:
                outcomes[word] = outcomes.get(word, 0) + 1
            if row.get("tests_edited") is True:
                edited = True
                tests_edited_attempts += 1
        if edited and entry.get("kind") == "build" and int(entry["score"]) == 0:
            test_edit_tasks_lost += 1
    return {
        "active_hours": active_hours,
        "solved_per_hour": solved_per_hour,
        "output_tokens": output_tokens,
        "outcomes": outcomes,
        "tests_edited_attempts": tests_edited_attempts,
        "test_edit_tasks_lost": test_edit_tasks_lost,
    }


def call_reproduced(kept_total, rejected_total):
    """One real-use call is reproduced only by a strictly higher kept total."""
    return kept_total > rejected_total


def rank_document(legs, ran_at=None, manifest_ids=None):
    """The result document for a set of legs, or a RankError saying what is wrong."""
    for label in REQUIRED_LABELS:
        if label not in legs:
            raise RankError(f"the required leg {label} is missing")
    sets = {legs[label]["set_sha256"] for label in legs}
    if len(sets) != 1:
        raise RankError("the legs ran on different task sets")
    set_hash = next(iter(sets))
    check_parallel = _shared_check_parallel(legs)
    task_parallel = _shared_task_parallel(legs)
    check_task_ids(legs, manifest_ids)
    totals = {label: _subtotals(document) for label, document in legs.items()}
    measures = {label: leg_measures(legs[label]) for label in legs}
    ranking = [
        {
            "label": label,
            "note": legs[label].get("note") or "",
            "total": totals[label][0],
            "build": totals[label][1],
            "fact": totals[label][2],
            # what the leg cost and why its attempts ended, beside the score
            **measures[label],
        }
        for label in sorted(legs, key=lambda label: (-totals[label][0], label))
    ]
    kept_total = totals[KEPT_LABEL][0]
    # only the two required comparisons count; extra legs never move measured
    measured = sum(
        1 for label in REJECTED_LABELS if call_reproduced(kept_total, totals[label][0])
    )
    if ran_at is None:
        ran_at = datetime.now().isoformat(timespec="seconds")
    document = {
        "bar": BAR,
        "metric": METRIC,
        "unit": UNIT,
        "measured": measured,
        "passed": measured == len(REJECTED_LABELS),
        "inputs": {
            "tasks": _counts_by_kind(legs),
            "set_sha256": set_hash[:12],
            "legs": {label: legs[label].get("note") or "" for label in sorted(legs)},
        },
        "method": METHOD,
        "ran_at": ran_at,
        "ranking": ranking,
    }
    # the number every leg agrees on: rank refuses before this line when one does not
    document["check_parallel"] = check_parallel
    # the same rule for how many of a leg's tasks ran at once, under one check limit
    document["task_parallel"] = task_parallel
    return document


def format_table(legs, ranking):
    """Every total and the per-task scores, one column per leg, best leg first."""
    labels = [entry["label"] for entry in ranking]
    width = max([len("task")] + [len(label) for label in labels]) + 2
    out = [" " * width + "".join(label.rjust(width) for label in labels)]

    def line(name, values):
        return name.ljust(width) + "".join(str(value).rjust(width) for value in values)

    totals = {label: _subtotals(legs[label]) for label in labels}
    out.append(line("total", [totals[label][0] for label in labels]))
    out.append(line("build", [totals[label][1] for label in labels]))
    out.append(line("fact", [totals[label][2] for label in labels]))
    # what each leg cost, under the scores: the hours it really ran, the tasks it
    # solved per hour, and the tokens its answers took
    measures = {label: leg_measures(legs[label]) for label in labels}

    def shown(value):
        return "-" if value is None else value

    out.append(
        line("active_hours", [shown(measures[label]["active_hours"]) for label in labels])
    )
    out.append(
        line(
            "solved_per_hour",
            [shown(measures[label]["solved_per_hour"]) for label in labels],
        )
    )
    out.append(line("output_tokens", [measures[label]["output_tokens"] for label in labels]))
    by_id = {
        label: {entry["id"]: int(entry["score"]) for entry in legs[label]["tasks"]}
        for label in labels
    }
    for tid, kind in _task_rows(legs):
        out.append(line(f"{tid} {kind}", [by_id[label].get(tid, "-") for label in labels]))
    return "\n".join(out)


def manifest_task_ids(tasks_dir):
    """The task ids the manifest of a task set lists.

    Only the ids are read, so nothing from the set's own text is looked at. A missing
    or unreadable manifest is a RankError: without it rank has nothing to compare the
    legs' task ids against, so it must not publish a result.
    """
    if not tasks_dir:
        raise RankError(
            "TASKS_DIR is not set: set it to the task set so rank can check the task"
            " ids against the manifest"
        )
    path = Path(tasks_dir) / "manifest.json"
    if not path.is_file():
        raise RankError(
            "TASKS_DIR does not name the task set: its folder has no manifest.json,"
            " so rank cannot check the task ids"
        )
    try:
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except ValueError:
        raise RankError("the task set manifest is not valid JSON") from None
    except OSError:
        raise RankError("the task set manifest cannot be read") from None
    entries = manifest.get("tasks") if isinstance(manifest, dict) else None
    if not isinstance(entries, list):
        raise RankError("the task set manifest has no tasks")
    ids = []
    for entry in entries:
        tid = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(tid, str) or not tid:
            raise RankError("a manifest task entry has no id")
        ids.append(tid)
    if not ids:
        raise RankError("the task set manifest has no tasks")
    return ids


def rank(
    legs_dir=DEFAULT_LEGS_DIR,
    result_out=DEFAULT_RESULT_OUT,
    out=None,
    ran_at=None,
    manifest_ids=None,
):
    """Rank the legs in `legs_dir`, write `result_out` and print the table.

    Nothing is written when the legs do not add up: the checks all run before the
    first file is touched.
    """
    out = sys.stdout if out is None else out
    legs = load_legs(legs_dir)
    document = rank_document(legs, ran_at=ran_at, manifest_ids=manifest_ids)
    path = Path(result_out)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=False)
        handle.write("\n")
    os.replace(temp, path)
    print(format_table(legs, document["ranking"]), file=out)
    print(
        f"measured {document['measured']} of {len(REJECTED_LABELS)}"
        f"  passed={str(document['passed']).lower()}",
        file=out,
    )
    return document


def _is_fixture_mode(environ):
    return (environ.get(FIXTURES_ENV) or "").strip() in ("1", "true", "yes")


# The made-up task set of this repo, used as the manifest's home in fixture mode.
# Fixture mode never reads the real TASKS_DIR.
FIXTURE_TASKS_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "tasks"


def task_ids_for_ranking(environ):
    """The task ids rank must find in every leg, from the manifest of the task set.

    Fixture mode uses this repo's fixtures. Otherwise TASKS_DIR is required: a rank
    that could not read the manifest would only compare the legs with each other, and
    three legs that all skipped the same task would still get a published result.
    """
    if _is_fixture_mode(environ):
        return manifest_task_ids(str(FIXTURE_TASKS_DIR))
    return manifest_task_ids((environ.get(TASKS_DIR_ENV) or "").strip())


def rank_from_env(environ=None, out=None, ran_at=None):
    """Rank from the environment. Returns 0, or raises RankError.

    Fixture mode must name RESULT_OUT and writes nothing anywhere else: it never
    touches results/result.json or the real legs folder.
    """
    environ = os.environ if environ is None else environ
    legs_dir = (environ.get(LEGS_DIR_ENV) or "").strip() or DEFAULT_LEGS_DIR
    result_out = (environ.get(RESULT_OUT_ENV) or "").strip()
    if _is_fixture_mode(environ):
        if not result_out:
            raise RankError(f"{RESULT_OUT_ENV} is not set")
    else:
        result_out = result_out or DEFAULT_RESULT_OUT
    rank(
        legs_dir=legs_dir,
        result_out=result_out,
        out=out,
        ran_at=ran_at,
        manifest_ids=task_ids_for_ranking(environ),
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(rank_from_env())
    except RankError as exc:
        print(f"rank stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)
