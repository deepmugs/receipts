"""Score a fact-extraction answer with the nightly fact sheet's own number rule.

A fact passes when every number in it occurs in the source it cites. Numbers are
the matches of `\\d+(?:[.,]\\d+)*`; every comma is removed from each number and
from the source text, and the number must then occur in that text as a substring.

Coverage counts against the facts that night really kept, and only against those
that contain a number: a real fact is covered when the answer returns a fact
citing the same source that holds every number of the real fact.

Nothing here reports a fact's words: reasons are fixed words, so a reason string
can be written to a log or a result file without quoting the task set.
"""

from __future__ import annotations

import json
import re

NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
SOURCE_MARKER_RE = re.compile(r"^\[S(\d+)\]\s*(.*)$")
FACT_FIELDS = ("source", "fact", "kind")
COVERAGE_FRACTION = 2  # covered * 2 >= numbered is at least half

# Fixed words only, never a piece of the task.
REASON_OK = "ok"
REASON_NOT_JSON = "answer is not JSON"
REASON_NOT_OBJECT = "answer is not an object with a facts list"
REASON_BAD_FACT = "answer has a fact that is not source, fact and kind"
REASON_UNKNOWN_SOURCE = "answer cites a source the material does not have"
REASON_NUMBER = "answer has a number that is not in the source it cites"
REASON_COVERAGE = "answer covers less than half of the kept numbered facts"
REASON_EMPTY = "answer returns no facts"

# Fixed outcome words for one fact attempt, so a result can say why it failed
# without quoting the scorer's sentence or the task. A request that never came back
# and an answer that passed are the same two words a build attempt uses.
OUTCOME_REQUEST_FAILED = "request_failed"
OUTCOME_PASSED = "passed"
FACT_OUTCOMES = (
    OUTCOME_REQUEST_FAILED,
    "number_not_in_source",
    "unknown_source",
    "too_few_facts",
    "no_facts",
    "unusable_answer",
    OUTCOME_PASSED,
)

# The scorer's fixed reason -> the outcome word. The three unusable-answer reasons
# share one word, because all three mean the answer was not a usable facts list.
OUTCOME_BY_REASON = {
    REASON_OK: OUTCOME_PASSED,
    REASON_NOT_JSON: "unusable_answer",
    REASON_NOT_OBJECT: "unusable_answer",
    REASON_BAD_FACT: "unusable_answer",
    REASON_UNKNOWN_SOURCE: "unknown_source",
    REASON_NUMBER: "number_not_in_source",
    REASON_COVERAGE: "too_few_facts",
    REASON_EMPTY: "no_facts",
}


def outcome_for_reason(reason):
    """The fixed outcome word for one fact attempt, from the scorer's reason.

    A reason this file did not produce is not a score, so it is `unusable_answer`:
    no word outside FACT_OUTCOMES ever comes out of here.
    """
    return OUTCOME_BY_REASON.get(reason, "unusable_answer")


def numbers_in(text):
    """Every number in text, commas removed, in the order they appear."""
    return [match.group(0).replace(",", "") for match in NUMBER_RE.finditer(text)]


def _plain(text):
    """Text with every comma removed, the form numbers are compared in."""
    return text.replace(",", "")


def split_sources(material):
    """Map source id to its text.

    Each material block starts with a line `[S<n>] <pointer>`; the pointer line
    itself is not part of the source text, only the content under it is.
    """
    sources = {}
    for block in material_blocks(material):
        lines = block.splitlines()
        if not lines:
            continue
        marker = SOURCE_MARKER_RE.match(lines[0].strip())
        if marker:
            sid = f"S{marker.group(1)}"
            rest = "\n".join(lines[1:])
        else:
            sid = None
            rest = block
        if sid is not None:
            sources[sid] = sources.get(sid, "") + rest
    return sources


def has_marker(text):
    """Whether any line of text starts with a `[S<n>]` marker."""
    return any(SOURCE_MARKER_RE.match(line.strip()) for line in text.splitlines())


def material_blocks(material):
    """The source blocks of a fact task, from either shape of `material`.

    A material is either a list of blocks or one string holding every source,
    each starting on its own line with `[S<n>] <pointer>`. When it is a string it
    is split once at each such line; text before the first marker line stays a
    block of its own, so both shapes give the same list of blocks. A list is
    handed back unchanged.
    """
    if isinstance(material, str):
        blocks = []
        current = []
        for line in material.splitlines(keepends=True):
            if SOURCE_MARKER_RE.match(line.strip()):
                if current:
                    blocks.append("".join(current))
                current = [line]
            else:
                current.append(line)
        if current:
            blocks.append("".join(current))
        return blocks
    return material


def fact_passes(fact, sources):
    """True when every number of one returned fact occurs in its cited source."""
    source = (fact.get("source") or "").strip()
    if source not in sources:
        return False
    text = _plain(sources[source])
    return all(number in text for number in numbers_in(fact.get("fact") or ""))


def _valid_shape(facts):
    if not isinstance(facts, list):
        return False
    for entry in facts:
        if not isinstance(entry, dict):
            return False
        for field in FACT_FIELDS:
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                return False
    return True


def parse_answer(answer):
    """Return (facts, reason). facts is None when the answer is not usable JSON.

    `answer` is the model's text; a dict is taken as already parsed.
    """
    data = answer
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            return None, REASON_NOT_JSON
    if not isinstance(data, dict) or not isinstance(data.get("facts"), list):
        return None, REASON_NOT_OBJECT
    if not _valid_shape(data["facts"]):
        return None, REASON_BAD_FACT
    return data["facts"], REASON_OK


def coverage(returned_facts, real_facts, sources):
    """(covered, numbered, met) for the kept facts that contain a number.

    When no kept fact has a number, coverage counts as met only if the answer
    returned at least one fact.
    """
    # The same comparison as the number check: every comma removed, then each
    # number of the kept fact must occur in the returned fact's text.
    returned_texts = {}
    for fact in returned_facts:
        source = (fact.get("source") or "").strip()
        returned_texts.setdefault(source, []).append(_plain(fact.get("fact") or ""))
    numbered = 0
    covered = 0
    for real in real_facts:
        numbers = numbers_in(real.get("fact") or "")
        if not numbers:
            continue
        numbered += 1
        source = (real.get("source") or "").strip()
        hit = any(
            source == cited and all(number in text for number in numbers)
            for cited, group in returned_texts.items()
            for text in group
        )
        if hit:
            covered += 1
    if numbered == 0:
        return covered, numbered, bool(returned_facts)
    return covered, numbered, covered * COVERAGE_FRACTION >= numbered


def score_answer(answer, material, real_facts):
    """Score one fact answer: 1 or 0, with a fixed-word reason and coverage counts.

    `material` is the task's source blocks and `real_facts` the kept facts of its
    recorded result.
    """
    facts, reason = parse_answer(answer)
    if facts is None:
        return {"score": 0, "reason": reason, "covered": 0, "numbered": 0}
    sources = split_sources(material)
    for fact in facts:
        if (fact.get("source") or "").strip() not in sources:
            return {"score": 0, "reason": REASON_UNKNOWN_SOURCE, "covered": 0, "numbered": 0}
    for fact in facts:
        if not fact_passes(fact, sources):
            return {"score": 0, "reason": REASON_NUMBER, "covered": 0, "numbered": 0}
    covered, numbered, met = coverage(facts, real_facts, sources)
    if not facts:
        return {"score": 0, "reason": REASON_EMPTY, "covered": covered, "numbered": numbered}
    if not met:
        return {"score": 0, "reason": REASON_COVERAGE, "covered": covered, "numbered": numbered}
    return {"score": 1, "reason": REASON_OK, "covered": covered, "numbered": numbered}


def score_task(task, answer):
    """Score one fact task's answer, in the set's own words for the task id only."""
    result = score_answer(answer, task.spec["material"], task.spec["real"]["facts"])
    result["id"] = task.id
    result["kind"] = task.kind
    return result
