#!/bin/sh
# The bench's one command. Plain words, one job per subcommand, nothing guessed.
#
#   sh scripts/measure.sh leg     one model over the whole frozen task set, on the host
#   sh scripts/measure.sh rank    read every leg and write results/result.json;
#                                 TASKS_DIR names the frozen set whose manifest the
#                                 legs' task ids are checked against
#   sh scripts/measure.sh check   load TASKS_DIR with every hash checked and print
#                                 one line per kind plus `OK <set_sha256>`; an error
#                                 names a task id only and exits 1. With
#                                 MEASURE_FIXTURES=1 it checks the fixture sets.

#   sh scripts/measure.sh         fixture mode: the same code on tests/fixtures
#
# On the host a leg needs TASKS_DIR, MODEL_URL, MODEL_KEY, MODEL_NAME, MODEL_LABEL
# and runs its checks only in the offline container. The direct check runner is
# refused unless fixture mode is on, because it would run model-written code here.
# Fixture mode uses the recorded fake model and writes only RESULT_OUT.
#
# CHECK_PARALLEL says how many of one task's checks may run at once (1 to 6, 2 when
# unset). A wrong value stops the leg before any request is made and before a leg
# file is written; fixture mode follows the same rule.
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
# The folder the command was run from, kept before the cd below. A relative
# TASKS_DIR names a folder under it, not under this repo.
caller_pwd=$(CDPATH= pwd)
cd "$root"

command=${1:-all}
case "$command" in leg | rank | check | all) ;; *)
  echo "usage: sh scripts/measure.sh [leg|rank|check]" >&2
  exit 2
  ;;
esac

fixture=0
case "${MEASURE_FIXTURES:-}" in
  1 | true | yes) fixture=1 ;;
esac

die() {
  echo "measure: $1" >&2
  exit 1
}

if [ "$command" = check ]; then
  # Load a task set with every hash checked and say what is in it. The owner runs
  # this on the real set before a leg. With MEASURE_FIXTURES=1 it checks the
  # fixture sets instead. An error names a task by its id only, never its text.
  # The loading and the reporting live in the tool, so one set is checked the same
  # way here and by a caller that names its own folder. No MODEL_* is read and
  # nothing is written.
  if [ "$fixture" -eq 1 ]; then
    set -- "$root/tests/fixtures/tasks" "$root/tests/fixtures/tasks-shapes"
  else
    [ -n "${TASKS_DIR:-}" ] || die "TASKS_DIR is not set: it names the frozen task set"
    # Resolve it against the folder the command was run from, before anything else
    # looks at it: the working folder here is this repo, and the owner names their
    # own folder, whose name may hold a space or any other plain character.
    wanted="$TASKS_DIR"
    case "$wanted" in
      /*) ;;
      *) wanted="$caller_pwd/$wanted" ;;
    esac
    [ -d "$wanted" ] || die "TASKS_DIR is not a folder"
    set -- "$wanted"
  fi
  status=0
  for set_dir in "$@"; do
    if ! python3 -m bench.cli check "$set_dir"; then
      status=1
    fi
  done
  exit $status
fi

if [ "$fixture" -eq 1 ]; then
  # Everything below is the recorded fixtures: no TASKS_DIR, no server, no real
  # results folder. The legs go into a temporary folder, removed at the end unless
  # the caller named one, so a leg and a rank run apart can share it.
  legs_scratch=${LEGS_DIR:-$root/.measure-fixtures-legs.$$}
  caller_named_legs=0
  if [ -n "${LEGS_DIR:-}" ]; then
    caller_named_legs=1
  else
    rm -rf "$legs_scratch"
    trap 'rm -rf "$legs_scratch"' EXIT INT TERM
  fi
  if [ -n "${TASKS_DIR:-}" ]; then
    echo "measure: fixture mode ignores TASKS_DIR" >&2
  fi
  [ -n "${RESULT_OUT:-}" ] || die "fixture mode needs RESULT_OUT to name where to write"
  case "$RESULT_OUT" in
    "$root"/results/* | results/*) die "fixture mode never writes under results/" ;;
  esac
  MEASURE_RUNNER=local
  LEGS_DIR=$legs_scratch
  TASKS_DIR="$root/tests/fixtures/tasks"
  MODEL_URL=${MODEL_URL:-http://recorded.invalid/v1}
  MODEL_KEY=${MODEL_KEY:-fixture-key}
  MODEL_NAME=${MODEL_NAME:-fixture-model}
  MODEL_NOTE=${MODEL_NOTE:-recorded fixture model}
  export MEASURE_RUNNER LEGS_DIR TASKS_DIR MODEL_URL MODEL_KEY MODEL_NAME MODEL_NOTE
  # never a real model: the recorded answers in tests/fixtures/model are used, and
  # no request is ever sent, so MODEL_EXTRA would only be noise
  MEASURE_MODEL=recorded
  export MEASURE_MODEL
  unset MODEL_EXTRA
  if [ "$command" = leg ] || [ "$command" = rank ]; then
    python3 -m bench.cli "$command"
    exit $?
  fi
  for label in qwen3.8-27b qwen3.6-35b-a3b inkling-2-mini; do
    MODEL_LABEL=$label python3 -m bench.cli leg
  done
  python3 -m bench.cli rank
  if [ "$caller_named_legs" -eq 0 ]; then
    rm -rf "$legs_scratch"
  fi
  exit 0
fi

if [ "$command" = leg ]; then
  [ -n "${TASKS_DIR:-}" ] || die "TASKS_DIR is not set: it names the frozen task set"
  [ -d "${TASKS_DIR:-}" ] || die "TASKS_DIR is not a folder"
  [ -n "${MODEL_URL:-}" ] || die "MODEL_URL is not set"
  [ -n "${MODEL_KEY:-}" ] || die "MODEL_KEY is not set"
  [ -n "${MODEL_NAME:-}" ] || die "MODEL_NAME is not set"
  [ -n "${MODEL_LABEL:-}" ] || die "MODEL_LABEL is not set: it names this leg's model"
  LEGS_DIR=${LEGS_DIR:-$root/results/legs}
  export LEGS_DIR
  # the direct runner is refused by the tool unless fixture mode is on
  python3 -m bench.cli leg
  exit $?
fi

# rank, and a plain run on the host: the legs must already be there
LEGS_DIR=${LEGS_DIR:-$root/results/legs}
RESULT_OUT=${RESULT_OUT:-$root/results/result.json}
export LEGS_DIR RESULT_OUT
python3 -m bench.cli rank
