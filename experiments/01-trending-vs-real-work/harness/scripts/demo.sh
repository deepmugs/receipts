#!/bin/sh
# The whole bench on the made-up fixtures, start to finish, in the sandbox.
#
#   sh scripts/demo.sh
#
# It is fixture mode with the noise taken away: the three required legs replay
# tests/fixtures/tasks with the recorded fake model in tests/fixtures/model, then
# rank prints the table. Nothing here reads TASKS_DIR, talks to a server, or writes
# results/result.json or results/legs/. The one scratch file it makes is removed on
# the way out, so a demo run leaves the folder as it found it.
#
# The last line is the measured number, plain and large.
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"

result=$root/.demo-result.$$
rm -f "$result"
trap 'rm -f "$result"' EXIT INT TERM

# Each leg's progress by task id, then the rank table, straight through.
MEASURE_FIXTURES=1 RESULT_OUT="$result" sh scripts/measure.sh

[ -f "$result" ] || {
  echo "demo: fixture mode wrote no result file" >&2
  exit 1
}

python3 - "$result" <<'PY'
import json
import sys

from bench.rank import REJECTED_LABELS

try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        document = json.load(handle)
except (OSError, ValueError):
    print("demo: the result file is not usable", file=sys.stderr)
    raise SystemExit(1)
measured = document.get("measured")
if not isinstance(measured, int):
    print("demo: the result file has no measured number", file=sys.stderr)
    raise SystemExit(1)
line = f"MEASURED: {measured} of {len(REJECTED_LABELS)} calls reproduced"
print()
print("=" * len(line))
print(line)
PY
