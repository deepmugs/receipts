#!/bin/sh
# Second check of the fixture build task t01: runs the helper from a shell.
set -e

python3 - <<'PY'
import sys

sys.path.insert(0, "src")

from widget import total

value = total([2, 3, 4])
if value != 9:
    print("bad total:", value, file=sys.stderr)
    raise SystemExit(1)
print("widget check ok")
PY
