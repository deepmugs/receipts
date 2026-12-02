"""Make the repo root importable, and keep pytest out of the recorded fixtures.

The fixture build task keeps a starting test file under tests/fixtures/tasks/t01/base/tests/.
It is data the bench replays, and the base code is meant to fail it, so pytest must
collect only the repo's own tests.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

collect_ignore_glob = ["fixtures/*"]
