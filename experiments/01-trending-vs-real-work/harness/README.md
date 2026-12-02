# Build 01: a real-task model bench

Week of 29 Nov 2026 · Bar: 2 of 2 real-use calls reproduced, on 20 real tasks · Result: pending

A small tool that replays 20 real tasks from my own past builds and fact-sheet nights
on each local model, scores the answers against what really happened, and ranks the
models. The bar is the number of real-use calls the ranking reproduces.

## Why

Inkling 2 Mini scored 22 of 39 on my synthetic build test, where Qwen3.8-27B scored
0, and a public 75-task chart ranked it first; it lost to Qwen on its first real
build. Qwen3.6-35B-A3B passed 10 of 10 tool calls at 80 to 85 tokens a second, where
Qwen3.8-27B managed 23 to 25 on the same test that day while serving other work, and
was removed after about 3 hours of real use because it did poorly. Synthetic scores
and public charts got both calls wrong, so this week measures the models on real work
instead.

The bar: `2 of 2 real-use calls reproduced, on 20 real tasks`. A call counts as
reproduced only when the ranking puts the model I kept (`qwen3.8-27b`) strictly above
the model I dropped, so a tie does not count.

## How to run it

**Install.** Python 3.12 and nothing else: the tool is standard library only
(`requirements.txt` is empty by design). The tests need `pytest`, which the runner
image already has.

**The task set.** The 20 real tasks live in a read-only folder outside this repo, and
a leg is told where it is with `TASKS_DIR`. The bench recomputes every hash in the
folder's manifest before it runs and refuses to start if any hash differs, so a leg
cannot run on a changed or half-copied set. This repo never copies, changes or quotes
that folder: tasks are named by id and kind only, everywhere.

**Check the set before a leg.** Before a leg starts, check that the folder `TASKS_DIR`
names is the frozen set you expect. One command loads it with every hash checked and
prints what is in it, then `OK` and the set hash:

```sh
TASKS_DIR=<path> sh scripts/measure.sh check

# the two made-up fixture sets instead, no TASKS_DIR at all:
MEASURE_FIXTURES=1 sh scripts/measure.sh check
```

It prints `build tasks: N`, `fact tasks: N` and `OK <set_sha256>`, and writes nothing.
It asks for no model settings. If a hash differs, a file is missing or a field has the
wrong shape, it prints one plain error naming the task id (never the task's own words)
and exits 1.

`<path>` is the folder that holds the set: an absolute path, or a path read from the
folder you run the command from. Quote it when it holds a space, as in
`TASKS_DIR="my tasks/frozen set" sh scripts/measure.sh check`.

**One leg per model.** A leg replays the whole set against one model and writes
`results/legs/<label>.json`. The three labels below are required, because the bar is
about them; run one command for each:

```sh
TASKS_DIR=<dir> MODEL_URL=... MODEL_KEY=... MODEL_NAME=... \
  MODEL_LABEL=qwen3.8-27b MODEL_NOTE="vllm <version>" \
  sh scripts/measure.sh leg

TASKS_DIR=<dir> MODEL_URL=... MODEL_KEY=... MODEL_NAME=... \
  MODEL_LABEL=qwen3.6-35b-a3b MODEL_NOTE="vllm <version>" \
  sh scripts/measure.sh leg

TASKS_DIR=<dir> MODEL_URL=... MODEL_KEY=... MODEL_NAME=... \
  MODEL_LABEL=inkling-2-mini MODEL_NOTE="vllm <version>" \
  sh scripts/measure.sh leg
```

- `MODEL_URL`, `MODEL_KEY` and `MODEL_NAME` name the OpenAI-style server the leg
  asks. They come from the environment only and are never written to a file or printed.
- `MODEL_LABEL` names the leg: lowercase letters, digits, dots and dashes. Any other
  label runs as an extra leg, for example `MODEL_LABEL=qwen3.8-flash-next`.
- `MODEL_NOTE` is a short line about the build that served the leg (runtime and
  version); the leg file records it and the model name the server reports at
  `/v1/models`, so two legs of related builds stay distinguishable.
- `MODEL_EXTRA` is optional: a JSON object merged into every request body, for a
  model that sets its reasoning effort another way, such as
  `{"chat_template_kwargs": {"enable_thinking": true, "medium_effort": true}}`.
  An invalid object makes the leg refuse to start.
- `NO_NEW_AFTER=HH:MM` is optional: the leg stops starting new tasks after that
  clock time and stays unfinished, so a long leg can be left running in the
  background and resumed later. A stopped leg skips the tasks it already finished.
- A task's checks run 2 at a time by default, because several of them start a small
  server of their own and fail at random when more run together, and `CHECK_PARALLEL`
  changes that. `CHECK_PARALLEL` is a whole number from 1 to 6, and it is one limit
  for the whole leg: however many tasks run at once, no more than that number of
  checks run together. The leg file and the result both record the number, and legs
  run at different numbers cannot be ranked together.
- `TASK_PARALLEL` is a whole number from 1 to 8, and 1 when it is not set: it says
  how many of a leg's tasks run at once, so a 20-task leg finishes in hours rather
  than half a day. Legs run at different `TASK_PARALLEL` numbers cannot be ranked
  together, because tasks that run at once share the leg's one check limit and their
  requests overlap. A leg file written before that number was recorded cannot be
  given it after the fact: run that leg again under a new label. A folder whose leg
  files all lack `TASK_PARALLEL` ranks as it stands, and the result then says
  `task_parallel` null, because there is nothing for the legs to disagree about.
- Whatever order the tasks finish in the leg file lists them in the set's order, and
  `active_seconds` is the seconds the leg really ran, added up over every run of it,
  so a leg that was stopped and resumed does not count the hours it sat idle.
- Beside the scores the result gives each leg its `active_hours` and
  `solved_per_hour` (2 decimals), its total `output_tokens`, a count of every fixed
  outcome word over its attempts (`request_failed`, `unusable_answer`,
  `edit_not_applied`, `checks_failed`, `passed`, and for a fact attempt also
  `number_not_in_source`, `unknown_source`, `too_few_facts` and `no_facts`), its
  `tests_edited_attempts` (build attempts that edited one of the task's given tests)
  and its `test_edit_tasks_lost` (build tasks that edited a given test and scored 0).

Requests use the same settings as the builders: `reasoning_effort` "medium", no
temperature, and a 20-minute limit per request. A server that rejects
`reasoning_effort` is retried once without it, and the leg file records that.

**Where model-written code runs.** On the host a task's checks never run directly:
each one gets its own `docker run --rm --network none --user 1000:1000
bench-runner` container with its own fresh copy of the prepared task folder, and
the copy keeps each file's mode so helper scripts stay executable. The host needs
nothing beyond that folder and the image: each check's copy is prepared so the
container's uid 1000 can read and write every file and folder in it, whether or not
the host user is uid 1000. The direct runner exists for tests and the demo and is
refused unless fixture mode is on.

**Rank.** Once the legs are in `results/legs/`, rank them and write the result. Pass
`TASKS_DIR` again: rank reads the task ids out of that folder's `manifest.json` and
checks every leg ran exactly those tasks, so a rank never depends on the legs
happening to agree with each other.

```sh
TASKS_DIR=<dir> sh scripts/measure.sh rank
```

It refuses to run when `TASKS_DIR` is unset or names a folder with no
`manifest.json`, when a required leg is missing, when any leg is unfinished, when the
legs did not all run on the same task set, when a leg's task ids differ from the
manifest's or from another leg's, when the legs did not all run the same number of
checks at once, or when they did not all run the same number of their tasks at once.
The refusal names every leg with the number its file holds, whether that is the
`CHECK_PARALLEL` number for the checks or the `TASK_PARALLEL` number for the tasks,
and a leg file written before such a number was recorded cannot be given it after the
fact: run that leg again under a new label. It writes `results/result.json` (only
`sh scripts/measure.sh rank` writes it) and prints every total and the per-task
scores as a table, one column per leg.

**Tests.** They run offline on the made-up fixtures in `tests/fixtures/`:

```sh
python3 -m pytest -q
```

**Public guard and demo.**

```sh
sh scripts/public_check.sh
sh scripts/demo.sh
```

`public_check.sh` guards what this repo would publish and reports only a path and the
rule it broke. `scripts/demo.sh` runs fixture mode end to end on `tests/fixtures/`
with the recorded fake model, in well under two minutes, and prints the measured
number as its last line. Fixture mode never reads `TASKS_DIR`, never talks to a
server and never writes `results/`.

## Result

pending. After the three required legs and `sh scripts/measure.sh rank`, this section
carries the `measured` number from `results/result.json`, the ranking table, and what
the two calls came down to.

The 20 tasks were picked by a fixed rule and
frozen before this build started (set sha256 7c9449df556e…). 16 are coding tasks from
my own past builds: the model gets the task, the starting code and the tests the real
accepted change passed, and has 3 attempts to make every check pass. 4 are extraction tasks from my own nightly fact
sheet. The builds where I made the two real calls were left out, so the bench has to
predict them from other work. Limits: the tests given in t01 to t05 were written in
builds made with Qwen3.8 Flash-Next, which serves my box since 25 Nov, and t05 is the
build I tried it on before switching, so these 5 tasks are not a fair test of
Flash-Next against Qwen3.8-27B. t06 to t16 come from builds made with Qwen3.8-27B.
The reference facts were written by my nightly job: t17 and t18 by Qwen3.8-27B, t19
and t20 by Flash-Next, so those tasks lean towards the model that wrote them.

Extra models are shown for comparison only and do not count towards the bar.

## What broke

pending. This section holds what the run itself taught: which leg stalled or had to be
resumed, checks that timed out, servers that rejected `reasoning_effort` or needed
`MODEL_EXTRA`, and any task where the score looks wrong for a reason other than the
model's answer.

## Posts

Nothing posted yet. A write-up goes here once the measurement is in.
