# Experiment 01: 4 local models on 20 real coding and extraction tasks

**Status:** PASS. Run finished 1 Dec 2026.

On 29 Nov 2026, Inkling 2 Mini was the top trending model on Hugging Face. This experiment puts it head to head with Qwen3.8-27B and Qwen3.6-35B-A3B on 20 real tasks from my own projects, with Qwen3.8 Flash-Next, the model this machine runs every day, ranked alongside.

## Why it matters for a business

For teams running open models on their own hardware: before switching to a trending model, test it on 20 of your own finished tasks, scored by their own tests, with the pass mark written down first. This experiment measures what that check costs (machine hours on one Nvidia Spark GB10, $0 cloud) and how much finished work each model delivers per machine hour.

## Pass mark

Committed before the first run (see [`pass-mark.md`](pass-mark.md) and its commit date):

> Qwen3.8-27B scores higher than both Inkling 2 Mini and Qwen3.6-35B-A3B on the same 20 tasks.

Both comparisons must hold, and a tie counts as a fail. Nemotron 3.5 Super was to be ranked in the same table, outside the pass mark; it was dropped before the first completed run, and Qwen3.8 Flash-Next is ranked in its place, also outside the pass mark (see Setup).

## Result

PASS. Qwen3.8-27B scored higher than both Inkling 2 Mini and Qwen3.6-35B-A3B.

| Setup | Total /20 | Coding /16 | Extraction /4 | Machine hours | Passing tasks per hour |
|---|---|---|---|---|---|
| Qwen3.8-27B | 15 | 11 | 4 | 1.34 | 11.2 |
| Inkling 2 Mini | 10 | 6 | 4 | 1.87 | 5.4 |
| Qwen3.6-35B-A3B | 8 | 5 | 3 | 1.45 | 5.5 |
| Qwen3.8 Flash-Next, daily settings (outside the pass mark) | 18 | 14 | 4 | 1.08 | 16.7 |
| Qwen3.8 Flash-Next, caps lifted (outside the pass mark) | 14 | 10 | 4 | 1.38 | 10.1 |

Each setup ran all 20 tasks once, 4 at a time. Per-task scores: [`results/per-task-scores.md`](results/per-task-scores.md).

**Where the tasks came from.** Coding tasks t01 to t05 come from builds made with Qwen3.8 Flash-Next, so they are not a fair test of Flash-Next against Qwen3.8-27B; t06 to t16 come from builds made with Qwen3.8-27B. On t06 to t16, Flash-Next on its daily settings passed 11 and Qwen3.8-27B passed 9. The reference facts for the extraction tasks were written by my nightly job: t17 and t18 by Qwen3.8-27B, t19 and t20 by Flash-Next, so each pair leans towards the model that wrote it; both models passed all 4.

## What the logs showed

- The same Flash-Next model passed 18 on its daily settings (a 32,768-token reply budget and a 20,000-token thinking cap) and 14 with both caps lifted.
- Flash-Next on its daily settings passed every task Qwen3.8-27B passed, plus t03, t06 and t09; no other setup passed those 3. No setup passed t01.
- Inkling 2 Mini hit the 20-minute request limit on 10 of its 37 coding attempts; no other model hit it more than 2 times.
- In 4 of 80 coding runs a model changed the task's own tests. The originals went back before grading, and none of those 4 tasks passed.
- 18 of 80 coding runs passed only on attempt 2 or 3, after an earlier attempt failed.
- None of the 20 extraction answers had a number that wasn't in its cited source.
- A 5-task spot check kept the full order of 4 models (Flash-Next daily, 27B, Inkling, A3B) in 14.8% of every possible pick; 10 tasks, 56.2%; 15 tasks, 87.4% (a tie counts as the order not holding).

## Setup

- **Hardware and cost:** one Nvidia Spark GB10 (128 GB unified memory). Local serving only, $0 cloud.
- **Models and server:** one model at a time, each on a serving setup already proven on this hardware, used as published.

  | Model | Model files | Server |
  |---|---|---|
  | Qwen3.8-27B | `RadixArk/Qwen3.8-27B-NVFP4`, with a DFlash draft model | SGLang 0.5.22, the setup this machine ran in daily use for weeks |
  | Qwen3.6-35B-A3B | `nvidia/Qwen3.6-35B-A3B-NVFP4` | vLLM 0.28.0, the DGX Spark profile from vLLM's official recipes |
  | Inkling 2 Mini | `thinkingmachines/Inkling-2-Mini` | SGLang's Inkling image, the DGX Spark recipe from SGLang's cookbook |
  | Qwen3.8 Flash-Next (outside the pass mark) | `nvidia/Qwen3.8-Flash-Next-FP4-Local` | TensorFold 1.2.7, the setup this machine has run in daily use since 25 Nov |

  **Setup change before the first run (30 Nov):** on the first attempt, two servers did not start. Qwen3.6-35B-A3B ran on a mix of community weights with no published Spark recipe. Nemotron's SGLang recipe was refused by the current SGLang image and, once fixed by hand, ran the machine out of memory. Both moved to vLLM's official DGX Spark recipes. The pass mark, the task set and the scoring are unchanged, and no model had completed a task when the setup changed.

  **Second change, before the first completed run (30 Nov, evening):** the first full run gave each model an equal share of a 12-hour window, and the slowest model ran out of time with 7 tasks left. That run was stopped and is not counted. Every model then ran all 20 tasks, with no time limit beyond the 20 minutes per request, 4 tasks at once. Nemotron 3.5 Super, outside the pass mark, was dropped so that every model could run 4 tasks at once: its recipe takes 2 requests at once. The pass mark, the task set and the scoring are unchanged.

  **Added the same evening:** Qwen3.8 Flash-Next, the model this machine switched to for daily use on 25 Nov, is ranked in the same table, outside the pass mark. In daily use its server caps a reply at 32,768 tokens and its thinking at 20,000. The other servers have neither cap, so for this run both were lifted: a reply budget of 131,072 tokens and no thinking cap.

  **Added on 1 Dec, after the four legs had run:** a fifth leg ran Qwen3.8 Flash-Next on its daily-use server exactly as it runs, with both caps in place, also outside the pass mark.

- **Task set:** 20 tasks, scored 0 to 20, frozen before any run (set sha256 `7c9449df556e1f21d778d624842e5076606cf0833cb643b261f81c182552c0ae`). If one byte changes, the run refuses to start.
  - **Coding:** the 16 most recent backend tasks from my own product's development where the accepted change passes every check and the starting code fails at least one.
  - **Extraction:** sources from 2 nights of my nightly fact-sheet job, split into 4 sets.
- **Coding tasks (16):** each model gets the task, the starting files and the project's tests, in one reply per attempt. It has up to 3 attempts, with the result of the last attempt fed back. If it edits the tests, the originals are copied back before grading. A task scores 1 only if every test passes.
- **Extraction tasks (4):** one request per task. A task scores 1 only if every number appears in the source it cites and at least half of the real facts are found.
- **Locked settings:** the same prompt, reasoning effort "medium", a 20-minute limit per request, 4 tasks at once and at most 2 test runs at once, for every setup.
- **Isolation:** all model-written code runs in a container with no network.

## What is in this folder

| Path | What it is |
|---|---|
| [`pass-mark.md`](pass-mark.md) | The pass mark, committed before the first run |
| [`harness/`](harness/) | The code that ran the experiment, its 459 tests, and a made-up sample task set (`harness/tests/fixtures/tasks/`) |
| [`results/legs/`](results/legs/) | The raw leg file of each setup: per-task scores, attempts, the outcome of every attempt, request times, output tokens, settings |
| [`results/result.json`](results/result.json) | The harness's ranking output |
| [`results/per-task-scores.md`](results/per-task-scores.md) | Every setup's score on every task |
| [`results/spotcheck-numbers.json`](results/spotcheck-numbers.json) | The spot-check numbers |
| [`tools/`](tools/) | `table.py` (scores, hours and passing tasks per hour from any leg files) and `spotcheck.py` |

The 20 tasks stay private, because they contain private code; their hash and per-task scores are here.

The harness is the code that produced these results, with four renames for publishing and nothing else: the module that talks to the model server and the names in it now read `api` (`bench/api.py`), the runner image is `bench-runner`, its containers are named `bench-check-…`, and two fake test values were changed. All 459 tests pass on this copy, as on the original. `harness/README.md` is the harness's own README from the week it was built.

## Run it yourself

Python 3.12 and Docker. The harness uses the standard library only; the tests need pytest.

```sh
cd harness

# 1. The offline runner image for task checks (add what your own tasks' checks need)
docker build -t bench-runner -f Dockerfile.runner .

# 2. Check a task set: every hash verified, nothing written
MEASURE_FIXTURES=1 sh scripts/measure.sh check          # the made-up sample set
TASKS_DIR=<your set> sh scripts/measure.sh check         # your own set

# 3. One leg per model against any OpenAI-style server
TASKS_DIR=<your set> MODEL_URL=<server>/v1 MODEL_KEY=<key> MODEL_NAME=<served name> \
  MODEL_LABEL=<label> MODEL_NOTE="<server and version>" TASK_PARALLEL=4 \
  sh scripts/measure.sh leg
```

Then compare the legs: `python3 ../tools/table.py results/legs` and `python3 ../tools/spotcheck.py results/legs`. To see the whole flow with no server, `sh scripts/demo.sh` runs the sample set end to end with a recorded fake model. The task format is in `harness/tests/fixtures/tasks/` and in `harness/README.md`.

**Scope:** 20 tasks from one developer's projects on one Nvidia Spark GB10, each setup run once. Rankings can change with other languages, prompts, task mixes or server settings.
