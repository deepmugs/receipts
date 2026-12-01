# Experiment 01: 4 local models on 20 real coding and extraction tasks

**Status:** PASS. Run finished 1 Dec 2026. Write-up: Monday 7 Dec.

On 29 Nov 2026, Inkling 2 Mini was the top trending model on Hugging Face. This experiment puts it head to head with Qwen3.8-27B and Qwen3.6-35B-A3B on 20 real tasks from my own projects, with Qwen3.8 Flash-Next, the model this machine runs every day, ranked alongside.

## Why it matters for a business

For teams running open models on their own hardware: before switching to a trending model, test it on 20 of your own finished tasks, scored by their own tests, with the pass mark written down first. This experiment measures what that check costs (machine hours on one Nvidia Spark GB10, $0 cloud) and how much finished work each model delivers per machine hour.

## Pass mark

Committed before the first run (see [`pass-mark.md`](pass-mark.md) and its commit date):

> Qwen3.8-27B scores higher than both Inkling 2 Mini and Qwen3.6-35B-A3B on the same 20 tasks.

Both comparisons must hold, and a tie counts as a fail. Nemotron 3.5 Super was to be ranked in the same table, outside the pass mark; it was dropped before the first completed run, and Qwen3.8 Flash-Next is ranked in its place, also outside the pass mark (see Setup).

## Result

PASS. Qwen3.8-27B scored higher than both Inkling 2 Mini and Qwen3.6-35B-A3B.

| Model | Total /20 | Coding /16 | Extraction /4 | Machine time |
|---|---|---|---|---|
| Qwen3.8-27B | 15 | 11 | 4 | 1 h 20 min |
| Inkling 2 Mini | 10 | 6 | 4 | 1 h 52 min |
| Qwen3.6-35B-A3B | 8 | 5 | 3 | 1 h 26 min |
| Qwen3.8 Flash-Next, daily-use server (outside the pass mark) | 18 | 14 | 4 | 1 h 04 min |
| Qwen3.8 Flash-Next, caps lifted (outside the pass mark) | 14 | 10 | 4 | 1 h 22 min |

Each model ran all 20 tasks once, 4 at a time. The logs, the reasons attempts failed and the business case come with the write-up on Monday 7 Dec.

## Setup

- **Hardware and cost:** one Nvidia Spark GB10 (128 GB unified memory). Local serving only, $0 cloud.
- **Models and server:** one model at a time, each on a serving recipe already proven on this hardware, used as published.

  | Model | Weights | Server and recipe |
  |---|---|---|
  | Qwen3.8-27B | `RadixArk/Qwen3.8-27B-NVFP4`, with a DFlash draft model | SGLang 0.5.22, the setup this machine ran in daily use for weeks |
  | Qwen3.6-35B-A3B | `nvidia/Qwen3.6-35B-A3B-NVFP4` | vLLM 0.28.0, the DGX Spark profile from vLLM's official recipes |
  | Inkling 2 Mini | `thinkingmachines/Inkling-2-Mini` | SGLang's Inkling image, the DGX Spark recipe from SGLang's cookbook |
  | Qwen3.8 Flash-Next (outside the pass mark) | `nvidia/Qwen3.8-Flash-Next-FP4-Local` | TensorFold 1.2.7, the recipe this machine has run in daily use since 25 Nov, with two reply caps lifted (below) |

  **Setup change before the first run (30 Nov):** on the first attempt, two servers did not start. Qwen3.6-35B-A3B ran on a mix of community weights with no published Spark recipe. Nemotron's SGLang recipe was refused by the current SGLang image and, once fixed by hand, ran the machine out of memory. Both now use vLLM's official DGX Spark recipes, as listed above. The pass mark, the task set and the scoring are unchanged, and no model had completed a task when the setup changed.

  **Second change, before the first completed run (30 Nov, evening):** the first full run gave each model an equal share of a 12-hour window, and the slowest model ran out of time with 7 tasks left. That run was stopped and is not counted. Now every model runs all 20 tasks, with no time limit beyond the 20 minutes per request, and works on 4 tasks at once. The time each model took is reported as machine hours. Nemotron 3.5 Super, which was outside the pass mark, was dropped so that every model can run 4 tasks at once: its recipe takes 2 requests at once, the others take 8. The pass mark, the task set and the scoring are unchanged.

  **Added the same evening:** Qwen3.8 Flash-Next, the model this machine switched to for daily use on 25 Nov, is ranked in the same table, outside the pass mark. In daily use its server caps a reply at 32,768 tokens and its thinking at 20,000 when a request sets no limit. The other servers have neither cap, so for this run both are lifted: the reply budget is 131,072 tokens and there is no thinking cap.

  **Added on 1 Dec, after the four legs had run:** a fifth leg runs Qwen3.8 Flash-Next on its daily-use server exactly as it runs, with both caps in place, also outside the pass mark. It shows whether lifting the caps changed its result. The pass mark, the task set and the scoring are unchanged.

- **Task set:** 20 tasks, scored 0 to 20, frozen before any run (set sha256 `7c9449df556e1f21d778d624842e5076606cf0833cb643b261f81c182552c0ae`). If one byte changes, the run refuses to start.
  - **Coding:** the 16 most recent backend tasks from my own product's development where the accepted change passes every check and the starting code fails at least one.
  - **Extraction:** sources from 2 nights of my nightly fact-sheet job, split into 4 sets.
- **Coding tasks (16):** each model gets the task, the starting files and the project's tests. It has 3 attempts, with the failing test output fed back after each one. If it edits the tests, the originals are copied back before grading. A task scores 1 only if every test passes.
- **Extraction tasks (4):** one request per task. A task scores 1 only if every number appears in the source it cites and at least half of the real facts are found.
- **Locked settings:** the same prompt, reasoning effort "medium", a 20-minute limit per request, 4 tasks at once and at most 2 test runs at once, for all 4 models.
- **Isolation:** all model-written code runs in a container with no network.

The 20 tasks stay private, because they contain private code. With the write-up, the harness ships here with a small made-up sample set, so you can run the same test on your own tasks.

**Scope:** 20 tasks from one developer's projects on one Nvidia Spark GB10. Rankings can change with other languages, prompts or task mixes.

## Schedule

| When | What happens |
|---|---|
| Sun 29 Nov | Pass mark committed |
| Tue 1 Dec | All 4 models ran back to back on the 20 tasks (80 task runs), then a fifth run of Flash-Next on its daily-use server |
| Mon 7 Dec | Write-up: scores, pass or fail, the logs, the business case, the raw numbers and the harness |
| Tue 8 to Thu 10 Dec | Short posts on X from the write-up: the logs, the business case, why a 5-task spot check misleads |

## Run it yourself

The harness, the sample set, the raw logs and the commands to rerun it land here with the write-up on Monday 7 Dec.
