# Experiment 01: 4 local models on 20 real coding and extraction tasks

**Status:** running, 30 Nov to 4 Dec 2026

On 29 Nov 2026, Inkling 2 Mini was the top trending model on Hugging Face. This experiment puts it head to head with Qwen3.8-27B, Qwen3.6-35B-A3B and Nemotron 3.5 Super on 20 real tasks from my own projects.

## Pass mark

Committed before the first run (see [`pass-mark.md`](pass-mark.md) and its commit date):

> Qwen3.8-27B scores higher than both Inkling 2 Mini and Qwen3.6-35B-A3B on the same 20 tasks.

Both comparisons must hold, and a tie counts as a fail. Nemotron 3.5 Super runs under the same conditions and is ranked in the same table, but it is not part of the pass mark.

## Setup

- **Hardware and cost:** one Nvidia Spark GB10 (128 GB unified memory). Local serving only, $0 cloud.
- **Models and server:** all four run on SGLang, one at a time.

  | Model | Weights |
  |---|---|
  | Qwen3.8-27B | `RadixArk/Qwen3.8-27B-NVFP4`, with a DFlash draft model |
  | Qwen3.6-35B-A3B | `unsloth/Qwen3.6-35B-A3B-NVFP4`, with `z-lab/Qwen3.6-35B-A3B-DFlash` |
  | Inkling 2 Mini | `thinkingmachines/Inkling-2-Mini`, SGLang's Inkling image |
  | Nemotron 3.5 Super | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` |

- **Task set:** 20 tasks, scored 0 to 20, frozen before any run (set sha256 `7c9449df556e1f21d778d624842e5076606cf0833cb643b261f81c182552c0ae`). If one byte changes, the run refuses to start.
  - **Coding:** the 16 most recent backend tasks from my own product's development where the accepted change passes every check and the starting code fails at least one.
  - **Extraction:** sources from 2 nights of my nightly fact-sheet job, split into 4 sets.
- **Coding tasks (16):** each model gets the task, the starting files and the project's tests. It has 3 attempts, with the failing test output fed back after each one. If it edits the tests, the originals are copied back before grading. A task scores 1 only if every test passes.
- **Extraction tasks (4):** one request per task. A task scores 1 only if every number appears in the source it cites and at least half of the real facts are found.
- **Locked settings:** the same prompt, reasoning effort "medium", and a 20-minute limit per request, for all 4 models.
- **Isolation:** all model-written code runs in a container with no network.

The 20 tasks stay private, because they contain private code. On Friday the harness ships here with a small made-up sample set, so you can run the same test on your own tasks.

**Scope:** 20 tasks from one developer's projects on one Nvidia Spark GB10. Rankings can change with other languages, prompts or task mixes.

## Daily log

| Day | What happens |
|---|---|
| Mon 30 Nov | Pass mark committed; Experiment 01 starts |
| Tue 1 Dec | 5 rules that stop a model from gaming a coding test. At 23:00 CET, one fact is hidden in a 90,000-token prompt for each model |
| Wed 2 Dec | Hidden-fact results. Full run overnight, 23:00 to 09:00 CET: 4 models × 20 tasks |
| Thu 3 Dec | First findings from the logs. This is the backup night if the run isn't finished |
| Fri 4 Dec | Scores, pass or fail; how stable the ranking is with fewer tasks; raw logs and the harness |

## Run it yourself

The harness, the sample set, the raw logs and the commands to rerun it land here on Friday 4 Dec.
