# Experiment 01: is the top trending local model the best one for real work?

**Status:** running, 30 Nov to 4 Dec 2026

Inkling 2 Mini is the top trending model on Hugging Face. Charts rank models on public tests. This experiment ranks them on real work instead.

## The bet

Committed before the first run (see [`bar.md`](bar.md) and its commit date):

> Qwen3.8-27B scores higher than both Inkling 2 Mini and Qwen3.6-35B-A3B on the same 20 tasks.

It passes only if both comparisons hold. A tie counts as a miss.

## The setup

- **20 real tasks** from my own projects: 16 coding and 4 data extraction. They were picked by a fixed rule and frozen before any run (set sha256 `7c9449df556e…`). If one byte changes, the run refuses to start.
- **Coding tasks.** The model gets the task, the starting code and the tests the real change had to pass. It has 3 attempts, with the failing test output fed back each time. It scores 1 only if every test passes. If it edits the tests, the originals are copied back over its answer.
- **Extraction tasks.** The model pulls facts out of source text. Every number it gives must appear in the source it cites, and it must find at least half of the real facts.
- **Same conditions for every model:** the same prompt, reasoning effort "medium", and a 20-minute limit per request.
- **Model-written code** runs in a container with no network.
- **Hardware:** one NVIDIA GB10. No cloud.

The 20 tasks stay private, because they contain code from private projects. The harness is published here with a small made-up sample task set, so you can run it on your own tasks.

## Daily log

| Day | What happens |
|---|---|
| Mon 30 Nov | The bet is committed |
| Tue 1 Dec | Smoke test: one fact hidden in a 90,000-token prompt, for each model |
| Wed 2 Dec | The full run, overnight |
| Thu 3 Dec | First look at the logs |
| Fri 4 Dec | The result, pass or fail |

## Run it yourself

The code and commands land here with the result on Friday.
