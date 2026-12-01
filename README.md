# receipts

**Live AI experiments on one Nvidia Spark GB10. Every number comes with the code, the raw logs and the commands to rerun it.**

One experiment a week, each with a practical business use. The pass mark is committed here before the run. The Monday after, the write-up lands here and on [X](https://x.com/deepmugs), pass or fail, with code you can run on your own setup.

## Experiments

| # | Experiment | Pass mark | Status |
|---|---|---|---|
| [01](experiments/01-trending-vs-real-work/) | 4 local models (Inkling 2 Mini, Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.8 Flash-Next) on 20 real coding and extraction tasks | Qwen3.8-27B scores higher than Inkling 2 Mini and Qwen3.6-35B-A3B. A tie fails. Flash-Next is ranked alongside | PASS (1 Dec), write-up Mon 7 Dec |

## How every experiment works

- **Pass mark first.** It is committed before the first run, so the commit date proves the target never moved.
- **Real tasks, automatic checks.** Tasks come from real projects and are graded by their test suites or by checks on the output.
- **Locked conditions.** Every model gets the same prompt, settings and time limit, written down in the experiment folder.
- **A business use for each one:** the decision it informs, and the rule a team can adopt.
- **A fail is posted like a pass:** same format, same Monday slot.
- **Each folder has** the question, the pass mark, a daily log, the raw numbers, the code and the commands to rerun it.

## Share your own run

Open an [I ran it](https://github.com/deepmugs/receipts/issues/new?template=i-ran-it.yml) issue with your numbers and setup. Different hardware and different results are the most useful kind.

## Default setup

One Nvidia Spark GB10 with 128 GB of unified memory. Local models only ($0 cloud), unless an experiment says otherwise. Each folder lists the exact model files, server and date.

MIT licensed.
