# receipts

**Live AI experiments on one box. Every number comes with the files behind it.**

One experiment a week, posted daily on [X](https://x.com/deepmugs). The bet is committed here before the first run. The result goes up on Friday, pass or fail, with the code so you can run it yourself.

## Experiments

| # | Question | The bet | Result |
|---|---|---|---|
| [01](experiments/01-trending-vs-real-work/) | Is the top trending local model the best one for real work? | Qwen3.8-27B beats Inkling 2 Mini and Qwen3.6-35B-A3B on 20 real tasks | Fri 4 Dec |

## How every experiment works

- **The bet comes first.** It is committed before the first run, so the commit date proves it wasn't adjusted later.
- **Real work, not synthetic benchmarks.** Tasks come from real projects and are scored against what actually happened.
- **Same conditions for every model:** the same prompt, settings and time limit.
- **A fail is posted exactly like a pass.**
- **Each folder has** the question, the bet, a daily log, the result, the code, the raw numbers, and the commands to rerun it.

## Ran one yourself?

Open an [I ran it](../../issues/new?template=i-ran-it.yml) issue with your numbers and setup. A different result is the most useful kind.

## Setup

One NVIDIA GB10 box with 128 GB of unified memory. Local models only, unless an experiment says otherwise.

MIT licensed.
