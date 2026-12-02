# Experiment 02: pass mark

Committed before the first run.

**Question:** the Nvidia Spark GB10 recipe I run Qwen3.8 Flash-Next with has four optional settings that speed up how fast the model reads its prompt. They are off by default because they change the model's internal arithmetic slightly. In the recipe authors' tests, two of them together read prompts about 5% faster. With the ones they tested one at a time, 3 to 5 of 8 test replies came out worded differently, while their accuracy checks still passed. They publish no figure for all four together. With all four on, does the model still pass as many of my 20 tasks?

**Pass mark:** across two runs of each setup, Qwen3.8 Flash-Next with the four settings on passes at least as many tasks in total (out of 40) as with them off. A tie passes. One task fewer fails.

**The runs:** four runs of all 20 tasks, on one day, alternating: off, on, off, on. The server restarts before each run, because the settings are read at start.

Held the same in all four runs:

- the model, the server software build, and the settings I use every day: replies capped at 32,768 tokens, thinking at 20,000;
- 4 tasks at a time, at most 2 test runs at once;
- the prompts, the server's default sampling, up to 3 attempts per coding task, and Experiment 01's scoring rules.

The only difference is these four switches, all 0 for "off" and all 1 for "on":

- `TF_FLASHNEXT_PROMPT_FP4_TC`
- `TF_FLASHNEXT_QSA_TC`
- `TF_FLASHNEXT_GDN_WY`
- `TF_FLASHNEXT_MOE_B16`

They change only how the prompt is read, not how the reply is written. Recipe: MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold, version `4238157`, on TensorFold 1.2.7.

**What is measured:** each run's score out of 20 (16 coding tasks, 4 extraction tasks). A task that runs out of time or attempts counts as failed. If a run stops before all 20 tasks finish (a server crash or a power cut), that run is thrown away and run again from the start, and the restart is noted in the repo.

**Also reported, outside the pass mark:** machine hours for each run, passing tasks per machine hour, output tokens, prompt reading speed for both setups with the recipe's own benchmark, how far the score moved between the two runs of the same setup, and how the "off" runs compare with Experiment 01's 18.

**Task set:** the same 20 tasks as Experiment 01, unchanged.
set sha256: `7c9449df556e1f21d778d624842e5076606cf0833cb643b261f81c182552c0ae`
